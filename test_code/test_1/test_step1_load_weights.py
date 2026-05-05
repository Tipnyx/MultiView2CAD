"""
测试 Step 1（分批版）：加载 DeepCAD 预训练权重，分批测试 CAD 数据的重建准确率。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np
import h5py
import pandas as pd
from tqdm import tqdm

from config.macro import *
from model.deepcad_ae import CADTransformer


class TestConfig:
    """与 train_cl.py 中 DeepCADConfig 一致的配置。"""
    def __init__(self):
        self.args_dim = ARGS_DIM
        self.n_args = CAD_N_ARGS
        self.n_commands = len(CAD_COMMANDS)
        self.n_layers = 4
        self.n_layers_decode = 4
        self.n_heads = 8
        self.dim_feedforward = 512
        self.d_model = 256
        self.dropout = 0.1
        self.dim_z = 256
        self.use_group_emb = True
        self.max_n_ext = CAD_MAX_N_EXT
        self.max_n_loops = CAD_MAX_N_LOOPS
        self.max_n_curves = CAD_MAX_N_CURVES
        self.max_num_groups = 30
        self.max_total_len = CAD_MAX_TOTAL_LEN


def gather_cad_files(data_dir, limit=None):
    """收集 CAD h5 文件路径。

    Args:
        data_dir: data 根目录
        limit: 最多收集的文件数，None 表示全部

    Returns:
        文件路径列表
    """
    cad_dir = os.path.join(data_dir, "cad_vec")
    files = []
    for sub in sorted(os.listdir(cad_dir)):
        sub_dir = os.path.join(cad_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for f in sorted(os.listdir(sub_dir)):
            if f.endswith('.h5'):
                files.append(os.path.join(sub_dir, f))
                if limit is not None and len(files) >= limit:
                    return files
    return files


def load_one_cad(path, max_len=CAD_MAX_TOTAL_LEN):
    """加载单个 CAD h5 文件并 pad 到统一长度。

    Args:
        path: h5 文件路径
        max_len: 统一后的序列长度

    Returns:
        tuple: (command, args, valid_len)
            - command: (max_len,) long
            - args: (max_len, n_args) long
            - valid_len: int
    """
    with h5py.File(path, 'r') as fp:
        vec = fp['vec'][:]

    command = np.zeros(max_len, dtype=np.int64)
    args = np.zeros((max_len, CAD_N_ARGS), dtype=np.int64)
    S_orig = min(vec.shape[0], max_len)
    command[:S_orig] = vec[:S_orig, 0]
    args[:S_orig] = vec[:S_orig, 1:]

    eos_pos = np.where(command == CAD_EOS_IDX)[0]
    valid_len = eos_pos[0].item() if len(eos_pos) > 0 else S_orig

    return command, args, valid_len


def main():
    print("=" * 60)
    print("Step 1（分批版）: DeepCAD 权重加载 + 分批重建测试")
    print("=" * 60)

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # 1. 加载检查点
    ckpt_path = os.path.join(project_root, "deepcad_ae_ckpt", "ckpt_epoch1000.pth")
    print(f"\n1. 加载检查点: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    ckpt_state = checkpoint['model_state_dict']
    print(f"   检查点包含 {len(ckpt_state)} 个 key，训练 epoch: {checkpoint['clock']['epoch']}")

    # 2. 构建模型并加载权重
    print("\n2. 构建模型并加载权重...")
    cfg = TestConfig()
    model = CADTransformer(cfg)
    model.load_state_dict(ckpt_state, strict=True)
    model.eval()
    print(f"   [OK] strict=True 加载成功")

    # 3. 收集文件
    data_dir = os.path.join(project_root, "data")
    all_files = gather_cad_files(data_dir, limit=10000)
    total = len(all_files)
    print(f"\n3. 收集到 {total} 个 CAD 文件")

    # 4. 分批加载并推理
    batch_size = 128
    print(f"\n4. 分批推理 (batch_size={batch_size})...")

    all_results = []
    all_imperfect = []
    max_len = CAD_MAX_TOTAL_LEN

    n_batches = (total + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(n_batches), desc="推理进度", unit="batch"):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        batch_files = all_files[start:end]
        B = len(batch_files)

        # 加载当前 batch
        commands = np.zeros((B, max_len), dtype=np.int64)
        args = np.zeros((B, max_len, CAD_N_ARGS), dtype=np.int64)
        valid_lens = []
        file_names = []

        for i, path in enumerate(batch_files):
            cmd, arg, vlen = load_one_cad(path, max_len)
            commands[i] = cmd
            args[i] = arg
            valid_lens.append(vlen)
            file_names.append(os.path.basename(path))

        commands_t = torch.tensor(commands, dtype=torch.long)
        args_t = torch.tensor(args, dtype=torch.long)

        # 推理
        with torch.no_grad():
            out = model(commands_t, args_t, encode_mode=False)
            pred_cmd = out['command_logits'].argmax(dim=-1).numpy()  # (B, S)

        # 统计
        for i in range(B):
            vlen = valid_lens[i]
            correct = (pred_cmd[i, :vlen] == commands[i, :vlen]).sum()
            total_cmd = vlen
            acc = correct / total_cmd

            record = {
                'file': file_names[i],
                'valid_len': vlen,
                'correct': correct,
                'total': total_cmd,
                'accuracy': round(acc, 6),
            }
            all_results.append(record)

            if acc < 1.0:
                wrong_info = []
                for p in range(vlen):
                    if pred_cmd[i, p] != commands[i, p]:
                        wrong_info.append(f"[{p}]{CAD_COMMANDS[pred_cmd[i,p].item()]}->{CAD_COMMANDS[commands[i,p].item()]}")
                record['error_detail'] = ' '.join(wrong_info)
                record['n_errors'] = len(wrong_info)
                all_imperfect.append(record)

    # 5. 汇总
    df = pd.DataFrame(all_results)
    accs = df['accuracy'].values

    print(f"\n5. 汇总:")
    print(f"   总样本数:        {len(df)}")
    print(f"   平均准确率:      {accs.mean():.4f}")
    print(f"   最低准确率:      {accs.min():.4f}")
    print(f"   准确率 = 100%:   {(accs == 1.0).sum()}/{len(df)}")
    print(f"   准确率 >= 95%:   {(accs >= 0.95).sum()}/{len(df)}")

    if all_imperfect:
        df_imperfect = pd.DataFrame(all_imperfect)
        print(f"\n   准确率未达 100% 的样本: {len(df_imperfect)} 个")
        print(df_imperfect[['file', 'valid_len', 'accuracy', 'n_errors', 'error_detail']].to_string(index=False))
    else:
        print(f"\n   准确率未达 100% 的样本: 无")

    # 6. 保存 Excel
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    xlsx_path = os.path.join(out_dir, "step1_results.xlsx")
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='全部样本', index=False)
        if all_imperfect:
            df_imperfect.to_excel(writer, sheet_name='未达100%', index=False)
    print(f"\n6. 结果已保存至: {xlsx_path}")

    print("\n" + "=" * 60)
    print("Step 1 分批验证完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
