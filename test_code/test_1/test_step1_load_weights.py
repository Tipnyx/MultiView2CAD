"""
测试 Step 1（分批版）：加载 DeepCAD 预训练权重，分批测试 CAD 数据的重建准确率（命令 + 参数）。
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
    """收集 CAD h5 文件路径。"""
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

    Returns:
        tuple: (command, args, valid_len)
            valid_len = 有效命令长度（EOS 首次出现位置，包含 EOS 本身）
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


def compute_accuracies(pred_cmd, pred_args, gt_cmd, gt_args, valid_len, cmd_mask, tolerance=3):
    """计算单个样本的命令准确率和参数准确率。

    命令准确率: EOS 之前（含 EOS）的命令匹配比例。

    参数准确率: 在命令预测正确的位置上，逐参数检查是否在容差范围内。
        - 一般命令：|pred - gt| < tolerance 即算正确
        - Ext 命令：最后 2 个参数需精确匹配（容差 0）
        - Arc 命令：第 4 个参数（索引 3）需精确匹配
        - 无效参数（指令不关心的参数）通过 CAD_CMD_ARGS_MASK 排除

    Args:
        pred_cmd: (S,) 预测命令
        pred_args: (S, n_args) 预测参数
        gt_cmd: (S,) 真实命令
        gt_args: (S, n_args) 真实参数
        valid_len: 有效长度
        cmd_mask: CAD_CMD_ARGS_MASK (n_commands, n_args)
        tolerance: 参数容差，默认 3

    Returns:
        tuple: (cmd_acc, param_acc)
    """
    # ---- 命令准确率 ----
    cmd_correct = (pred_cmd[:valid_len] == gt_cmd[:valid_len]).sum()
    cmd_acc = cmd_correct / valid_len

    # ---- 参数准确率 ----
    param_correct_list = []
    for j in range(valid_len):
        cmd = gt_cmd[j]
        if cmd in [CAD_SOL_IDX, CAD_EOS_IDX]:
            continue  # SOL/EOS 无参数，不参与参数准确率计算
        if pred_cmd[j] != cmd:
            continue  # 命令预测错了，参数不参与计算

        tole = np.abs(pred_args[j] - gt_args[j]) < tolerance
        tole = tole.astype(int)

        # Ext 命令：最后 2 个参数需精确匹配
        if cmd == CAD_EXT_IDX:
            tole[-2:] = (pred_args[j] == gt_args[j]).astype(int)[-2:]
        # Arc 命令：第 4 个参数需精确匹配
        elif cmd == CAD_ARC_IDX:
            tole[3] = (pred_args[j] == gt_args[j]).astype(int)[3]

        valid = tole[cmd_mask[cmd].astype(bool)].tolist()
        param_correct_list.extend(valid)

    param_acc = np.mean(param_correct_list) if param_correct_list else 1.0
    return cmd_acc, param_acc


def main():
    print("=" * 60)
    print("Step 1（分批版）: 命令 + 参数重建准确率验证")
    print("=" * 60)

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # 1. 加载检查点
    ckpt_path = os.path.join(project_root, "deepcad_ae_ckpt", "ckpt_epoch1000.pth")
    print(f"\n1. 加载检查点: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    print(f"   检查点包含 {len(checkpoint['model_state_dict'])} 个 key，训练 epoch: {checkpoint['clock']['epoch']}")

    # 2. 构建模型并加载权重
    print("\n2. 构建模型并加载权重...")
    cfg = TestConfig()
    model = CADTransformer(cfg)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    print(f"   [OK] strict=True 加载成功")

    # 3. 收集文件
    data_dir = os.path.join(project_root, "data")
    all_files = gather_cad_files(data_dir, limit=1000)
    total = len(all_files)
    print(f"\n3. 收集到 {total} 个 CAD 文件")

    # 4. 分批推理
    batch_size = 8
    max_len = CAD_MAX_TOTAL_LEN
    cmd_mask = CAD_CMD_ARGS_MASK.astype(bool)

    all_results = []
    n_batches = (total + batch_size - 1) // batch_size

    print(f"\n4. 分批推理 (batch_size={batch_size})...")

    for batch_idx in tqdm(range(n_batches), desc="推理进度", unit="batch"):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        batch_files = all_files[start:end]
        B = len(batch_files)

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

        with torch.no_grad():
            out = model(commands_t, args_t, encode_mode=False)
            pred_cmd = out['command_logits'].argmax(dim=-1).numpy()    # (B, S)
            pred_args = out['args_logits'].argmax(dim=-1).numpy() - 1  # (B, S, n_args), 还原 -1 偏移

        for i in range(B):
            cmd_acc, param_acc = compute_accuracies(
                pred_cmd[i], pred_args[i], commands[i], args[i],
                valid_lens[i] + 1, cmd_mask, tolerance=3
            )

            record = {
                'file': file_names[i],
                'valid_len': valid_lens[i],
                'cmd_acc': round(cmd_acc, 6),
                'param_acc': round(param_acc, 6),
            }
            all_results.append(record)

    # 5. 汇总
    df = pd.DataFrame(all_results)
    print(f"\n5. 汇总 ({total} 个样本):")
    print(f"   平均命令准确率: {df['cmd_acc'].mean():.4f}")
    print(f"   平均参数准确率: {df['param_acc'].mean():.4f}")

    # 6. 保存 Excel
    out_dir = os.path.dirname(os.path.abspath(__file__))
    xlsx_path = os.path.join(out_dir, "step1_cmd_param_acc.xlsx")
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='重建准确率', index=False)
    print(f"\n6. 结果已保存至: {xlsx_path}")

    # 7. 打印明细
    print(f"\n7. 逐样本明细:")
    print(df.to_string(index=False))

    print("\n" + "=" * 60)
    print("Step 1 命令+参数验证完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
