"""
用 DeepCAD Encoder 对所有 CAD 数据编码，保存潜向量 z 到 data/cad_vec_z/，
目录结构与 cad_vec/ 一致：cad_vec_z/{前4位}/{完整id}.h5。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import h5py
from tqdm import tqdm

from config.macro import CAD_MAX_TOTAL_LEN, CAD_N_ARGS
from model.deepcad_ae import CADTransformer


class DeepCADConfig:
    """编码时使用的 DeepCAD 配置。"""
    def __init__(self):
        from config.macro import ARGS_DIM, CAD_N_ARGS as n_args, CAD_COMMANDS
        from config.macro import CAD_MAX_N_EXT, CAD_MAX_N_LOOPS, CAD_MAX_N_CURVES
        self.args_dim = ARGS_DIM
        self.n_args = n_args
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


def load_all_ids(split_json_path):
    """从 train_val_test_split.json 读取所有数据 ID 并去重。

    Args:
        split_json_path: split JSON 文件路径

    Returns:
        list[str]，所有唯一的数据 ID（格式 "0000/00000007"）
    """
    with open(split_json_path, 'r') as f:
        data = json.load(f)
    all_ids = []
    for k, v in data.items():
        if isinstance(v, list):
            all_ids.extend(v)
    return sorted(set(all_ids))


def load_batch_cad(batch_ids, cad_dir, max_len=CAD_MAX_TOTAL_LEN):
    """批量加载 CAD 数据。

    Args:
        batch_ids: 当前 batch 的数据 ID 列表
        cad_dir: cad_vec 根目录
        max_len: 统一序列长度

    Returns:
        tuple: (commands_t, args_t, subdirs, filenames)
            - commands_t: (B, S) long tensor
            - args_t: (B, S, n_args) long tensor
            - subdirs: list[str]
            - filenames: list[str]
    """
    B = len(batch_ids)
    commands = np.zeros((B, max_len), dtype=np.int64)
    args = np.zeros((B, max_len, CAD_N_ARGS), dtype=np.int64)
    subdirs = []
    filenames = []

    for i, data_id in enumerate(batch_ids):
        sub, name = data_id.split('/')
        subdirs.append(sub)
        filenames.append(name)
        h5_path = os.path.join(cad_dir, sub, name + '.h5')
        with h5py.File(h5_path, 'r') as fp:
            vec = fp['vec'][:]
        S = min(vec.shape[0], max_len)
        commands[i, :S] = vec[:S, 0]
        args[i, :S] = vec[:S, 1:]

    return (torch.tensor(commands, dtype=torch.long),
            torch.tensor(args, dtype=torch.long),
            subdirs, filenames)


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 路径
    ckpt_path = os.path.join(project_root, "deepcad_ae_ckpt", "ckpt_epoch1000.pth")
    split_json = os.path.join(project_root, "data", "train_val_test_split.json")
    cad_dir = os.path.join(project_root, "data", "cad_vec")
    out_root = os.path.join(project_root, "data", "cad_vec_z")
    batch_size = 128

    # 1. 加载所有 ID
    print("1. 加载数据 ID...")
    all_ids = load_all_ids(split_json)
    print(f"   共 {len(all_ids)} 个唯一 ID")

    # 2. 构建模型并加载权重
    print("\n2. 加载 DeepCAD Encoder 权重...")
    cfg = DeepCADConfig()
    model = CADTransformer(cfg)
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    print("   [OK] 权重加载完成")

    # 3. 分批编码
    print(f"\n3. 分批编码 (batch_size={batch_size})...")
    n_batches = (len(all_ids) + batch_size - 1) // batch_size

    encoded_count = 0
    for batch_idx in tqdm(range(n_batches), desc="编码进度", unit="batch"):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(all_ids))
        batch_ids = all_ids[start:end]

        commands_t, args_t, subdirs, filenames = load_batch_cad(batch_ids, cad_dir)

        with torch.no_grad():
            z_batch = model(commands_t, args_t, encode_mode=True).numpy()  # (B, 1, 256)

        # 逐样本保存
        for i in range(len(batch_ids)):
            sub = subdirs[i]
            name = filenames[i]
            z = z_batch[i, 0, :]  # (256,)

            out_dir = os.path.join(out_root, sub)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, name + '.h5')
            with h5py.File(out_path, 'w') as fp:
                fp.create_dataset('cad_vec_z', data=z.astype(np.float32))

        encoded_count += len(batch_ids)

    print(f"\n4. 完成！共编码 {encoded_count} 个样本 → {out_root}")

    # 5. 验证：随机抽一个文件检查
    print("\n5. 抽查验证...")
    sample_id = all_ids[len(all_ids) // 3]  # 取 1/3 位置
    sub, name = sample_id.split('/')
    check_path = os.path.join(out_root, sub, name + '.h5')
    with h5py.File(check_path, 'r') as fp:
        z_check = fp['cad_vec_z'][:]
    print(f"   {sample_id}.h5: z shape = {z_check.shape}, dtype = {z_check.dtype}, "
          f"norm = {np.linalg.norm(z_check):.4f}, range = [{z_check.min():.4f}, {z_check.max():.4f}]")


if __name__ == '__main__':
    main()
