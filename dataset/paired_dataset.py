"""
配对数据集：加载 SVG npy + CAD h5 + 预提取的 DeepCAD 潜向量 z，供对比学习使用。

数据目录结构：
    data/
    ├── svg_vec/{前4位}/{id}.npy       shape (400, 10) float64
    ├── cad_vec/{前4位}/{id}.h5        shape (var, 17) int64
    ├── cad_vec_z/{前4位}/{id}.h5      key: "cad_vec_z", shape (256,) float32
    └── train_val_test_split.json       {"train": [...], "validation": [...], "test": [...]}
"""
import torch
from torch.utils.data import Dataset, DataLoader
import os
import json
import h5py
import numpy as np
from config.macro import *


def build_data_id_list(json_path, use_categories=('easy_true', 'medium_true', 'hard_true')):
    """从 filtered_data.json 中加载指定类别的数据 ID 列表。

    Args:
        json_path: filtered_data.json 文件路径
        use_categories: 需要使用的类别元组

    Returns:
        平铺的数据 ID 列表
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    ids = []
    for cat in use_categories:
        if cat in data:
            ids.extend(data[cat])
    return ids


def get_dataloader(phase, config, shuffle=None):
    """创建指定阶段的数据加载器。

    Args:
        phase: 数据阶段（'train' / 'validation' / 'test'）
        config: 配置对象，需包含 batch_size, num_workers, data_root 等
        shuffle: 是否打乱，None 则 train 阶段自动设为 True

    Returns:
        torch.utils.data.DataLoader 实例
    """
    is_shuffle = phase == 'train' if shuffle is None else shuffle
    dataset = PairedDataset(phase, config)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=is_shuffle,
        num_workers=config.num_workers,
        worker_init_fn=None
    )
    return dataloader


class PairedDataset(Dataset):
    """配对数据集：同时加载 SVG npy、CAD h5 和预提取的 DeepCAD 潜向量 z。

    数据 ID 格式为 "0000/00000007"（子目录/文件名），
    分别对应 svg_vec/0000/00000007.npy、cad_vec/0000/00000007.h5、
    cad_vec_z/0000/00000007.h5。
    """

    def __init__(self, phase, config):
        """初始化配对数据集。

        Args:
            phase: 数据阶段（'train' / 'validation' / 'test'）
            config: 配置对象，需包含:
                - data_root: data 根目录
                - input_option: "1x" / "3x" / "4x"
                - split_json: train_val_test_split.json 路径
                - cad_vec_z_dir: 预提取潜向量目录（默认 data/cad_vec_z）
        """
        super().__init__()
        self.svg_dir = os.path.join(config.data_root, "svg_vec")
        self.cad_dir = os.path.join(config.data_root, "cad_vec")
        self.cad_vec_z_dir = getattr(config, 'cad_vec_z_dir',
                                      os.path.join(config.data_root, "cad_vec_z"))
        self.input_option = config.input_option
        self.cad_max_total_len = CAD_MAX_TOTAL_LEN

        # 加载 split 中的 data_id 列表
        if hasattr(config, 'split_json') and config.split_json:
            split_path = config.split_json
        else:
            split_path = os.path.join(config.data_root, "train_val_test_split.json")

        if os.path.basename(split_path) == "filtered_data.json":
            # 兼容旧格式：按类别拼接
            cats = getattr(config, 'phase_categories',
                           ('easy_true', 'medium_true', 'hard_true'))
            self.data_ids = build_data_id_list(split_path, cats)
        else:
            with open(split_path, 'r') as f:
                split_data = json.load(f)
            self.data_ids = split_data[phase]

    def _find_file(self, base_dir, data_id, ext):
        """根据 data_id 在子目录中查找文件。

        Args:
            base_dir: 基础目录路径
            data_id: 数据 ID（"0000/00000007" 或 "00000007"）
            ext: 文件扩展名

        Returns:
            文件的完整路径

        Raises:
            FileNotFoundError: 文件不存在时抛出
        """
        if '/' in data_id:
            parts = data_id.split('/')
            sub = parts[0]
            filename = parts[1]
        else:
            sub = data_id[:4]
            filename = data_id
        path = os.path.join(base_dir, sub, filename + ext)
        if os.path.exists(path):
            return path
        for sub in os.listdir(base_dir):
            p = os.path.join(base_dir, sub, filename + ext)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Cannot find {data_id}{ext} in {base_dir}")

    def __len__(self):
        """返回数据集的总样本数。"""
        return len(self.data_ids)

    def _load_svg(self, data_id):
        """加载 SVG npy 文件，根据 input_option 提取视图。

        Args:
            data_id: 数据 ID

        Returns:
            dict，包含 view, command, args 三个 LongTensor
        """
        npy_path = self._find_file(self.svg_dir, data_id, ".npy")
        data = np.load(npy_path).astype(np.int64)

        if self.input_option == "1x":
            view_vec = data[300:, 0]
            command_vec = data[300:, 1]
            args_vec = data[300:, 2:]
        elif self.input_option == "3x":
            view_vec = data[:300, 0]
            command_vec = data[:300, 1]
            args_vec = data[:300, 2:]
        else:  # 4x
            view_vec = data[:, 0]
            command_vec = data[:, 1]
            args_vec = data[:, 2:]

        return {
            "view": torch.tensor(view_vec, dtype=torch.long),
            "command": torch.tensor(command_vec, dtype=torch.long),
            "args": torch.tensor(args_vec, dtype=torch.long),
        }

    def _load_cad(self, data_id):
        """加载 CAD h5 文件，padding 到固定长度。

        Args:
            data_id: 数据 ID

        Returns:
            dict，包含 command, args 两个 LongTensor
        """
        h5_path = self._find_file(self.cad_dir, data_id, ".h5")
        with h5py.File(h5_path, "r") as fp:
            cad_vec = fp["vec"][:]

        pad_len = self.cad_max_total_len - cad_vec.shape[0]
        if pad_len > 0:
            cad_vec = np.concatenate([cad_vec, CAD_EOS_VEC[np.newaxis].repeat(pad_len, axis=0)], axis=0)
        elif pad_len < 0:
            cad_vec = cad_vec[:self.cad_max_total_len]

        return {
            "command": torch.tensor(cad_vec[:, 0], dtype=torch.long),
            "args": torch.tensor(cad_vec[:, 1:], dtype=torch.long),
        }

    def _load_cad_z(self, data_id):
        """从预提取的 cad_vec_z 目录加载 DeepCAD 潜向量。

        Args:
            data_id: 数据 ID

        Returns:
            FloatTensor，shape (256,)
        """
        h5_path = self._find_file(self.cad_vec_z_dir, data_id, ".h5")
        with h5py.File(h5_path, "r") as fp:
            z = fp["cad_vec_z"][:]
        return torch.tensor(z, dtype=torch.float32)

    def __getitem__(self, index):
        """获取一对 SVG、CAD 及预提取潜向量。

        Args:
            index: 样本索引

        Returns:
            dict:
                - svg_view: (S_svg,) long
                - svg_command: (S_svg,) long
                - svg_args: (S_svg, 8) long
                - cad_command: (S_cad,) long
                - cad_args: (S_cad, 16) long
                - z_cad: (256,) float32 — DeepCAD 预提取的潜向量
                - id: str
        """
        data_id = self.data_ids[index]
        svg_data = self._load_svg(data_id)
        cad_data = self._load_cad(data_id)
        z_cad = self._load_cad_z(data_id)

        return {
            "svg_view": svg_data["view"],
            "svg_command": svg_data["command"],
            "svg_args": svg_data["args"],
            "cad_command": cad_data["command"],
            "cad_args": cad_data["args"],
            "z_cad": z_cad,
            "id": data_id,
        }


# ---- 快速验证 ----
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    class _TestConfig:
        data_root = "data"
        cad_vec_z_dir = "data/cad_vec_z"
        input_option = "4x"
        batch_size = 4
        num_workers = 0
        split_json = "data/train_val_test_split.json"

    cfg = _TestConfig()
    for phase in ['train', 'validation', 'test']:
        ds = PairedDataset(phase, cfg)
        print(f"\n{'='*50}")
        print(f"Phase: {phase}, Samples: {len(ds)}")
        for i in range(min(2, len(ds))):
            item = ds[i]
            print(f"  [{i}] id={item['id']}")
            print(f"      svg_view:    {item['svg_view'].shape}")
            print(f"      svg_command: {item['svg_command'].shape}")
            print(f"      svg_args:    {item['svg_args'].shape}")
            print(f"      cad_command: {item['cad_command'].shape}")
            print(f"      cad_args:    {item['cad_args'].shape}")
            print(f"      z_cad:       {item['z_cad'].shape}, "
                  f"norm={item['z_cad'].norm().item():.4f}, "
                  f"first3={item['z_cad'][:3].tolist()}")
    print(f"\n[OK] 配对数据集验证通过")
