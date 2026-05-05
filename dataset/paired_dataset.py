"""
Paired dataset: loads SVG npy + CAD h5 data for contrastive learning.

Data layout:
    data/
    ├── svg_vec/{first_4_digits}/{data_id}.npy   shape (400, 10) float64
    ├── cad_vec/{first_4_digits}/{data_id}.h5    shape (var, 17) int64
    └── filtered_data.json                        {"easy_true": [...], "medium_true": [...], "hard_true": [...], "false": [...]}

We use all three 'true' splits concatenated for training.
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
    """Dataset that loads SVG (npy) + CAD (h5) pairs, with pre-extracted DeepCAD z vectors."""

    def __init__(self, phase, config):
        """加载配对的 SVG + CAD 数据集。

        Args:
            phase: 数据阶段（'train' / 'validation' / 'test'）
            config: 配置对象，需包含 data_root, input_option, split_json 等
        """
        super().__init__()
        self.svg_dir = os.path.join(config.data_root, "svg_vec")
        self.cad_dir = os.path.join(config.data_root, "cad_vec")
        self.input_option = config.input_option
        self.cad_max_total_len = CAD_MAX_TOTAL_LEN

        # Load split info
        if hasattr(config, 'z_h5_path') and config.z_h5_path and os.path.exists(config.z_h5_path):
            self.use_precomputed_z = True
            self._load_precomputed_z(config.z_h5_path, phase)
        else:
            self.use_precomputed_z = False

        # Load data IDs
        if hasattr(config, 'split_json') and config.split_json:
            split_path = config.split_json
        else:
            split_path = os.path.join(config.data_root, "filtered_data.json")

        if os.path.basename(split_path) == "filtered_data.json":
            if hasattr(config, 'phase_categories') and config.phase_categories:
                self.data_ids = build_data_id_list(split_path, config.phase_categories)
            else:
                self.data_ids = build_data_id_list(split_path)
        else:
            with open(split_path, 'r') as f:
                split_data = json.load(f)
            self.data_ids = split_data[phase]

    def _load_precomputed_z(self, z_h5_path, phase):
        """从 h5 文件加载预计算的 DeepCAD 潜向量 z。

        Args:
            z_h5_path: h5 文件路径
            phase: 数据阶段，用于读取对应的 zs 和 ids 数据集
        """
        with h5py.File(z_h5_path, 'r') as f:
            zs = f[f'{phase}_zs'][:]
            ids = f[f'{phase}_ids'][:]
        self.z_dict = {i.decode('utf-8') if isinstance(i, bytes) else i: z for i, z in zip(ids, zs)}

    def _find_file(self, base_dir, data_id, ext):
        """根据 data_id 在子目录中查找文件。

        支持两种 data_id 格式：
        - "00000007"（纯文件名，子目录取前 4 位）
        - "0049/00495203"（子目录/文件名）

        Args:
            base_dir: 基础目录路径
            data_id: 数据 ID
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
        # Fallback: search all subdirs
        for sub in os.listdir(base_dir):
            p = os.path.join(base_dir, sub, filename + ext)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Cannot find {data_id}{ext} in {base_dir}")

    def __len__(self):
        """返回数据集的总样本数。"""
        return len(self.data_ids)

    def _load_svg(self, data_id):
        """加载并解析 SVG npy 文件，根据 input_option 提取不同数量的视图。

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
        """加载并解析 CAD h5 文件，进行 padding 或截断到固定长度。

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

        command = cad_vec[:, 0]
        args = cad_vec[:, 1:]
        return {
            "command": torch.tensor(command, dtype=torch.long),
            "args": torch.tensor(args, dtype=torch.long),
        }

    def __getitem__(self, index):
        """根据索引获取一对 SVG 和 CAD 数据。

        Args:
            index: 样本索引

        Returns:
            dict，包含 svg_view, svg_command, svg_args, cad_command, cad_args, id，
            如果启用了预计算 z 则还包含 z_cad
        """
        data_id = self.data_ids[index]
        svg_data = self._load_svg(data_id)
        cad_data = self._load_cad(data_id)

        result = {
            "svg_view": svg_data["view"],
            "svg_command": svg_data["command"],
            "svg_args": svg_data["args"],
            "cad_command": cad_data["command"],
            "cad_args": cad_data["args"],
            "id": data_id,
        }

        if self.use_precomputed_z:
            z = self.z_dict.get(data_id)
            if z is None:
                raise KeyError(f"Missing precomputed z for {data_id}")
            result["z_cad"] = torch.tensor(z, dtype=torch.float32)

        return result


# ---- quick test ----
if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    class _TestConfig:
        data_root = "data"
        input_option = "4x"
        batch_size = 4
        num_workers = 0
        split_json = None
        phase_categories = None
        z_h5_path = None

    cfg = _TestConfig()
    ds = PairedDataset(None, cfg)
    print(f"Dataset size: {len(ds)}")
    for i in range(min(3, len(ds))):
        item = ds[i]
        print(f"\nSample {i}: id={item['id']}")
        print(f"  svg_view:    {item['svg_view'].shape}")
        print(f"  svg_command: {item['svg_command'].shape}")
        print(f"  svg_args:    {item['svg_args'].shape}")
        print(f"  cad_command: {item['cad_command'].shape}")
        print(f"  cad_args:    {item['cad_args'].shape}")
        if "z_cad" in item:
            print(f"  z_cad:       {item['z_cad'].shape}, first 5: {item['z_cad'][:5]}")
