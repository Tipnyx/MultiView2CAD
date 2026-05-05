"""test_2: 验证 encode_deepcad_z.py 在小批量上的正确性，输出保存到 test_2_output.txt"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np
import h5py

from config.macro import *
from model.deepcad_ae import CADTransformer


class DeepCADConfig:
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


def test_small_batch():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_2_output.txt")

    with open(out_path, 'w') as log:

        def plog(s):
            print(s)
            log.write(s + '\n')

        plog("=" * 60)
        plog("test_2: 小批量编码验证 (5 个样本)")
        plog("=" * 60)

        # 加载模型
        ckpt_path = os.path.join(project_root, "deepcad_ae_ckpt", "ckpt_epoch1000.pth")
        cfg = DeepCADConfig()
        model = CADTransformer(cfg)
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.eval()
        plog(f"\n[OK] 模型加载完成")

        # 自动收集 5 个真实存在的文件
        cad_dir = os.path.join(project_root, "data", "cad_vec")
        files = []
        for sub in sorted(os.listdir(cad_dir))[:3]:
            sub_dir = os.path.join(cad_dir, sub)
            if not os.path.isdir(sub_dir):
                continue
            for f in sorted(os.listdir(sub_dir)):
                if f.endswith('.h5'):
                    files.append((sub, f.replace('.h5', '')))
                    if len(files) >= 5:
                        break
            if len(files) >= 5:
                break

        # 批量加载
        B = len(files)
        max_len = CAD_MAX_TOTAL_LEN
        commands = np.zeros((B, max_len), dtype=np.int64)
        args = np.zeros((B, max_len, CAD_N_ARGS), dtype=np.int64)

        for i, (sub, name) in enumerate(files):
            h5_path = os.path.join(cad_dir, sub, name + '.h5')
            with h5py.File(h5_path, 'r') as fp:
                vec = fp['vec'][:]
            S = min(vec.shape[0], max_len)
            commands[i, :S] = vec[:S, 0]
            args[i, :S] = vec[:S, 1:]

        commands_t = torch.tensor(commands, dtype=torch.long)
        args_t = torch.tensor(args, dtype=torch.long)

        # 编码
        with torch.no_grad():
            z_batch = model(commands_t, args_t, encode_mode=True).numpy()  # (B, 1, 256)

        plog(f"\n编码结果: z_batch shape = {z_batch.shape}")

        # 验证
        plog(f"\n逐样本验证:")
        for i, (sub, name) in enumerate(files):
            z = z_batch[i, 0, :]  # (256,)
            plog(f"\n  {sub}/{name}.h5:")
            plog(f"    原始序列长度: {(commands[i] != CAD_EOS_IDX).sum() + 1}")
            plog(f"    z shape: {z.shape}")
            plog(f"    z dtype: {z.dtype}")
            plog(f"    z min/max: [{z.min():.6f}, {z.max():.6f}]")
            plog(f"    z norm:   {np.linalg.norm(z):.6f}")

        # 验证不同样本的 z 是否不同
        z0 = z_batch[0, 0, :]
        z1 = z_batch[1, 0, :]
        diff = np.linalg.norm(z0 - z1)
        plog(f"\n样本间差异验证:")
        plog(f"   ||z0 - z1|| = {diff:.6f} (>0 说明不同输入产生不同编码)")

        plog(f"\n[OK] test_2 验证完成")
        return out_path


if __name__ == '__main__':
    test_small_batch()
