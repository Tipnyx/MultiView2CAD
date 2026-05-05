"""test_3: 验证配对数据集 —— SVG + CAD + 预提取潜向量 z 的加载正确性"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np
import h5py

from config.macro import *
from dataset.paired_dataset import PairedDataset


class TestConfig:
    data_root = "data"
    cad_vec_z_dir = "data/cad_vec_z"
    input_option = "4x"
    batch_size = 4
    num_workers = 0
    split_json = "data/train_val_test_split.json"


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_3_output.txt")

    with open(out_path, 'w', encoding='utf-8') as log:

        def plog(s):
            print(s)
            log.write(s + '\n')

        plog("=" * 60)
        plog("test_3: 配对数据集验证")
        plog("=" * 60)

        cfg = TestConfig()
        cfg.data_root = os.path.join(project_root, "data")
        cfg.cad_vec_z_dir = os.path.join(project_root, "data", "cad_vec_z")
        cfg.split_json = os.path.join(project_root, "data", "train_val_test_split.json")

        all_ok = True

        for phase in ['train', 'validation', 'test']:
            ds = PairedDataset(phase, cfg)
            plog(f"\n--- Phase: {phase} (n={len(ds)}) ---")

            for i in range(min(3, len(ds))):
                item = ds[i]
                data_id = item['id']

                # 检查 shape
                svg_s = item['svg_view'].shape[0]
                cad_s = item['cad_command'].shape[0]
                z_shape = item['z_cad'].shape
                cad_eos_count = (item['cad_command'] == CAD_EOS_IDX).sum().item()

                plog(f"  [{i}] id={data_id}")
                plog(f"      svg_view:    {item['svg_view'].shape}  dtype={item['svg_view'].dtype}")
                plog(f"      svg_command: {item['svg_command'].shape}  dtype={item['svg_command'].dtype}")
                plog(f"      svg_args:    {item['svg_args'].shape}  dtype={item['svg_args'].dtype}")
                plog(f"      cad_command: {item['cad_command'].shape}  dtype={item['cad_command'].dtype}  EOS数={cad_eos_count}")
                plog(f"      cad_args:    {item['cad_args'].shape}  dtype={item['cad_args'].dtype}")
                plog(f"      z_cad:       {z_shape}  dtype={item['z_cad'].dtype}  "
                     f"norm={item['z_cad'].norm().item():.4f}  "
                     f"min={item['z_cad'].min().item():.4f}  "
                     f"max={item['z_cad'].max().item():.4f}")

                # 验证
                if svg_s not in [100, 300, 400]:
                    plog(f"      [FAIL] SVG seq_len={svg_s}, 期望 100/300/400")
                    all_ok = False
                if cad_s != CAD_MAX_TOTAL_LEN:
                    plog(f"      [FAIL] CAD seq_len={cad_s}, 期望 {CAD_MAX_TOTAL_LEN}")
                    all_ok = False
                if z_shape != (256,):
                    plog(f"      [FAIL] z shape={z_shape}, 期望 (256,)")
                    all_ok = False
                # 验证 z 的 Tanh 约束
                if item['z_cad'].abs().max().item() > 1.0 + 1e-4:
                    plog(f"      [FAIL] z 超出 [-1,1] 范围")
                    all_ok = False
                # 验证 z 非退化
                if item['z_cad'].abs().max().item() < 0.01:
                    plog(f"      [FAIL] z 退化（全零）")
                    all_ok = False

        # 跨阶段验证：不同 phase 的 id 不应重叠
        plog(f"\n--- 跨阶段去重验证 ---")
        ids_train = set(PairedDataset('train', cfg).data_ids)
        ids_val = set(PairedDataset('validation', cfg).data_ids)
        ids_test = set(PairedDataset('test', cfg).data_ids)
        plog(f"  train & val 重叠: {len(ids_train & ids_val)} (期望 0)")
        plog(f"  train & test 重叠: {len(ids_train & ids_test)} (期望 0)")
        plog(f"  val & test 重叠: {len(ids_val & ids_test)} (期望 0)")

        # 跨阶段一致性：同一个 id 的 z 是否一致（手动挑一个）
        plog(f"\n--- z 一致性验证（同一文件，两次加载）---")
        sample_id = list(ids_train)[0]
        item1 = PairedDataset('train', cfg).__getitem__(
            PairedDataset('train', cfg).data_ids.index(sample_id))
        item2 = PairedDataset('train', cfg).__getitem__(
            PairedDataset('train', cfg).data_ids.index(sample_id))
        z_diff = (item1['z_cad'] - item2['z_cad']).abs().max().item()
        plog(f"  {sample_id}: z_diff = {z_diff:.10f} (期望 0.0)")

        # 最终结论
        plog(f"\n{'='*60}")
        if all_ok:
            plog("[OK] test_3 全部验证通过")
        else:
            plog("[FAIL] test_3 存在异常")
        plog("=" * 60)

        return out_path


if __name__ == '__main__':
    main()
