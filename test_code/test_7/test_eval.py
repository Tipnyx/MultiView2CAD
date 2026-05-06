"""test_7 评估: 训练好的 SVG Encoder + DeepCAD Decoder 端到端推理准确率
z_cad 基线 + 预测结果保存

用法:
# 只在测试集上评估，全量
python test_code/test_7/test_eval.py --svg_ckpt proj_log/contrastive_cl/model/latest.pth --split test

# 只在训练集上评估，1000 样本，保存结果
python test_code/test_7/test_eval.py --svg_ckpt proj_log/contrastive_cl/model/latest.pth --split train --n_samples 1000 --save_results

# 训练+测试都评估，各 500 样本
python test_code/test_7/test_eval.py --svg_ckpt proj_log/contrastive_cl/model/latest.pth --split both --n_samples 500

"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from config.macro import *
from model.contrastive_model import ContrastiveModel
from model.deepcad_ae import _make_batch_first


# ---- Config ----
class DeepCADConfig:
    def __init__(self):
        self.args_dim = ARGS_DIM; self.n_args = CAD_N_ARGS
        self.n_commands = len(CAD_COMMANDS)
        self.n_layers = 4; self.n_layers_decode = 4; self.n_heads = 8
        self.dim_feedforward = 512; self.d_model = 256; self.dropout = 0.1
        self.dim_z = 256; self.use_group_emb = True
        self.max_n_ext = CAD_MAX_N_EXT; self.max_n_loops = CAD_MAX_N_LOOPS
        self.max_n_curves = CAD_MAX_N_CURVES
        self.max_num_groups = 30; self.max_total_len = CAD_MAX_TOTAL_LEN


class SVGConfig:
    def __init__(self, input_option="4x"):
        self.args_dim = ARGS_DIM; self.cad_n_args = CAD_N_ARGS
        self.svg_n_args = SVG_N_ARGS; self.svg_n_commands = len(SVG_COMMANDS)
        self.n_layers = 4; self.n_layers_decode = 4; self.n_heads = 8
        self.dim_feedforward = 512; self.d_model = 256; self.dropout = 0.1
        self.dim_z = 256
        self.cad_max_total_len = CAD_MAX_TOTAL_LEN
        self.svg_max_total_len = SVG_MAX_TOTAL_LEN
        self.input_option = input_option


# ---- Accuracy computation (same logic as test_1) ----
def compute_accuracies(pred_cmd, pred_args, gt_cmd, gt_args, valid_len, cmd_mask, tolerance=3):
    cmd_correct = (pred_cmd[:valid_len] == gt_cmd[:valid_len]).sum()
    cmd_acc = cmd_correct / valid_len

    param_correct_list = []
    for j in range(valid_len):
        cmd = gt_cmd[j]
        if cmd in [CAD_SOL_IDX, CAD_EOS_IDX]:
            continue
        if pred_cmd[j] != cmd:
            continue

        tole = np.abs(pred_args[j] - gt_args[j]) < tolerance
        tole = tole.astype(int)

        if cmd == CAD_EXT_IDX:
            tole[-2:] = (pred_args[j] == gt_args[j]).astype(int)[-2:]
        elif cmd == CAD_ARC_IDX:
            tole[3] = (pred_args[j] == gt_args[j]).astype(int)[3]

        valid = tole[cmd_mask[cmd].astype(bool)].tolist()
        param_correct_list.extend(valid)

    param_acc = np.mean(param_correct_list) if param_correct_list else 1.0
    return cmd_acc, param_acc


# ---- Evaluation ----
def evaluate_on_split(sample_ids, model, data_root, cad_vec_z_dir, input_option, batch_size, device, cad_max_len, cmd_mask, save_dir=None):
    """Run inference on a list of data IDs and compute accuracies.

    Args:
        sample_ids: list of "sub/filename" IDs
        save_dir: 如果指定，将预测的 CAD vec 保存为 h5 到此目录
    Returns:
        list of dicts: {id, valid_len, cmd_acc, param_acc}
    """
    from dataset.paired_dataset import PairedDataset

    class _Cfg:
        pass
    cfg = _Cfg()
    cfg.data_root = data_root
    cfg.cad_vec_z_dir = cad_vec_z_dir
    cfg.input_option = input_option
    cfg.split_json = None  # we provide ids manually

    # Create dataset with given ids
    import h5py
    svg_dir = os.path.join(data_root, "svg_vec")
    cad_dir = os.path.join(data_root, "cad_vec")

    results = []
    n = len(sample_ids)

    for i in tqdm(range(0, n, batch_size), desc="推理"):
        batch_ids = sample_ids[i:i + batch_size]
        B = len(batch_ids)

        # Load SVG data
        svg_views, svg_commands, svg_args_list = [], [], []
        for did in batch_ids:
            parts = did.split('/')
            sub, fname = parts[0], parts[1]
            svg_npy = np.load(os.path.join(svg_dir, sub, fname + ".npy")).astype(np.int64)

            if input_option == "1x":
                svg_views.append(torch.tensor(svg_npy[300:, 0]))
                svg_commands.append(torch.tensor(svg_npy[300:, 1]))
                svg_args_list.append(torch.tensor(svg_npy[300:, 2:]))
            elif input_option == "3x":
                svg_views.append(torch.tensor(svg_npy[:300, 0]))
                svg_commands.append(torch.tensor(svg_npy[:300, 1]))
                svg_args_list.append(torch.tensor(svg_npy[:300, 2:]))
            else:
                svg_views.append(torch.tensor(svg_npy[:, 0]))
                svg_commands.append(torch.tensor(svg_npy[:, 1]))
                svg_args_list.append(torch.tensor(svg_npy[:, 2:]))

        svg_view = torch.nn.utils.rnn.pad_sequence(svg_views, batch_first=True, padding_value=PAD_VAL).to(device)
        svg_command = torch.nn.utils.rnn.pad_sequence(svg_commands, batch_first=True, padding_value=PAD_VAL).to(device)
        svg_args = torch.nn.utils.rnn.pad_sequence(svg_args_list, batch_first=True, padding_value=PAD_VAL).to(device)

        # Load CAD ground truth
        gt_commands = np.zeros((B, cad_max_len), dtype=np.int64)
        gt_args = np.zeros((B, cad_max_len, CAD_N_ARGS), dtype=np.int64)
        valid_lens = []

        for j, did in enumerate(batch_ids):
            parts = did.split('/')
            sub, fname = parts[0], parts[1]
            with h5py.File(os.path.join(cad_dir, sub, fname + ".h5"), "r") as fp:
                vec = fp["vec"][:]
            S = min(vec.shape[0], cad_max_len)
            gt_commands[j, :S] = vec[:S, 0]
            gt_args[j, :S] = vec[:S, 1:]

            eos_pos = np.where(gt_commands[j] == CAD_EOS_IDX)[0]
            vlen = eos_pos[0].item() if len(eos_pos) > 0 else S
            valid_lens.append(vlen + 1)  # +1 to include EOS

        # Encode SVG → z_svg
        with torch.no_grad():
            z_svg = model.forward_svg(svg_view, svg_command, svg_args)  # (1, B, 256)

        # Decode → CAD
        with torch.no_grad():
            cmd_logits, args_logits = model.cad_decoder(z_svg)  # S-first: (S, B, 6), (S, B, 16, 257)
            cmd_logits, args_logits = _make_batch_first(cmd_logits, args_logits)  # (B, S, 6), (B, S, 16, 257)

        pred_cmd = cmd_logits.argmax(dim=-1).cpu().numpy()      # (B, S)
        pred_args = args_logits.argmax(dim=-1).cpu().numpy() - 1  # (B, S, 16), undo -1 offset

        for j in range(B):
            cmd_acc, param_acc = compute_accuracies(
                pred_cmd[j], pred_args[j], gt_commands[j], gt_args[j],
                valid_lens[j], cmd_mask, tolerance=3
            )
            results.append({
                'id': batch_ids[j],
                'valid_len': valid_lens[j],
                'cmd_acc': round(cmd_acc, 6),
                'param_acc': round(param_acc, 6),
            })

            # Save predicted + GT CAD vec as h5
            if save_dir is not None:
                vlen = valid_lens[j]
                out_vec = np.zeros((vlen, 17), dtype=np.int64)
                out_vec[:, 0] = pred_cmd[j, :vlen]
                out_vec[:, 1:] = pred_args[j, :vlen]
                gt_vec_data = np.zeros((vlen, 17), dtype=np.int64)
                gt_vec_data[:, 0] = gt_commands[j, :vlen]
                gt_vec_data[:, 1:] = gt_args[j, :vlen]
                fname = batch_ids[j].split('/')[1] + ".h5"
                with h5py.File(os.path.join(save_dir, fname), "w") as fp:
                    fp.create_dataset("out_vec", data=out_vec)
                    fp.create_dataset("gt_vec", data=gt_vec_data)

    return results


def evaluate_zcad_baseline(sample_ids, model, data_root, cad_vec_z_dir, batch_size, device, cad_max_len, cmd_mask):
    """用预提取的 z_cad 直接解码，作为 DeepCAD decoder 的上限基准。

    Args:
        sample_ids: list of "sub/filename" IDs
    Returns:
        list of dicts: {id, valid_len, cmd_acc_zcad, param_acc_zcad}
    """
    import h5py
    cad_dir = os.path.join(data_root, "cad_vec")

    results = []
    n = len(sample_ids)

    for i in tqdm(range(0, n, batch_size), desc="z_cad基线"):
        batch_ids = sample_ids[i:i + batch_size]
        B = len(batch_ids)

        # Load z_cad from precomputed files
        z_cad_list = []
        gt_commands = np.zeros((B, cad_max_len), dtype=np.int64)
        gt_args = np.zeros((B, cad_max_len, CAD_N_ARGS), dtype=np.int64)
        valid_lens = []

        for j, did in enumerate(batch_ids):
            parts = did.split('/')
            sub, fname = parts[0], parts[1]

            # Load z_cad
            z_h5_path = os.path.join(cad_vec_z_dir, sub, fname + ".h5")
            with h5py.File(z_h5_path, "r") as fp:
                z = torch.tensor(fp["cad_vec_z"][:], dtype=torch.float32)
            z_cad_list.append(z)

            # Load GT
            with h5py.File(os.path.join(cad_dir, sub, fname + ".h5"), "r") as fp:
                vec = fp["vec"][:]
            S = min(vec.shape[0], cad_max_len)
            gt_commands[j, :S] = vec[:S, 0]
            gt_args[j, :S] = vec[:S, 1:]

            eos_pos = np.where(gt_commands[j] == CAD_EOS_IDX)[0]
            vlen = eos_pos[0].item() if len(eos_pos) > 0 else S
            valid_lens.append(vlen + 1)

        # Stack z_cad → (B, 256) → expand to (1, B, 256) for decoder
        z_cad = torch.stack(z_cad_list).to(device).unsqueeze(0)  # (1, B, 256)

        # Decode
        with torch.no_grad():
            cmd_logits, args_logits = model.cad_decoder(z_cad)
            cmd_logits, args_logits = _make_batch_first(cmd_logits, args_logits)

        pred_cmd = cmd_logits.argmax(dim=-1).cpu().numpy()
        pred_args = args_logits.argmax(dim=-1).cpu().numpy() - 1

        for j in range(B):
            cmd_acc, param_acc = compute_accuracies(
                pred_cmd[j], pred_args[j], gt_commands[j], gt_args[j],
                valid_lens[j], cmd_mask, tolerance=3
            )
            results.append({
                'id': batch_ids[j],
                'valid_len': valid_lens[j],
                'cmd_acc_zcad': round(cmd_acc, 6),
                'param_acc_zcad': round(param_acc, 6),
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate SVG-to-CAD end-to-end accuracy")
    parser.add_argument('--svg_ckpt', type=str, required=True, help='Path to trained SVG encoder checkpoint')
    parser.add_argument('--deepcad_ckpt', type=str, default='deepcad_ae_ckpt/ckpt_epoch1000.pth')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--split', type=str, default='both', choices=['train', 'test', 'both'],
                        help='Which split to evaluate (default: both)')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='Number of samples per split (default: all)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_results', action='store_true',
                        help='Save predicted CAD vec as h5 files')
    parser.add_argument('--exp_dir', type=str, default='proj_log/contrastive_cl',
                        help='Experiment directory for saving results')
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    deepcad_ckpt = os.path.join(project_root, args.deepcad_ckpt)
    data_root = os.path.join(project_root, args.data_root)
    cad_vec_z_dir = os.path.join(data_root, "cad_vec_z")
    split_json = os.path.join(data_root, "train_val_test_split.json")
    svg_ckpt = args.svg_ckpt

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    # Load split
    with open(split_json) as f:
        split = json.load(f)

    # Build model
    cfg_deepcad = DeepCADConfig()
    cfg_svg = SVGConfig("4x")
    model = ContrastiveModel(cfg_deepcad, cfg_svg).to(device)

    print(f"加载 DeepCAD 权重: {deepcad_ckpt}")
    dckpt = torch.load(deepcad_ckpt, map_location=device)
    model.cad_encoder.load_state_dict(dckpt['model_state_dict'], strict=True)
    model.set_decoder(model.cad_encoder.decoder)
    model.freeze_cad_encoder()

    print(f"加载 SVG Encoder 权重: {svg_ckpt}")
    sckpt = torch.load(svg_ckpt, map_location=device)
    model.svg_encoder.load_state_dict(sckpt['svg_encoder_state_dict'])

    model.eval()
    print("模型加载完成\n")

    cmd_mask = CAD_CMD_ARGS_MASK.astype(bool)

    # Determine which splits to evaluate
    splits_to_run = ['train', 'test'] if args.split == 'both' else [args.split]

    all_merged = {}
    for phase in splits_to_run:
        ids = split[phase]
        if args.n_samples is not None:
            ids = ids[:args.n_samples]
        n_eval = len(ids)
        print(f"{'='*60}")
        print(f"{phase} 评估 ({n_eval} 样本) — SVG→z_svg→Decode")
        print(f"{'='*60}")

        save_dir = None
        if args.save_results:
            save_dir = os.path.join(project_root, args.exp_dir, f"{phase}_results")
            os.makedirs(save_dir, exist_ok=True)

        svg_results = evaluate_on_split(
            ids, model, data_root, cad_vec_z_dir,
            "4x", args.batch_size, device, CAD_MAX_TOTAL_LEN, cmd_mask,
            save_dir=save_dir
        )

        print(f"\n{'='*60}")
        print(f"{phase} z_cad 基线评估 ({n_eval} 样本) — z_cad→Decode")
        print(f"{'='*60}")
        zcad_results = evaluate_zcad_baseline(
            ids, model, data_root, cad_vec_z_dir,
            args.batch_size, device, CAD_MAX_TOTAL_LEN, cmd_mask
        )

        svg_df = pd.DataFrame(svg_results)
        zc_df = pd.DataFrame(zcad_results)
        merged = svg_df.merge(zc_df[['id', 'cmd_acc_zcad', 'param_acc_zcad']], on='id')
        all_merged[phase] = merged

    # Summarize
    print(f"\n{'='*60}")
    print(f"汇总")
    print(f"{'='*60}")
    print(f"                {'z_svg解码':>28s}  {'z_cad解码(上限)':>28s}")
    for phase in splits_to_run:
        df = all_merged[phase]
        print(f"{phase}集  命令准确率: {df['cmd_acc'].mean():.4f}              {df['cmd_acc_zcad'].mean():.4f}")
        print(f"       参数准确率: {df['param_acc'].mean():.4f}              {df['param_acc_zcad'].mean():.4f}")

    # Save Excel
    out_dir = os.path.dirname(os.path.abspath(__file__))
    xlsx_path = os.path.join(out_dir, "test_7_eval_acc.xlsx")
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        summary_rows = []
        for phase in splits_to_run:
            df = all_merged[phase]
            df.to_excel(writer, sheet_name=f'{phase}集准确率', index=False)
            summary_rows.append({
                'split': phase,
                'n_samples': len(df),
                'cmd_acc_svg': df['cmd_acc'].mean(),
                'param_acc_svg': df['param_acc'].mean(),
                'cmd_acc_zcad': df['cmd_acc_zcad'].mean(),
                'param_acc_zcad': df['param_acc_zcad'].mean(),
            })
        summary = pd.DataFrame(summary_rows)
        summary.to_excel(writer, sheet_name='汇总', index=False)

    print(f"\n结果已保存至: {xlsx_path}")


if __name__ == '__main__':
    main()
