"""
Contrastive Learning inference & evaluation.
Uses trained SVG encoder + frozen DeepCAD decoder for end-to-end CAD generation.
"""
import os
import sys
import argparse
from tqdm import tqdm

import torch
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.macro import *
from model.contrastive_model import ContrastiveModel
from dataset.paired_dataset import get_dataloader
from trainer.trainer_cl import TrainerContrastive
from train_cl import DeepCADConfig, SVGConfig


def logits2vec(outputs, device='cuda'):
    """将网络输出的 logits 转换为 CAD 向量（argmax + 掩码过滤无效参数）。

    Args:
        outputs: 包含 command_logits 和 args_logits 的字典
        device: 计算设备

    Returns:
        numpy 数组，shape (N, S, 1 + n_args)，最后一维为 [command, args...]
    """
    out_command = torch.argmax(torch.softmax(outputs['command_logits'], dim=-1), dim=-1)
    out_args = torch.argmax(torch.softmax(outputs['args_logits'], dim=-1), dim=-1) - 1

    mask = ~torch.tensor(CAD_CMD_ARGS_MASK).bool().to(device)[out_command.long()]
    out_args[mask] = -1

    out_cad_vec = torch.cat([out_command.unsqueeze(-1), out_args], dim=-1)
    return out_cad_vec.detach().cpu().numpy()


def evaluate_accuracy(all_out_vecs, all_gt_vecs, tolerance=3):
    """计算命令和参数的准确率（遵循 DeepCAD 评估逻辑）。

    Args:
        all_out_vecs: 预测的 CAD 向量列表
        all_gt_vecs: 真实的 CAD 向量列表
        tolerance: 参数容差，默认 3

    Returns:
        dict，包含 avg_cmd_acc, avg_param_acc, each_cmd_cnt, each_cmd_acc, each_param_acc, args_mask
    """
    avg_cmd_acc = []
    avg_param_acc = []

    each_cmd_cnt = np.zeros(len(CAD_COMMANDS))
    each_cmd_acc = np.zeros(len(CAD_COMMANDS))

    args_mask = CAD_CMD_ARGS_MASK.astype(float)
    n_args = args_mask.shape[1]
    each_param_cnt = np.zeros_like(args_mask)
    each_param_acc = np.zeros_like(args_mask)

    for out_vec, gt_vec in zip(all_out_vecs, all_gt_vecs):
        out_cmd = out_vec[:, 0]
        gt_cmd = gt_vec[:, 0]
        out_param = out_vec[:, 1:]
        gt_param = gt_vec[:, 1:]

        cmd_acc = (out_cmd == gt_cmd).astype(int)
        param_acc_list = []

        for j in range(len(gt_cmd)):
            cmd = gt_cmd[j]
            each_cmd_cnt[cmd] += 1
            each_cmd_acc[cmd] += cmd_acc[j]
            if cmd in [CAD_SOL_IDX, CAD_EOS_IDX]:
                continue

            if out_cmd[j] == gt_cmd[j]:
                tole_acc = (np.abs(out_param[j] - gt_param[j]) < tolerance).astype(int)
                if cmd == CAD_EXT_IDX:
                    tole_acc[-2:] = (out_param[j] == gt_param[j]).astype(int)[-2:]
                elif cmd == CAD_ARC_IDX:
                    tole_acc[3] = (out_param[j] == gt_param[j]).astype(int)[3]

                valid = tole_acc[args_mask[cmd].astype(bool)].tolist()
                param_acc_list.extend(valid)
                each_param_cnt[cmd, np.arange(n_args)] += 1
                each_param_acc[cmd, np.arange(n_args)] += tole_acc

        if param_acc_list:
            avg_param_acc.append(np.mean(param_acc_list))
        avg_cmd_acc.append(np.mean(cmd_acc))

    return {
        "avg_cmd_acc": np.mean(avg_cmd_acc),
        "avg_param_acc": np.mean(avg_param_acc),
        "each_cmd_cnt": each_cmd_cnt,
        "each_cmd_acc": each_cmd_acc / (each_cmd_cnt + 1e-6),
        "each_param_acc": each_param_acc * args_mask / (each_param_cnt * args_mask + 1e-6),
        "args_mask": args_mask,
    }


def main():
    """推理/评估入口：加载 SVG Encoder 和 DeepCAD 权重，在测试集上生成 CAD 并评估准确率。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--svg_ckpt', type=str, required=True,
                        help='Path to contrastive learning checkpoint (.pth)')
    parser.add_argument('--deepcad_ckpt', type=str, required=True,
                        help='Path to DeepCAD pretrained AE checkpoint (.pth)')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--input_option', type=str, default='4x')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('-g', '--gpu_ids', type=str, default='0')
    parser.add_argument('--drawing2cad_ckpt', type=str, default=None,
                        help='Optional: original Drawing2CAD checkpoint for comparison')
    parser.add_argument('--proj_dir', type=str, default='proj_log')
    parser.add_argument('--exp_name', type=str, default='contrastive_cl')
    args = parser.parse_args()

    if args.gpu_ids is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_ids)

    # Build configs
    cfg_deepcad = DeepCADConfig()
    cfg_svg = SVGConfig(args.input_option)

    class ExpConfig:
        pass
    cfg = ExpConfig()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    cfg.cfg_deepcad = cfg_deepcad
    cfg.cfg_svg = cfg_svg
    cfg.exp_dir = os.path.join(cfg.proj_dir, cfg.exp_name)
    cfg.log_dir = os.path.join(cfg.exp_dir, 'log')
    cfg.model_dir = os.path.join(cfg.exp_dir, 'model')
    cfg.split_json = os.path.join(cfg.data_root, "filtered_data.json")

    # Create model
    net = ContrastiveModel(cfg_deepcad, cfg_svg).cuda()
    net.eval()

    # Load DeepCAD weights for encoder + decoder
    deepcad_ckpt = torch.load(args.deepcad_ckpt, map_location='cuda')
    net.cad_encoder.load_state_dict(deepcad_ckpt['model_state_dict'], strict=True)
    net.set_decoder(net.cad_encoder.decoder)
    net.freeze_cad_encoder()

    # Load SVG encoder weights
    svg_ckpt = torch.load(args.svg_ckpt, map_location='cuda')
    net.svg_encoder.load_state_dict(svg_ckpt['svg_encoder_state_dict'])
    print("Weights loaded.")

    # Build output dir
    out_dir = os.path.join(cfg.exp_dir, 'test_results')
    os.makedirs(out_dir, exist_ok=True)

    # Load test data
    test_loader = get_dataloader('test', cfg, shuffle=False)
    print(f"Test samples: {len(test_loader.dataset)}")

    all_out_vecs = []
    all_gt_vecs = []

    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(test_loader, desc="Testing")):
            svg_view = data['svg_view'].cuda()
            svg_command = data['svg_command'].cuda()
            svg_args = data['svg_args'].cuda()
            cad_command = data['cad_command']
            cad_args = data['cad_args']
            data_ids = data['id']

            z_svg = net.forward_svg(svg_view, svg_command, svg_args)
            outputs = net.decode(z_svg)

            batch_out_vecs = logits2vec(outputs, 'cuda')
            gt_vecs = torch.cat([cad_command.unsqueeze(-1), cad_args], dim=-1).squeeze(1).numpy()

            for j in range(batch_out_vecs.shape[0]):
                out_vec = batch_out_vecs[j]
                gt_vec = gt_vecs[j]
                gt_cmd = gt_vec[:, 0]
                seq_len = (gt_cmd == CAD_EOS_IDX).nonzero()[0][0] if (gt_cmd == CAD_EOS_IDX).any() else len(gt_cmd)

                all_out_vecs.append(out_vec[:seq_len])
                all_gt_vecs.append(gt_vec[:seq_len])

                # Save individual result
                did = data_ids[j]
                save_path = os.path.join(out_dir, f'{did}_vec.h5')
                with h5py.File(save_path, 'w') as f:
                    f.create_dataset('out_vec', data=out_vec[:seq_len].astype(np.int32))
                    f.create_dataset('gt_vec', data=gt_vec[:seq_len].astype(np.int32))

    # Evaluate
    results = evaluate_accuracy(all_out_vecs, all_gt_vecs)

    print("\n" + "=" * 60)
    print("Evaluation Results (Contrastive Learning)")
    print("=" * 60)
    print(f"  avg command acc (ACC_cmd): {results['avg_cmd_acc']:.4f}")
    print(f"  avg param acc (ACC_param): {results['avg_param_acc']:.4f}")
    print(f"  each command count: {results['each_cmd_cnt']}")
    print(f"  each command acc:   {results['each_cmd_acc']}")
    for i, cmd in enumerate(CAD_COMMANDS):
        mask = results['args_mask'][i].astype(bool)
        if mask.any():
            print(f"  {cmd} param acc: {results['each_param_acc'][i][mask]}")
    print("=" * 60)


if __name__ == '__main__':
    main()
