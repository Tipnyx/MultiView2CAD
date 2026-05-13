"""
Contrastive Learning training entry point.
Aligns SVG encoder latent space with DeepCAD's frozen latent space.
python train_cl.py --nr_epochs 300 --batch_size 256 --save_frequency 50 --lambda_mse 0.1 --input_option 4x --exp_name cl_01mse_4x_lr01 --min_lr_ratio 0.1
tensorboard --logdir=proj_log/contrastive_cl/log
"""
import os
import sys
import argparse
from collections import OrderedDict
from tqdm import tqdm

import torch
import numpy as np
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.macro import *
from dataset.paired_dataset import get_dataloader
from trainer.trainer_cl import TrainerContrastive


# ---- Config classes ----

class DeepCADConfig:
    """DeepCAD AE 的配置类，匹配原版 ConfigAE 默认值。"""
    def __init__(self):
        self.args_dim = ARGS_DIM
        self.n_args = CAD_N_ARGS
        self.n_commands = len(CAD_COMMANDS)

        self.n_layers = 4
        self.n_layers_decode = 4
        self.n_heads = 8
        self.dim_feedforward = 512
        self.d_model = 256
        self.dropout = 0.3
        self.dim_z = 256
        self.use_group_emb = True

        self.max_n_ext = CAD_MAX_N_EXT
        self.max_n_loops = CAD_MAX_N_LOOPS
        self.max_n_curves = CAD_MAX_N_CURVES
        self.max_num_groups = 30
        self.max_total_len = CAD_MAX_TOTAL_LEN


class SVGConfig:
    """SVG Encoder 的配置类，匹配 Drawing2CAD 默认值。

    Args:
        input_option: 输入视图选项（"1x", "3x", "4x"），默认 "4x"
    """
    def __init__(self, input_option="4x"):
        self.args_dim = ARGS_DIM
        self.cad_n_args = CAD_N_ARGS
        self.svg_n_args = SVG_N_ARGS
        self.svg_n_commands = len(SVG_COMMANDS)

        self.n_layers = 4
        self.n_layers_decode = 4
        self.n_heads = 8
        self.dim_feedforward = 512
        self.d_model = 256
        self.dropout = 0.1
        self.dim_z = 256

        self.cad_max_total_len = CAD_MAX_TOTAL_LEN
        self.svg_max_total_len = SVG_MAX_TOTAL_LEN
        self.input_option = input_option


def parse_args():
    """解析命令行参数并返回命名空间。

    Returns:
        argparse.Namespace，包含训练所需的所有命令行参数
    """
    parser = argparse.ArgumentParser(description="Contrastive Learning for SVG-to-CAD alignment")

    # Paths
    parser.add_argument('--deepcad_ckpt', type=str, default='deepcad_ae_ckpt/ckpt_epoch1000.pth',
                        help='Path to DeepCAD pretrained AE checkpoint (.pth)')
    parser.add_argument('--data_root', type=str, default='data',
                        help='Root data directory (contains svg_vec/ and cad_vec/)')
    parser.add_argument('--proj_dir', type=str, default='proj_log',
                        help='Project log directory')
    parser.add_argument('--exp_name', type=str, default='contrastive_cl',
                        help='Experiment name')
    parser.add_argument('--input_option', type=str, default='4x',
                        choices=['1x', '3x', '4x'])

    # Training
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--nr_epochs', type=int, default=300) # 
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--temperature', type=float, default=0.07)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--warmup_step', type=int, default=2000)
    parser.add_argument('--min_lr_ratio', type=float, default=0.01,
                        help='Minimum LR as fraction of base_lr (cosine floor)')
    parser.add_argument('--lambda_mse', type=float, default=0.1,
                        help='MSE auxiliary loss weight (0 = InfoNCE only)')
    parser.add_argument('--val_frequency', type=int, default=5,
                        help='Validate every N epochs')
    parser.add_argument('--save_frequency', type=int, default=50)

    # Resume
    parser.add_argument('--continue', dest='cont', action='store_true')
    parser.add_argument('--ckpt', type=str, default='latest')

    # GPU
    parser.add_argument('-g', '--gpu_ids', type=str, default='0')

    return parser.parse_args()


def main():
    """对比学习训练入口：解析参数、构建模型、加载 DeepCAD 权重、执行训练循环。"""
    args = parse_args()

    if args.gpu_ids is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_ids)

    # Build configs
    cfg_deepcad = DeepCADConfig()
    cfg_svg = SVGConfig(args.input_option)

    # Build experiment config
    class ExpConfig:
        pass
    cfg = ExpConfig()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    cfg.cfg_deepcad = cfg_deepcad
    cfg.cfg_svg = cfg_svg

    # Experiment paths
    cfg.exp_dir = os.path.join(cfg.proj_dir, cfg.exp_name)
    cfg.log_dir = os.path.join(cfg.exp_dir, 'log')
    cfg.model_dir = os.path.join(cfg.exp_dir, 'model')
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.model_dir, exist_ok=True)

    # Data config
    cfg.split_json = os.path.join(cfg.data_root, "train_val_test_split.json")
    cfg.cad_vec_z_dir = os.path.join(cfg.data_root, "cad_vec_z")

    # Compute total training steps for LR scheduler
    with open(cfg.split_json) as f:
        n_train = len(json.load(f)['train'])
    cfg.total_steps = (n_train // cfg.batch_size) * cfg.nr_epochs

    # Create trainer
    tr_agent = TrainerContrastive(cfg)

    # Load DeepCAD weights
    tr_agent.load_deepcad_weights(cfg.deepcad_ckpt)

    # Resume if needed
    if cfg.cont:
        tr_agent.load_ckpt(cfg.ckpt)

    # Create dataloaders
    train_loader = get_dataloader('train', cfg, shuffle=True)
    val_loader = get_dataloader('validation', cfg, shuffle=False)

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Training loop
    clock = tr_agent.clock

    for e in range(clock.epoch, cfg.nr_epochs + 1):
        pbar = tqdm(train_loader)
        epoch_losses = []
        for b, data in enumerate(pbar):
            _, loss_dict = tr_agent.train_func(data)

            pbar.set_description(f"EPOCH[{e}][{b}]")
            pbar.set_postfix(OrderedDict({
                k: f"{v.item():.4f}" if torch.is_tensor(v) else f"{v:.4f}"
                for k, v in loss_dict.items()
            }))

            epoch_losses.append(loss_dict)
            clock.tick()
            tr_agent.update_learning_rate()

        # Epoch average
        epoch_avg = {}
        for k in epoch_losses[0].keys():
            vals = [ld[k].item() if torch.is_tensor(ld[k]) else ld[k] for ld in epoch_losses]
            epoch_avg[k] = np.mean(vals)
        print(f"  [EPOCH {e} avg] " +
              "  ".join(f"{k}={epoch_avg[k]:.4f}" for k in epoch_avg))

        clock.tock()

        # Full validation every N epochs
        if e % cfg.val_frequency == 0:
            val_metrics = {}
            for val_data in val_loader:
                _, vd = tr_agent.val_func(val_data)
                for k, v in vd.items():
                    val = v.item() if torch.is_tensor(v) else v
                    val_metrics.setdefault(k, []).append(val)
            val_avg = {k: np.mean(v) for k, v in val_metrics.items()}
            print(f"\n  [VAL epoch={e}] " +
                  "  ".join(f"{k}={val_avg[k]:.4f}" for k in val_avg))

        if e % cfg.save_frequency == 0:
            tr_agent.save_ckpt()
            tr_agent.save_ckpt('latest')


if __name__ == '__main__':
    main()
