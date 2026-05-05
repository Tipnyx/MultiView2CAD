"""test_4: 验证 Step 4 完整管线 —— SVG Encoder + 预计算 z_cad + ContrastiveLoss + Decoder"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np

from config.macro import *
from model.contrastive_model import ContrastiveModel, ContrastiveLoss
from model.deepcad_ae import CADTransformer
from model.svg_encoder import SVGEncoder
from dataset.paired_dataset import PairedDataset, get_dataloader


# ---- 配置 ----
class DeepCADConfig:
    def __init__(self):
        self.args_dim = ARGS_DIM
        self.n_args = CAD_N_ARGS
        self.n_commands = len(CAD_COMMANDS)
        self.n_layers = 4; self.n_layers_decode = 4; self.n_heads = 8
        self.dim_feedforward = 512; self.d_model = 256; self.dropout = 0.1
        self.dim_z = 256; self.use_group_emb = True
        self.max_n_ext = CAD_MAX_N_EXT; self.max_n_loops = CAD_MAX_N_LOOPS
        self.max_n_curves = CAD_MAX_N_CURVES
        self.max_num_groups = 30; self.max_total_len = CAD_MAX_TOTAL_LEN


class SVGConfig:
    def __init__(self, input_option="4x"):
        self.args_dim = ARGS_DIM
        self.cad_n_args = CAD_N_ARGS; self.svg_n_args = SVG_N_ARGS
        self.svg_n_commands = len(SVG_COMMANDS)
        self.n_layers = 4; self.n_layers_decode = 4; self.n_heads = 8
        self.dim_feedforward = 512; self.d_model = 256; self.dropout = 0.1
        self.dim_z = 256
        self.cad_max_total_len = CAD_MAX_TOTAL_LEN
        self.svg_max_total_len = SVG_MAX_TOTAL_LEN
        self.input_option = input_option


class ExpConfig:
    pass


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_4_output.txt")

    with open(out_path, 'w', encoding='utf-8') as log:
        def plog(s):
            print(s); log.write(s + '\n')

        plog("=" * 60)
        plog("test_4: 完整管线验证")
        plog("=" * 60)

        # 1. 构建配置和模型
        cfg_dc = DeepCADConfig()
        cfg_svg = SVGConfig("4x")
        model = ContrastiveModel(cfg_dc, cfg_svg)

        plog("\n1. 模型构建完成")
        plog(f"   SVG Encoder 参数数: {sum(p.numel() for p in model.svg_encoder.parameters()):,}")
        plog(f"   CAD Encoder 参数数: {sum(p.numel() for p in model.cad_encoder.parameters()):,}")

        # 2. 加载 DeepCAD 权重
        ckpt_path = os.path.join(project_root, "deepcad_ae_ckpt", "ckpt_epoch1000.pth")
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model.cad_encoder.load_state_dict(ckpt['model_state_dict'], strict=True)
        model.set_decoder(model.cad_encoder.decoder)
        model.freeze_cad_encoder()
        plog(f"\n2. DeepCAD 权重加载完成，CAD Encoder/Decoder 已冻结")

        # 3. 创建数据集（小批量）
        cfg = ExpConfig()
        cfg.data_root = os.path.join(project_root, "data")
        cfg.cad_vec_z_dir = os.path.join(project_root, "data", "cad_vec_z")
        cfg.input_option = "4x"
        cfg.split_json = os.path.join(project_root, "data", "train_val_test_split.json")
        cfg.batch_size = 8
        cfg.num_workers = 0

        dl = get_dataloader('train', cfg, shuffle=False)
        batch = next(iter(dl))
        plog(f"\n3. 数据加载: batch_size={cfg.batch_size}")
        plog(f"   svg_view:    {batch['svg_view'].shape}")
        plog(f"   svg_command: {batch['svg_command'].shape}")
        plog(f"   svg_args:    {batch['svg_args'].shape}")
        plog(f"   z_cad:       {batch['z_cad'].shape}  (预计算)")

        # 4. SVG 前向编码
        model.train()
        z_svg = model.forward_svg(batch['svg_view'], batch['svg_command'], batch['svg_args'])
        z_cad = batch['z_cad']  # 预计算，不需要重编码
        plog(f"\n4. 编码结果:")
        plog(f"   z_svg: {z_svg.shape}  norm range=[{z_svg.norm(dim=-1).min().item():.4f}, {z_svg.norm(dim=-1).max().item():.4f}]")
        plog(f"   z_cad: {z_cad.shape}  norm range=[{z_cad.norm(dim=-1).min().item():.4f}, {z_cad.norm(dim=-1).max().item():.4f}]")

        # 5. 对比损失
        loss_fn = ContrastiveLoss(temperature=0.07)
        loss, metrics = loss_fn(z_svg, z_cad)
        plog(f"\n5. 对比损失:")
        plog(f"   loss:          {loss.item():.4f}")
        plog(f"   pos_sim:       {metrics['pos_sim'].item():.4f}")
        plog(f"   neg_sim:       {metrics['neg_sim'].item():.4f}")
        plog(f"   margin:        {metrics['margin'].item():.4f}")
        plog(f"   temperature:   {loss_fn.logit_scale.exp().item():.4f}")

        # 期望: loss ≈ log(N)=log(8)=2.08，pos_sim 接近 0（初始随机），neg_sim≈0
        expected_loss = np.log(cfg.batch_size)
        plog(f"   期望 loss ≈ log({cfg.batch_size}) = {expected_loss:.4f}")

        # 6. 反向传播测试
        loss.backward()
        has_grad = any(p.grad is not None for p in model.svg_encoder.parameters())
        cad_frozen = all(p.grad is None for p in model.cad_encoder.parameters())
        plog(f"\n6. 反向传播:")
        plog(f"   SVG Encoder 有梯度: {has_grad} (期望 True)")
        plog(f"   CAD Encoder 无梯度: {cad_frozen} (期望 True)")

        # 7. Decoder 推理测试
        model.eval()
        with torch.no_grad():
            out = model.decode(z_svg)
        plog(f"\n7. Decoder 推理:")
        plog(f"   command_logits: {out['command_logits'].shape}")
        plog(f"   args_logits:    {out['args_logits'].shape}")

        # 8. 汇总
        all_ok = (has_grad and cad_frozen
                  and z_svg.shape == (1, cfg.batch_size, 256)
                  and z_cad.shape == (cfg.batch_size, 256))
        plog(f"\n{'='*60}")
        if all_ok:
            plog("[OK] test_4 全部验证通过")
        else:
            plog("[FAIL] test_4 存在异常")
        plog("=" * 60)


if __name__ == '__main__':
    main()
