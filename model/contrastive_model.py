"""
Contrastive learning model.
Aligns SVG encoder latent space to DeepCAD's frozen latent space via InfoNCE loss.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .deepcad_ae import CADTransformer
from .svg_encoder import SVGEncoder


class ContrastiveModel(nn.Module):
    """
    Contrastive model for SVG-to-CAD latent space alignment.

    Training:
        z_svg = svg_encoder(svg_view, svg_command, svg_args)
        z_cad = cad_encoder(cad_command, cad_args)  # frozen
        loss = InfoNCE(z_svg, z_cad)

    Inference:
        z_svg = svg_encoder(svg_view, svg_command, svg_args)
        cad_outputs = cad_decoder(z_svg)  # frozen DeepCAD decoder
    """
    def __init__(self, cfg_deepcad, cfg_svg):
        """初始化对比学习模型，包含 SVG Encoder、CAD Encoder 及（后续设置的）CAD Decoder。

        Args:
            cfg_deepcad: DeepCAD 的配置对象
            cfg_svg: SVG Encoder 的配置对象
        """
        super().__init__()
        self.svg_encoder = SVGEncoder(cfg_svg)
        self.cad_encoder = CADTransformer(cfg_deepcad)
        self.cad_decoder = None  # set after loading weights

    def forward_svg(self, svg_view, svg_command, svg_args):
        """将 SVG 序列编码为潜向量 z_svg。

        Args:
            svg_view: 视角张量，shape (N, S)
            svg_command: 命令张量，shape (N, S)
            svg_args: 参数张量，shape (N, S, svg_n_args)

        Returns:
            潜向量 z_svg，shape (1, N, 256)
        """
        return self.svg_encoder(svg_view, svg_command, svg_args)

    def forward_cad(self, cad_command, cad_args):
        """将 CAD 序列编码为潜向量 z_cad（对比学习期间冻结）。

        Args:
            cad_command: 命令张量，shape (N, S)
            cad_args: 参数张量，shape (N, S, CAD_N_ARGS)

        Returns:
            潜向量 z_cad，shape (N, 256)
        """
        with torch.no_grad():
            z = self.cad_encoder(cad_command, cad_args, encode_mode=True)
        return z

    def decode(self, z_svg):
        """使用冻结的 DeepCAD Decoder 从潜向量解码为 CAD 序列。

        Args:
            z_svg: SVG Encoder 输出的潜向量，shape (N, 256) 或 (1, N, 256)

        Returns:
            dict，包含 command_logits 和 args_logits
        """
        if self.cad_decoder is None:
            raise RuntimeError("cad_decoder not set. Call set_decoder() first.")
        with torch.no_grad():
            # Decoder 返回 tuple (command_logits, args_logits)
            command_logits, args_logits = self.cad_decoder(z_svg)
        return {"command_logits": command_logits, "args_logits": args_logits}

    def set_decoder(self, decoder):
        """设置预训练的 DeepCAD Decoder 并冻结其参数。

        Args:
            decoder: DeepCAD 的 Decoder 模块
        """
        self.cad_decoder = decoder
        for p in self.cad_decoder.parameters():
            p.requires_grad = False

    def freeze_cad_encoder(self):
        """冻结 CAD Encoder 的所有参数，使其在训练中不更新。"""
        for p in self.cad_encoder.parameters():
            p.requires_grad = False


class ContrastiveLoss(nn.Module):
    """对称 InfoNCE 对比损失（CLIP 风格），使用余弦相似度对齐 SVG 和 CAD 潜空间。

    Args:
        temperature: 温度系数，默认 0.07
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / temperature))

    def forward(self, z_svg, z_cad):
        """计算对称 InfoNCE 损失及监控指标。

        Args:
            z_svg: SVG 潜向量，shape (1, N, 256) 或 (N, 256)
            z_cad: CAD 潜向量，shape (N, 1, 256) 或 (N, 256)

        Returns:
            tuple: (loss, metrics_dict)
                - loss: 对称 InfoNCE 损失标量
                - metrics_dict: 包含 loss_contrastive, pos_sim, neg_sim, margin
        """
        # z_svg: (1, N, 256) -> (N, 256)
        # z_cad: (N, 1, 256) -> (N, 256)
        z_svg = z_svg.squeeze(0)
        z_cad = z_cad.squeeze(1)

        # L2 normalize
        z_svg = F.normalize(z_svg, p=2, dim=-1)
        z_cad = F.normalize(z_cad, p=2, dim=-1)

        N = z_svg.size(0)

        # Cosine similarity matrix: [N, N]
        logit_scale = self.logit_scale.exp() # 这个是 可学习的温度参数，初始值为 1/temperature
        logits_svg2cad = logit_scale * (z_svg @ z_cad.t())
        logits_cad2svg = logit_scale * (z_cad @ z_svg.t())

        # Labels: diagonal is positive pair
        labels = torch.arange(N, device=z_svg.device) # 这个是

        loss_svg2cad = F.cross_entropy(logits_svg2cad, labels)
        loss_cad2svg = F.cross_entropy(logits_cad2svg, labels)
        loss = (loss_svg2cad + loss_cad2svg) / 2.0

        # Monitoring metrics
        with torch.no_grad():
            cos_sim = z_svg @ z_cad.t()
            pos_sim = cos_sim.diag().mean()
            neg_sim = (cos_sim.sum() - cos_sim.diag().sum()) / (N * (N - 1)) if N > 1 else torch.tensor(0.0)
            margin = pos_sim - neg_sim

        return loss, {
            "loss_contrastive": loss,
            "pos_sim": pos_sim,
            "neg_sim": neg_sim,
            "margin": margin,
        }
