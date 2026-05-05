"""
SVG Encoder module (standalone, adapted from Drawing2CAD/model/model.py).
Encodes SVG view+command+args sequences into a 256-dim latent vector.
"""
import torch
import torch.nn as nn
from .layers.transformer import *
from .layers.improved_transformer import *
from .layers.positional_encoding import *

# Constants
SVG_EOS_IDX = 1


def _get_key_padding_mask_svg(commands, seq_dim=0):
    """根据 SVG 命令序列中的 EOS 标记生成 Transformer key_padding_mask。

    Args:
        commands: 命令序列张量，shape (S, N) 或 (N, S)
        seq_dim: 序列所在的维度，0 或 1

    Returns:
        布尔掩码张量，shape (N, S)，EOS 位置为 True
    """
    with torch.no_grad():
        key_padding_mask = commands == SVG_EOS_IDX
        if seq_dim == 0:
            return key_padding_mask.transpose(0, 1)
        return key_padding_mask


def _get_padding_mask_svg(commands, seq_dim=0, extended=False):
    """生成用于加权平均的 padding 掩码（EOS 之前的有效位置为 1，之后为 0）。

    Args:
        commands: 命令序列张量，shape (S, N) 或 (N, S)
        seq_dim: 序列所在的维度
        extended: 是否将掩码扩展到包含最终的 EOS 位置

    Returns:
        float 掩码张量，有效位置为 1.0，padding 为 0.0
    """
    with torch.no_grad():
        padding_mask = (commands == SVG_EOS_IDX).cumsum(dim=seq_dim) == 0
        padding_mask = padding_mask.float()
        if extended:
            S = commands.size(seq_dim)
            torch.narrow(padding_mask, seq_dim, 3, S-3).add_(torch.narrow(padding_mask, seq_dim, 0, S-3)).clamp_(max=1)
        if seq_dim == 0:
            return padding_mask.unsqueeze(-1)
        return padding_mask


class SVGEmbedding(nn.Module):
    """SVG 序列的嵌入层：视角嵌入 + 命令嵌入 + 参数嵌入 + 位置编码。

    Args:
        cfg: 配置对象，需包含 input_option, svg_n_commands, args_dim, svg_n_args, d_model
        seq_len: 最大序列长度
    """
    def __init__(self, cfg, seq_len):
        super().__init__()
        if cfg.input_option == "3x" or cfg.input_option == "4x":
            self.view_embed = nn.Embedding(4, 4)
            self.command_embed = nn.Embedding(cfg.svg_n_commands, 8)
        if cfg.input_option == "1x":
            self.command_embed = nn.Embedding(cfg.svg_n_commands, 12)

        args_dim = cfg.args_dim + 1
        self.args_embed = nn.Embedding(args_dim, 64, padding_idx=0)
        self.args_mlp = nn.Linear(64 * cfg.svg_n_args, 128)
        self.mlp = nn.Linear(4 + 8 + 128, cfg.d_model)
        self.pos_encoding = PositionalEncodingLUT(cfg.d_model, max_len=seq_len + 2)

    def forward(self, view, command, args):
        """将 SVG 视角、命令和参数序列嵌入为 transformer 输入表示。

        Args:
            view: 视角张量，shape (S, N)
            command: 命令张量，shape (S, N)
            args: 参数张量，shape (S, N, svg_n_args)

        Returns:
            嵌入后的张量，shape (S, N, d_model)
        """
        assert command.shape == view.shape
        S, N = command.shape
        command_embedding = self.command_embed(command.long())
        args_embedding = self.args_mlp(self.args_embed((args + 1).long()).view(S, N, -1))
        if S == 100:
            src = torch.cat([command_embedding, args_embedding], dim=-1)
        if S > 100:
            view_embedding = self.view_embed(view.long())
            src = torch.cat([view_embedding, command_embedding, args_embedding], dim=-1)
        src = self.mlp(src)
        src = self.pos_encoding(src)
        return src


class SVGEncoder(nn.Module):
    """SVG Encoder：SVGEmbedding + TransformerEncoder + 均值池化 + Bottleneck。

    Args:
        cfg: 配置对象
    """
    def __init__(self, cfg):
        super().__init__()
        view_num = int(cfg.input_option[0])
        seq_len = view_num * cfg.svg_max_total_len
        self.embedding = SVGEmbedding(cfg, seq_len)
        encoder_layer = TransformerEncoderLayerImproved(cfg.d_model, cfg.n_heads, cfg.dim_feedforward, cfg.dropout)
        encoder_norm = LayerNorm(cfg.d_model)
        self.encoder = TransformerEncoder(encoder_layer, cfg.n_layers, encoder_norm)
        self.bottleneck = Bottleneck(cfg)

    def forward(self, view, command, args):
        """将 SVG 序列编码为潜向量 z。

        Args:
            view: 视角张量，shape (N, S)
            command: 命令张量，shape (N, S)
            args: 参数张量，shape (N, S, svg_n_args)

        Returns:
            潜向量 z，shape (1, N, d_model)
        """
        assert command.shape == view.shape
        view_, command_, args_ = view.permute(1, 0), command.permute(1, 0), args.permute(1, 0, 2)
        padding_mask, key_padding_mask = _get_padding_mask_svg(command_, seq_dim=0), _get_key_padding_mask_svg(command_, seq_dim=0)
        src = self.embedding(view_, command_, args_)
        memory = self.encoder(src, mask=None, src_key_padding_mask=key_padding_mask)
        z = (memory * padding_mask).sum(dim=0, keepdim=True) / padding_mask.sum(dim=0, keepdim=True)
        z = self.bottleneck(z)
        return z


class Bottleneck(nn.Module):
    """残差 GELU 瓶颈层（256 → 128 → 256），用于将 Encoder 输出映射到潜空间。

    Args:
        cfg: 配置对象，需包含 d_model
    """
    def __init__(self, cfg):
        super(Bottleneck, self).__init__()
        self.bottleneck = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, cfg.d_model)
        )

    def forward(self, z):
        """通过残差 GELU 瓶颈层映射潜向量。

        Args:
            z: 输入张量，shape (1, N, d_model)

        Returns:
            输出张量，shape (1, N, d_model)
        """
        return z + self.bottleneck(z)
