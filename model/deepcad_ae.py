"""
DeepCAD AE 模型（独立实现，参考 DeepCAD/model/autoencoder.py）。
包含 CADTransformer 及其子模块：Encoder、Decoder、Bottleneck。
"""
import torch
import torch.nn as nn
from .layers.transformer import *
from .layers.improved_transformer import *
from .layers.positional_encoding import *


# ---- 辅助函数 ----

def _make_seq_first(*args):
    """将 batch 维度与序列维度交换，从 (N, S, ...) 变为 (S, N, ...)。

    Args:
        *args: 一个或多个张量，shape (N, S, ...)

    Returns:
        转换后的张量，shape (S, N, ...)。输入为 None 则返回 None。
    """
    if len(args) == 1:
        arg, = args
        return arg.permute(1, 0, *range(2, arg.dim())) if arg is not None else None
    return (*(arg.permute(1, 0, *range(2, arg.dim())) if arg is not None else None for arg in args),)


def _make_batch_first(*args):
    """将序列维度与 batch 维度交换，从 (S, N, ...) 变为 (N, S, ...)。

    Args:
        *args: 一个或多个张量，shape (S, N, ...)

    Returns:
        转换后的张量，shape (N, S, ...)。输入为 None 则返回 None。
    """
    if len(args) == 1:
        arg, = args
        return arg.permute(1, 0, *range(2, arg.dim())) if arg is not None else None
    return (*(arg.permute(1, 0, *range(2, arg.dim())) if arg is not None else None for arg in args),)


def _get_key_padding_mask(commands, seq_dim=0):
    """根据命令序列中的 EOS 标记生成 Transformer key_padding_mask。

    EOS 及其之后的所有位置为 True（需要被掩码），之前为 False。

    Args:
        commands: 命令序列张量，shape (S, N) 或 (N, S)
        seq_dim: 序列所在的维度，0 或 1

    Returns:
        布尔掩码张量，shape (N, S)，True 表示该位置需要掩码
    """
    with torch.no_grad():
        key_padding_mask = (commands == EOS_IDX).cumsum(dim=seq_dim) > 0
        if seq_dim == 0:
            return key_padding_mask.transpose(0, 1)
        return key_padding_mask


def _get_padding_mask(commands, seq_dim=0, extended=False):
    """生成用于加权平均的 padding 掩码（EOS 之前的有效位置为 1，之后为 0）。

    Args:
        commands: 命令序列张量，shape (S, N) 或 (N, S)
        seq_dim: 序列所在的维度
        extended: 是否将掩码扩展到包含最终的 EOS 位置

    Returns:
        float 掩码张量，有效位置为 1.0，padding 为 0.0
    """
    with torch.no_grad():
        padding_mask = (commands == EOS_IDX).cumsum(dim=seq_dim) == 0
        padding_mask = padding_mask.float()
        if extended:
            S = commands.size(seq_dim)
            torch.narrow(padding_mask, seq_dim, 3, S-3).add_(torch.narrow(padding_mask, seq_dim, 0, S-3)).clamp_(max=1)
        if seq_dim == 0:
            return padding_mask.unsqueeze(-1)
        return padding_mask


def _get_group_mask(commands, seq_dim=0):
    """根据 Ext 命令的累计次数生成组掩码，区分不同的 sketch-extrusion 对。

    Args:
        commands: 命令序列张量，shape (S, N) 或 (N, S)
        seq_dim: 序列所在的维度

    Returns:
        组 ID 张量，每个位置对应其所属的 sketch-extrusion 组编号
    """
    with torch.no_grad():
        group_mask = (commands == EXT_IDX).cumsum(dim=seq_dim)
        return group_mask


def _get_visibility_mask(commands, seq_dim=0):
    """判断序列是否为有效样本（包含至少一个非 EOS 的命令）。

    Args:
        commands: 命令序列张量
        seq_dim: 序列所在的维度

    Returns:
        布尔掩码，有效样本为 True，全为 EOS 的空样本为 False
    """
    S = commands.size(seq_dim)
    with torch.no_grad():
        visibility_mask = (commands == EOS_IDX).sum(dim=seq_dim) < S - 1
        if seq_dim == 0:
            return visibility_mask.unsqueeze(-1)
        return visibility_mask


# ---- 局部常量 ----
EOS_IDX = 3
SOL_IDX = 4
EXT_IDX = 5


# ---- 模型类 ----

class CADEmbedding(nn.Module):
    """CAD 序列的嵌入层：命令嵌入 + 参数嵌入 + 可选的分组嵌入 + 位置编码。

    Args:
        cfg: 配置对象，需包含 n_commands, d_model, args_dim, n_args, max_num_groups
        seq_len: 最大序列长度
        use_group: 是否使用分组嵌入
        group_len: 最大组数，None 则使用 cfg.max_num_groups
    """
    def __init__(self, cfg, seq_len, use_group=False, group_len=None):
        super().__init__()
        self.command_embed = nn.Embedding(cfg.n_commands, cfg.d_model)
        args_dim = cfg.args_dim + 1
        self.arg_embed = nn.Embedding(args_dim, 64, padding_idx=0)
        self.embed_fcn = nn.Linear(64 * cfg.n_args, cfg.d_model)
        self.use_group = use_group
        if use_group:
            if group_len is None:
                group_len = cfg.max_num_groups
            self.group_embed = nn.Embedding(group_len + 2, cfg.d_model)
        self.pos_encoding = PositionalEncodingLUT(cfg.d_model, max_len=seq_len+2)

    def forward(self, commands, args, groups=None):
        """将 CAD 命令和参数序列嵌入为 transformer 输入表示。

        Args:
            commands: 命令张量，shape (S, N)，每元素为命令 ID
            args: 参数张量，shape (S, N, n_args)，每元素为参数值（量化后）
            groups: 组 ID 张量，shape (S, N)，use_group=True 时使用

        Returns:
            嵌入后的张量，shape (S, N, d_model)
        """
        S, N = commands.shape
        src = self.command_embed(commands.long()) + \
              self.embed_fcn(self.arg_embed((args + 1).long()).view(S, N, -1))
        if self.use_group:
            src = src + self.group_embed(groups.long())
        src = self.pos_encoding(src)
        return src


class ConstEmbedding(nn.Module):
    """常数嵌入层：生成全零序列并加上可学习的位置编码，用于从潜向量解码。

    Args:
        cfg: 配置对象，需包含 d_model
        seq_len: 目标序列长度
    """
    def __init__(self, cfg, seq_len):
        super().__init__()
        self.d_model = cfg.d_model
        self.seq_len = seq_len
        self.PE = PositionalEncodingLUT(cfg.d_model, max_len=seq_len)

    def forward(self, z):
        """从潜向量生成初始的零序列并加上位置编码。

        Args:
            z: 潜向量，shape (1, N, dim_z)

        Returns:
            位置编码后的零序列，shape (seq_len, N, d_model)
        """
        N = z.size(1)
        src = self.PE(z.new_zeros(self.seq_len, N, self.d_model))
        return src


class Encoder(nn.Module):
    """DeepCAD Encoder：CADEmbedding + Transformer Encoder + 均值池化。

    Args:
        cfg: 配置对象
    """
    def __init__(self, cfg):
        super().__init__()
        seq_len = cfg.max_total_len
        self.use_group = cfg.use_group_emb
        self.embedding = CADEmbedding(cfg, seq_len, use_group=self.use_group)
        encoder_layer = TransformerEncoderLayerImproved(cfg.d_model, cfg.n_heads, cfg.dim_feedforward, cfg.dropout)
        encoder_norm = LayerNorm(cfg.d_model)
        self.encoder = TransformerEncoder(encoder_layer, cfg.n_layers, encoder_norm)

    def forward(self, commands, args):
        """将 CAD 命令序列编码为潜向量 z。

        Args:
            commands: 命令张量，shape (S, N)
            args: 参数张量，shape (S, N, n_args)

        Returns:
            潜向量 z，shape (1, N, d_model)，通过对有效位置加权平均得到
        """
        padding_mask, key_padding_mask = _get_padding_mask(commands, seq_dim=0), _get_key_padding_mask(commands, seq_dim=0)
        group_mask = _get_group_mask(commands, seq_dim=0) if self.use_group else None
        src = self.embedding(commands, args, group_mask)
        memory = self.encoder(src, mask=None, src_key_padding_mask=key_padding_mask)
        z = (memory * padding_mask).sum(dim=0, keepdim=True) / padding_mask.sum(dim=0, keepdim=True)
        return z


class FCN(nn.Module):
    """全连接层：将 Transformer 输出映射为命令 logits 和参数 logits。

    Args:
        d_model: 输入特征维度
        n_commands: 命令类别数
        n_args: 参数个数
        args_dim: 每个参数的类别数，默认 256
    """
    def __init__(self, d_model, n_commands, n_args, args_dim=256):
        super().__init__()
        self.n_args = n_args
        self.args_dim = args_dim
        self.command_fcn = nn.Linear(d_model, n_commands)
        self.args_fcn = nn.Linear(d_model, n_args * args_dim)

    def forward(self, out):
        """将 Transformer 输出预测为命令和参数的 logits。

        Args:
            out: Transformer 输出，shape (S, N, d_model)

        Returns:
            tuple: (command_logits, args_logits)
                - command_logits: shape (S, N, n_commands)
                - args_logits: shape (S, N, n_args, args_dim)
        """
        S, N, _ = out.shape
        command_logits = self.command_fcn(out)
        args_logits = self.args_fcn(out)
        args_logits = args_logits.reshape(S, N, self.n_args, self.args_dim)
        return command_logits, args_logits


class Decoder(nn.Module):
    """DeepCAD Decoder：ConstEmbedding + 全局注入 Transformer Decoder + FCN。

    Args:
        cfg: 配置对象
    """
    def __init__(self, cfg):
        super(Decoder, self).__init__()
        self.embedding = ConstEmbedding(cfg, cfg.max_total_len)
        decoder_layer = TransformerDecoderLayerGlobalImproved(cfg.d_model, cfg.dim_z, cfg.n_heads, cfg.dim_feedforward, cfg.dropout)
        decoder_norm = LayerNorm(cfg.d_model)
        self.decoder = TransformerDecoder(decoder_layer, cfg.n_layers_decode, decoder_norm)
        args_dim = cfg.args_dim + 1
        self.fcn = FCN(cfg.d_model, cfg.n_commands, cfg.n_args, args_dim)

    def forward(self, z):
        """从潜向量 z 解码为 CAD 序列的 logits。

        Args:
            z: 潜向量，shape (1, N, dim_z)

        Returns:
            tuple: (command_logits, args_logits)
                - command_logits: shape (S, N, n_commands)
                - args_logits: shape (S, N, n_args, args_dim)
        """
        src = self.embedding(z)
        out = self.decoder(src, z, tgt_mask=None, tgt_key_padding_mask=None)
        command_logits, args_logits = self.fcn(out)
        out_logits = (command_logits, args_logits)
        return out_logits


class Bottleneck(nn.Module):
    """DeepCAD 的瓶颈层：Linear + Tanh，将 Encoder 输出映射到潜空间并约束在 [-1, 1]。

    Args:
        cfg: 配置对象，需包含 d_model 和 dim_z
    """
    def __init__(self, cfg):
        super(Bottleneck, self).__init__()
        self.bottleneck = nn.Sequential(nn.Linear(cfg.d_model, cfg.dim_z),
                                        nn.Tanh())

    def forward(self, z):
        """将 Encoder 输出通过瓶颈层映射到潜空间。

        Args:
            z: Encoder 输出，shape (1, N, d_model)

        Returns:
            潜向量，shape (1, N, dim_z)，每个元素在 [-1, 1] 范围内
        """
        return self.bottleneck(z)


class CADTransformer(nn.Module):
    """DeepCAD 的完整 AE 模型：Encoder + Bottleneck + Decoder。

    Args:
        cfg: 配置对象
    """
    def __init__(self, cfg):
        super(CADTransformer, self).__init__()
        self.args_dim = cfg.args_dim + 1
        self.encoder = Encoder(cfg)
        self.bottleneck = Bottleneck(cfg)
        self.decoder = Decoder(cfg)

    def forward(self, commands_enc, args_enc, z=None, return_tgt=True, encode_mode=False):
        """执行完整的编解码或仅编码。

        Args:
            commands_enc: 输入命令，shape (N, S)
            args_enc: 输入参数，shape (N, S, n_args)
            z: 外部提供的潜向量，None 则从输入编码
            return_tgt: 是否在结果中返回原始输入（用于计算损失）
            encode_mode: True 则仅编码并返回潜向量 z

        Returns:
            - encode_mode=True 时：潜向量 z，shape (N, dim_z)
            - encode_mode=False 时：dict 包含 command_logits, args_logits, tgt_commands, tgt_args
        """
        commands_enc_, args_enc_ = _make_seq_first(commands_enc, args_enc)
        if z is None:
            z = self.encoder(commands_enc_, args_enc_)
            z = self.bottleneck(z)
        else:
            z = _make_seq_first(z)
        if encode_mode:
            return _make_batch_first(z)
        out_logits = self.decoder(z)
        out_logits = _make_batch_first(*out_logits)
        res = {
            "command_logits": out_logits[0],
            "args_logits": out_logits[1]
        }
        if return_tgt:
            res["tgt_commands"] = commands_enc
            res["tgt_args"] = args_enc
        return res
