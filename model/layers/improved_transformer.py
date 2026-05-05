import torch
import copy

from torch.nn import functional as F
from torch.nn.modules.module import Module
from torch.nn.modules.container import ModuleList
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.normalization import LayerNorm

from .attention import MultiheadAttention
from .transformer import _get_activation_fn


class TransformerEncoderLayerImproved(Module):
    """改进版 Transformer Encoder 层，使用 Pre-LN 结构，支持额外全局特征注入。

    与标准 Encoder 层的区别：LayerNorm 在子层之前（Pre-LN），训练更稳定。

    Args:
        d_model: 输入特征维度
        nhead: 注意力头数
        dim_feedforward: 前馈网络隐藏层维度，默认 2048
        dropout: Dropout 概率，默认 0.1
        activation: 激活函数，"relu" 或 "gelu"，默认 "relu"
        d_global2: 额外全局特征的维度，None 则不注入
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", d_global2=None):
        super(TransformerEncoderLayerImproved, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)

        if d_global2 is not None:
            self.linear_global2 = Linear(d_global2, d_model)

        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout1 = Dropout(dropout)
        self.dropout2_2 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerEncoderLayerImproved, self).__setstate__(state)

    def forward(self, src, memory2=None, src_mask=None, src_key_padding_mask=None):
        """执行改进版 Encoder 层的 Pre-LN 前向传播。

        Args:
            src: 输入序列，shape (S, N, d_model)
            memory2: 可选的额外全局特征，shape (1, N, d_model)
            src_mask: 自注意力掩码，可选
            src_key_padding_mask: key 的 padding 掩码，shape (N, S)，可选

        Returns:
            编码后的序列，shape (S, N, d_model)
        """
        src1 = self.norm1(src)
        src2 = self.self_attn(src1, src1, src1, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)

        if memory2 is not None:
            src2_2 = self.linear_global2(memory2)
            src = src + self.dropout2_2(src2_2)

        src1 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src1))))
        src = src + self.dropout2(src2)
        return src


class TransformerDecoderLayerImproved(Module):
    """改进版 Transformer Decoder 层，使用 Pre-LN 结构。

    自注意力 + 交叉注意力 + 前馈网络，均带残差连接和 Pre-LayerNorm。

    Args:
        d_model: 输入特征维度
        nhead: 注意力头数
        dim_feedforward: 前馈网络隐藏层维度，默认 2048
        dropout: Dropout 概率，默认 0.1
        activation: 激活函数，"relu" 或 "gelu"，默认 "relu"
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerDecoderLayerImproved, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerDecoderLayerImproved, self).__setstate__(state)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """执行改进版 Decoder 层的 Pre-LN 前向传播。

        Args:
            tgt: 目标序列，shape (T, N, d_model)
            memory: Encoder 输出，shape (S, N, d_model)
            tgt_mask: 目标序列自注意力掩码，可选
            memory_mask: 交叉注意力掩码，可选
            tgt_key_padding_mask: 目标序列 padding 掩码，可选
            memory_key_padding_mask: memory padding 掩码，可选

        Returns:
            解码后的序列，shape (T, N, d_model)
        """
        tgt1 = self.norm1(tgt)
        tgt2 = self.self_attn(tgt1, tgt1, tgt1, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)

        tgt1 = self.norm2(tgt)
        tgt2 = self.multihead_attn(tgt1, memory, memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)

        tgt1 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt1))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt


class TransformerDecoderLayerGlobalImproved(Module):
    """全局条件注入的改进版 Decoder 层，通过全局向量（如潜变量 z）直接注入信息。

    与标准 Decoder 的区别：用可学习的线性变换将全局向量注入，替代交叉注意力。
    无需 key_padding 和 memory_mask，简化了从潜变量解码的过程。

    Args:
        d_model: 输入特征维度
        d_global: 全局特征（潜变量 z）的维度
        nhead: 注意力头数
        dim_feedforward: 前馈网络隐藏层维度，默认 2048
        dropout: Dropout 概率，默认 0.1
        activation: 激活函数，"relu" 或 "gelu"，默认 "relu"
        d_global2: 第二个全局特征的维度，None 则只有一个全局向量
    """
    def __init__(self, d_model, d_global, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", d_global2=None):
        super(TransformerDecoderLayerGlobalImproved, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)

        self.linear_global = Linear(d_global, d_model)

        if d_global2 is not None:
            self.linear_global2 = Linear(d_global2, d_model)

        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout2_2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerDecoderLayerGlobalImproved, self).__setstate__(state)

    def forward(self, tgt, memory, memory2=None, tgt_mask=None, tgt_key_padding_mask=None, *args, **kwargs):
        """执行全局注入式 Decoder 层的前向传播。

        Args:
            tgt: 目标序列，shape (T, N, d_model)
            memory: 全局特征（潜变量 z），shape (1, N, d_global)，通过线性层注入
            memory2: 可选的第二个全局特征，shape (1, N, d_global2)
            tgt_mask: 目标序列自注意力掩码，可选
            tgt_key_padding_mask: 目标序列 padding 掩码，可选

        Returns:
            解码后的序列，shape (T, N, d_model)
        """
        tgt1 = self.norm1(tgt)
        tgt2 = self.self_attn(tgt1, tgt1, tgt1, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)

        tgt2 = self.linear_global(memory)
        tgt = tgt + self.dropout2(tgt2)

        if memory2 is not None:
            tgt2_2 = self.linear_global2(memory2)
            tgt = tgt + self.dropout2_2(tgt2_2)

        tgt1 = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt1))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt
