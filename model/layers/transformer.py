import torch
import copy

from torch.nn import functional as F
from torch.nn.modules.module import Module
from torch.nn.modules.container import ModuleList
from torch.nn.init import xavier_uniform_
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.normalization import LayerNorm

from .attention import MultiheadAttention


class Transformer(Module):
    """完整的 Transformer 模型，包含 Encoder 和 Decoder 堆栈。

    Args:
        d_model: 输入/输出特征维度，默认 512
        nhead: 多头注意力头数，默认 8
        num_encoder_layers: Encoder 层数，默认 6
        num_decoder_layers: Decoder 层数，默认 6
        dim_feedforward: 前馈网络隐藏层维度，默认 2048
        dropout: Dropout 概率，默认 0.1
        activation: 激活函数，"relu" 或 "gelu"，默认 "relu"
        custom_encoder: 自定义 Encoder，None 则使用默认
        custom_decoder: 自定义 Decoder，None 则使用默认
    """
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", custom_encoder=None, custom_decoder=None):
        super(Transformer, self).__init__()

        if custom_encoder is not None:
            self.encoder = custom_encoder
        else:
            encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation)
            encoder_norm = LayerNorm(d_model)
            self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        if custom_decoder is not None:
            self.decoder = custom_decoder
        else:
            decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation)
            decoder_norm = LayerNorm(d_model)
            self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def forward(self, src, tgt, src_mask=None, tgt_mask=None,
                memory_mask=None, src_key_padding_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """对源序列和目标序列执行完整的 Transformer 编解码。

        Args:
            src: 源序列，shape (S, N, E)，S 为源序列长度
            tgt: 目标序列，shape (T, N, E)，T 为目标序列长度
            src_mask: 源序列的加法掩码，shape (S, S)，可选
            tgt_mask: 目标序列的加法掩码，shape (T, T)，可选
            memory_mask: Encoder 输出的加法掩码，shape (T, S)，可选
            src_key_padding_mask: 源序列的 padding 掩码，shape (N, S)，可选
            tgt_key_padding_mask: 目标序列的 padding 掩码，shape (N, T)，可选
            memory_key_padding_mask: memory 的 padding 掩码，shape (N, S)，可选

        Returns:
            Decoder 输出张量，shape (T, N, E)
        """
        if src.size(1) != tgt.size(1):
            raise RuntimeError("the batch number of src and tgt must be equal")

        if src.size(2) != self.d_model or tgt.size(2) != self.d_model:
            raise RuntimeError("the feature number of src and tgt must be equal to d_model")

        memory = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        output = self.decoder(tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=memory_key_padding_mask)
        return output

    def generate_square_subsequent_mask(self, sz):
        """生成上三角自回归掩码，用于 Decoder 的自注意力。

        Args:
            sz: 序列长度

        Returns:
            掩码张量，shape (sz, sz)，上三角为 -inf，下三角为 0.0
        """
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def _reset_parameters(self):
        """用 Xavier 均匀初始化所有二维以上参数的权重。"""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)


class TransformerEncoder(Module):
    """Transformer Encoder 堆栈，由 N 个相同的 Encoder 层组成。

    Args:
        encoder_layer: Encoder 层实例
        num_layers: 堆叠的层数
        norm: 最终的 LayerNorm，可选
    """
    __constants__ = ['norm']

    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, memory2=None, mask=None, src_key_padding_mask=None):
        """将输入依次通过所有 Encoder 层。

        Args:
            src: 输入序列，shape (S, N, d_model)
            memory2: 可选的额外全局特征注入，shape (1, N, d_model)
            mask: 自注意力的加法掩码，可选
            src_key_padding_mask: key 的 padding 掩码，shape (N, S)，可选

        Returns:
            编码后的序列，shape (S, N, d_model)
        """
        output = src

        for mod in self.layers:
            output = mod(output, memory2=memory2, src_mask=mask, src_key_padding_mask=src_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerDecoder(Module):
    """Transformer Decoder 堆栈，由 N 个相同的 Decoder 层组成。

    Args:
        decoder_layer: Decoder 层实例
        num_layers: 堆叠的层数
        norm: 最终的 LayerNorm，可选
    """
    __constants__ = ['norm']

    def __init__(self, decoder_layer, num_layers, norm=None):
        super(TransformerDecoder, self).__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, tgt, memory, memory2=None, tgt_mask=None,
                memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        """将目标序列和 Encoder 输出依次通过所有 Decoder 层。

        Args:
            tgt: 目标序列，shape (T, N, d_model)
            memory: Encoder 输出，shape (S, N, d_model)
            memory2: 可选的额外全局特征，shape (1, N, d_model)
            tgt_mask: 目标序列的自注意力掩码，可选
            memory_mask: 交叉注意力的掩码，可选
            tgt_key_padding_mask: 目标序列的 padding 掩码，可选
            memory_key_padding_mask: memory 的 padding 掩码，可选

        Returns:
            解码后的序列，shape (T, N, d_model)
        """
        output = tgt

        for mod in self.layers:
            output = mod(output, memory, memory2=memory2, tgt_mask=tgt_mask,
                         memory_mask=memory_mask,
                         tgt_key_padding_mask=tgt_key_padding_mask,
                         memory_key_padding_mask=memory_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerEncoderLayer(Module):
    """标准 Transformer Encoder 层：自注意力 + 前馈网络，均带残差连接和 LayerNorm。

    Args:
        d_model: 输入特征维度
        nhead: 注意力头数
        dim_feedforward: 前馈网络隐藏层维度，默认 2048
        dropout: Dropout 概率，默认 0.1
        activation: 激活函数，"relu" 或 "gelu"，默认 "relu"
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerEncoderLayer, self).__setstate__(state)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        """执行单层 Encoder 的前向传播：自注意力 + 前馈网络。

        Args:
            src: 输入序列，shape (S, N, d_model)
            src_mask: 自注意力掩码，可选
            src_key_padding_mask: key 的 padding 掩码，shape (N, S)，可选

        Returns:
            编码后的序列，shape (S, N, d_model)
        """
        src2 = self.self_attn(src, src, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class TransformerDecoderLayer(Module):
    """标准 Transformer Decoder 层：自注意力 + 交叉注意力 + 前馈网络。

    Args:
        d_model: 输入特征维度
        nhead: 注意力头数
        dim_feedforward: 前馈网络隐藏层维度，默认 2048
        dropout: Dropout 概率，默认 0.1
        activation: 激活函数，"relu" 或 "gelu"，默认 "relu"
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerDecoderLayer, self).__init__()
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
        super(TransformerDecoderLayer, self).__setstate__(state)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """执行单层 Decoder 的前向传播：自注意力 + 交叉注意力 + 前馈网络。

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
        tgt2 = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(tgt, memory, memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


def _get_clones(module, N):
    """深拷贝模块 N 次，返回 ModuleList。

    Args:
        module: 待拷贝的 PyTorch 模块
        N: 拷贝份数

    Returns:
        包含 N 个相同模块深拷贝的 ModuleList
    """
    return ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """根据字符串返回对应的激活函数。

    Args:
        activation: "relu" 或 "gelu"

    Returns:
        torch 激活函数对象
    """
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError("activation should be relu/gelu, not {}".format(activation))
