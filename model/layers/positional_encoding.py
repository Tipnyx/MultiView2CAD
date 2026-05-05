import math
import torch
import torch.nn as nn


class PositionalEncodingSinCos(nn.Module):
    """使用正弦/余弦函数生成位置编码，并加到输入序列上。

    Args:
        d_model: 模型特征维度
        dropout: Dropout 概率
        max_len: 支持的最大序列长度
    """
    def __init__(self, d_model, dropout=0.1, max_len=250):
        super(PositionalEncodingSinCos, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """将固定的正弦/余弦位置编码加到输入序列上。

        Args:
            x: 输入张量，shape (S, N, d_model)，S 为序列长度，N 为 batch 大小

        Returns:
            加入位置编码后的张量，shape (S, N, d_model)
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class PositionalEncodingLUT(nn.Module):
    """使用可学习的 Embedding 查表方式生成位置编码，并加到输入序列上。

    Args:
        d_model: 模型特征维度
        dropout: Dropout 概率
        max_len: 支持的最大序列长度
    """
    def __init__(self, d_model, dropout=0.1, max_len=250):
        super(PositionalEncodingLUT, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len, dtype=torch.long).unsqueeze(1)
        self.register_buffer('position', position)

        self.pos_embed = nn.Embedding(max_len, d_model)

        self._init_embeddings()

    def _init_embeddings(self):
        """用 Kaiming 正态初始化位置 Embedding 权重。"""
        nn.init.kaiming_normal_(self.pos_embed.weight, mode="fan_in")

    def forward(self, x):
        """查表获取位置编码并加到输入序列上。

        Args:
            x: 输入张量，shape (S, N, d_model)，S 为序列长度，N 为 batch 大小

        Returns:
            加入可学习位置编码后的张量，shape (S, N, d_model)
        """
        pos = self.position[:x.size(0)]
        x = x + self.pos_embed(pos)
        return self.dropout(x)
