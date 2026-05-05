import torch


def to_negative_mask(mask):
    """将布尔掩码转换为 Transformer 可用的加法掩码（0 保留，1 位置填 -inf）。

    Args:
        mask: 布尔张量，True/1 表示需要掩码的位置

    Returns:
        掩码张量，保留位置为 0.0，掩码位置为 -inf。输入为 None 时返回 None。
    """
    if mask is None:
        return

    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask


def generate_square_subsequent_mask(sz):
    """生成上三角自回归掩码，使序列中每个位置只能看到自身及之前的位置。

    Args:
        sz: 序列长度

    Returns:
        上三角掩码张量，shape (sz, sz)，上三角为 -inf，下三角为 0.0
    """
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask


def generate_adj_subsequent_mask(sz):
    """生成带对角线及前两条次对角线可见的自回归掩码（允许看到当前及前三个位置）。

    Args:
        sz: 序列长度

    Returns:
        邻接自回归掩码张量，转为 -inf/0.0 格式
    """
    mask = torch.diag(torch.ones(sz), diagonal=0) + torch.diag(torch.ones(sz-1), diagonal=-1)

    if sz >= 2:
        mask = mask + torch.diag(torch.ones(sz-2), diagonal=-2)

    return to_negative_mask(mask)


def generate_adj_mask(sz):
    """生成双向局部邻接掩码，允许每个位置看到前后各两个位置。

    Args:
        sz: 序列长度

    Returns:
        邻接掩码张量，转为 -inf/0.0 格式
    """
    mask = torch.diag(torch.ones(sz), diagonal=0) +\
           torch.diag(torch.ones(sz - 1), diagonal=+1) +\
           torch.diag(torch.ones(sz - 1), diagonal=-1)

    if sz >= 2:
        mask = mask + torch.diag(torch.ones(sz - 2), diagonal=-2) +\
               torch.diag(torch.ones(sz - 2), diagonal=+2)

    return to_negative_mask(mask)
