"""纯函数 compute_accuracy(gt_vec, out_vec)，处理命令/参数准确率计算"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
from cadlib.macro import CMD_ARGS_MASK, SOL_IDX, EOS_IDX, EXT_IDX, ARC_IDX

TOLERANCE = 3


def compute_accuracy(gt_vec, out_vec, tolerance=TOLERANCE):
    """Compute command accuracy and parameter accuracy.

    Args:
        gt_vec: (S, 17) ground truth CAD vector [cmd, args...]
        out_vec: (S, 17) predicted CAD vector [cmd, args...]
        tolerance: parameter tolerance (default 3)

    Returns:
        (cmd_acc, param_acc) as floats in [0, 1]
    """
    gt_vec = gt_vec.astype(np.int64)
    out_vec = out_vec.astype(np.int64)

    gt_cmd = gt_vec[:, 0]
    out_cmd = out_vec[:, 0]
    gt_param = gt_vec[:, 1:]
    out_param = out_vec[:, 1:]

    cmd_acc = np.mean((out_cmd == gt_cmd).astype(np.int64))

    param_acc_list = []
    for j in range(len(gt_cmd)):
        cmd = gt_cmd[j]
        if cmd in [SOL_IDX, EOS_IDX]:
            continue
        if out_cmd[j] != gt_cmd[j]:
            continue
        tole_acc = (np.abs(out_param[j] - gt_param[j]) < tolerance).astype(np.int64)
        if cmd == EXT_IDX:
            tole_acc[-2:] = (out_param[j] == gt_param[j]).astype(np.int64)[-2:]
        elif cmd == ARC_IDX:
            tole_acc[3] = (out_param[j] == gt_param[j]).astype(np.int64)[3]
        valid_param_acc = tole_acc[CMD_ARGS_MASK[cmd].astype(np.bool_)].tolist()
        param_acc_list.extend(valid_param_acc)

    param_acc = np.mean(param_acc_list) if param_acc_list else 0.0
    return float(cmd_acc), float(param_acc)
