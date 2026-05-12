"""
Contrastive learning trainer.
Only trains the SVG encoder; DeepCAD encoder/decoder are frozen.
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from abc import abstractmethod
import numpy as np

from model.contrastive_model import ContrastiveModel, ContrastiveLoss


# ---- base classes (copied from trainer/base.py) ----

class TrainClock:
    """训练时钟，跟踪 epoch、minibatch 和全局 step 计数。"""
    def __init__(self):
        self.epoch = 1
        self.minibatch = 0
        self.step = 0

    def tick(self):
        """每个 minibatch 结束时调用，递增 minibatch 和 step。"""
        self.minibatch += 1
        self.step += 1

    def tock(self):
        """每个 epoch 结束时调用，递增 epoch 并重置 minibatch。"""
        self.epoch += 1
        self.minibatch = 0

    def make_checkpoint(self):
        """生成时钟状态的字典，用于保存检查点。

        Returns:
            dict，包含 epoch, minibatch, step
        """
        return {'epoch': self.epoch, 'minibatch': self.minibatch, 'step': self.step}

    def restore_checkpoint(self, clock_dict):
        """从检查点字典恢复时钟状态。

        Args:
            clock_dict: 包含 epoch, minibatch, step 的字典
        """
        self.epoch = clock_dict['epoch']
        self.minibatch = clock_dict['minibatch']
        self.step = clock_dict['step']


class SchedulerWrapper:
    """封装 GradualWarmupScheduler 模式的学习率调度器。

    预热阶段线性增加学习率，之后余弦衰减到 min_lr_ratio * base_lr。

    Args:
        optimizer: PyTorch 优化器
        multiplier: 预热阶段学习率缩放乘数
        warmup_step: 预热步数
        total_steps: 总训练步数
        min_lr_ratio: 最低学习率占 base_lr 的比例（默认 0.01 = 1%）
    """
    def __init__(self, optimizer, multiplier, warmup_step, total_steps, min_lr_ratio=0.01):
        self.optimizer = optimizer
        self.multiplier = multiplier
        self.warmup_step = warmup_step
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.last_epoch = 0
        self._base_lr = optimizer.param_groups[0]['lr']

    def step(self):
        """执行一步学习率更新：预热阶段线性插值，之后余弦衰减到底线。"""
        self.last_epoch += 1
        if self.last_epoch <= self.warmup_step:
            progress = self.last_epoch / self.warmup_step
            lr = self._base_lr * (self.multiplier * progress + (1 - progress))
        else:
            progress = (self.last_epoch - self.warmup_step) / max(1, self.total_steps - self.warmup_step)
            lr = self._base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + np.cos(np.pi * min(progress, 1.0))))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def state_dict(self):
        return {'last_epoch': self.last_epoch}

    def load_state_dict(self, sd):
        self.last_epoch = sd['last_epoch']


# ---- main trainer ----

class TrainerContrastive:
    """对比学习训练器，管理模型构建、权重加载、训练/验证循环。

    Args:
        cfg: 配置对象，包含所有训练超参数和路径
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.log_dir = cfg.log_dir
        self.model_dir = cfg.model_dir
        self.clock = TrainClock()
        self.batch_size = cfg.batch_size

        self.build_net(cfg)
        self.set_loss_function()
        self.set_optimizer(cfg)

        self.train_tb = SummaryWriter(os.path.join(self.log_dir, 'train.events'))
        self.val_tb = SummaryWriter(os.path.join(self.log_dir, 'val.events'))

    def build_net(self, cfg):
        """构建对比学习模型并移至 GPU。

        Args:
            cfg: 配置对象，需包含 cfg_deepcad 和 cfg_svg
        """
        self.net = ContrastiveModel(cfg.cfg_deepcad, cfg.cfg_svg).cuda()

    def load_deepcad_weights(self, ckpt_path):
        """加载 DeepCAD 预训练权重到 cad_encoder，提取 decoder 并冻结 CAD 部分。

        Args:
            ckpt_path: DeepCAD 检查点文件路径
        """
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        state_dict = checkpoint['model_state_dict']

        # Remap keys: encoder.*, bottleneck.*, decoder.*
        cad_state = {}
        for k, v in state_dict.items():
            # Map top-level keys to cad_encoder.* prefix
            cad_state[k] = v

        # Load into cad_encoder (which is a full CADTransformer)
        self.net.cad_encoder.load_state_dict(cad_state, strict=True)
        print("DeepCAD weights loaded successfully.")

        # Extract decoder and set it for inference
        self.net.set_decoder(self.net.cad_encoder.decoder)
        self.net.freeze_cad_encoder()

    def set_loss_function(self):
        """初始化对比损失函数（ContrastiveLoss）并移至 GPU。"""
        self.loss_func = ContrastiveLoss(temperature=getattr(self.cfg, 'temperature', 0.07)).cuda()

    def set_optimizer(self, cfg):
        """设置优化器（仅优化 SVG Encoder 参数）、AMP 和调度器。

        Args:
            cfg: 配置对象，需包含 lr, warmup_step, total_steps
        """
        self.optimizer = optim.Adam(self.net.svg_encoder.parameters(), cfg.lr)
        self.scaler = torch.cuda.amp.GradScaler()
        self.scheduler = SchedulerWrapper(
            self.optimizer, 1.0,
            getattr(cfg, 'warmup_step', 2000),
            cfg.total_steps,
            getattr(cfg, 'min_lr_ratio', 0.01),
        )

    def save_ckpt(self, name=None):
        """保存检查点，包含时钟、SVG Encoder 权重、优化器和调度器状态。

        Args:
            name: 检查点名称，None 则使用 f"ckpt_epoch{epoch}.pth"
        """
        if name is None:
            save_path = os.path.join(self.model_dir, f"ckpt_epoch{self.clock.epoch}.pth")
            print(f"Saving checkpoint epoch {self.clock.epoch}...")
        else:
            save_path = os.path.join(self.model_dir, f"{name}.pth")

        torch.save({
            'clock': self.clock.make_checkpoint(),
            'svg_encoder_state_dict': self.net.svg_encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }, save_path)
        print(f"Checkpoint saved to {save_path}")

    def load_ckpt(self, name=None):
        """加载检查点，恢复时钟、SVG Encoder 权重、优化器和调度器状态。

        Args:
            name: 检查点名称，'latest'、epoch 编号或自定义名称
        """
        if name == 'latest':
            load_path = os.path.join(self.model_dir, f"{name}.pth")
        elif os.path.exists(os.path.join(self.model_dir, f"{name}.pth")):
            load_path = os.path.join(self.model_dir, f"{name}.pth")
        else:
            load_path = os.path.join(self.model_dir, f"ckpt_epoch{name}.pth")
        if not os.path.exists(load_path):
            raise ValueError(f"Checkpoint {load_path} not exists.")

        checkpoint = torch.load(load_path)
        print(f"Loading checkpoint from {load_path} ...")
        self.net.svg_encoder.load_state_dict(checkpoint['svg_encoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.clock.restore_checkpoint(checkpoint['clock'])

    def update_network(self, loss_dict):
        """执行反向传播和参数更新，支持梯度裁剪和 AMP。

        Args:
            loss_dict: 包含 "loss_contrastive" 的字典
        """
        loss = loss_dict["loss_contrastive"]
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        if self.cfg.grad_clip is not None:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.net.svg_encoder.parameters(), self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()

    def update_learning_rate(self):
        """更新学习率并记录到 TensorBoard。"""
        self.train_tb.add_scalar('learning_rate', self.optimizer.param_groups[-1]['lr'], self.clock.epoch)
        self.scheduler.step()

    def record_losses(self, loss_dict, prefix='train'):
        """将损失值记录到 TensorBoard。

        Args:
            loss_dict: 损失指标字典
            prefix: 前缀（'train' 或 'val'）
        """
        tb = self.train_tb if prefix == 'train' else self.val_tb
        for k, v in loss_dict.items():
            tb.add_scalar(f"{prefix}/{k}", v.item() if torch.is_tensor(v) else v, self.clock.step)

    def train_func(self, data):
        """执行一个训练步骤（前向传播 + 反向传播），使用 AMP 混合精度节省显存。

        Args:
            data: 一个 batch 的数据字典，需包含 svg_view, svg_command, svg_args, z_cad

        Returns:
            tuple: (z_svg, loss_dict)
        """
        self.net.train()
        svg_view = data['svg_view'].cuda()
        svg_command = data['svg_command'].cuda()
        svg_args = data['svg_args'].cuda()
        z_cad = data['z_cad'].cuda()  # 预提取的潜向量，无需重编码

        with torch.cuda.amp.autocast():
            z_svg = self.net.forward_svg(svg_view, svg_command, svg_args)
            loss_infonce, loss_dict = self.loss_func(z_svg, z_cad)
            loss_mse = nn.functional.mse_loss(z_svg.squeeze(0), z_cad)
            lambda_mse = getattr(self.cfg, 'lambda_mse', 0.1)
            loss_total = loss_infonce + lambda_mse * loss_mse

        loss_dict['loss_infonce'] = loss_infonce.detach()
        loss_dict['loss_mse'] = loss_mse.detach()
        loss_dict['loss_contrastive'] = loss_total.detach()
        self.update_network({"loss_contrastive": loss_total})
        if self.clock.step % 10 == 0:
            self.record_losses(loss_dict, 'train')

        return z_svg, loss_dict

    def val_func(self, data):
        """执行一个验证步骤（仅前向传播，不更新参数）。

        Args:
            data: 一个 batch 的数据字典，需包含 svg_view, svg_command, svg_args, z_cad

        Returns:
            tuple: (z_svg, loss_dict)
        """
        self.net.eval()
        with torch.no_grad():
            svg_view = data['svg_view'].cuda()
            svg_command = data['svg_command'].cuda()
            svg_args = data['svg_args'].cuda()
            z_cad = data['z_cad'].cuda()  # 预提取的潜向量

            z_svg = self.net.forward_svg(svg_view, svg_command, svg_args)
            loss_infonce, loss_dict = self.loss_func(z_svg, z_cad)
            loss_mse = nn.functional.mse_loss(z_svg.squeeze(0), z_cad)
            lambda_mse = getattr(self.cfg, 'lambda_mse', 0.1)
            loss_total = loss_infonce + lambda_mse * loss_mse

        loss_dict['loss_infonce'] = loss_infonce
        loss_dict['loss_mse'] = loss_mse
        loss_dict['loss_contrastive'] = loss_total
        self.record_losses(loss_dict, 'val')
        return z_svg, loss_dict
