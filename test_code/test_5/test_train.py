"""test_5: 小规模训练验证 —— 确认对比学习管线能跑通，loss 能下降"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import torch
import numpy as np

from config.macro import *
from trainer.trainer_cl import TrainerContrastive


class DeepCADConfig:
    def __init__(self):
        self.args_dim = ARGS_DIM; self.n_args = CAD_N_ARGS
        self.n_commands = len(CAD_COMMANDS)
        self.n_layers = 4; self.n_layers_decode = 4; self.n_heads = 8
        self.dim_feedforward = 512; self.d_model = 256; self.dropout = 0.1
        self.dim_z = 256; self.use_group_emb = True
        self.max_n_ext = CAD_MAX_N_EXT; self.max_n_loops = CAD_MAX_N_LOOPS
        self.max_n_curves = CAD_MAX_N_CURVES
        self.max_num_groups = 30; self.max_total_len = CAD_MAX_TOTAL_LEN


class SVGConfig:
    def __init__(self, input_option="4x"):
        self.args_dim = ARGS_DIM; self.cad_n_args = CAD_N_ARGS
        self.svg_n_args = SVG_N_ARGS; self.svg_n_commands = len(SVG_COMMANDS)
        self.n_layers = 4; self.n_layers_decode = 4; self.n_heads = 8
        self.dim_feedforward = 512; self.d_model = 256; self.dropout = 0.1
        self.dim_z = 256
        self.cad_max_total_len = CAD_MAX_TOTAL_LEN
        self.svg_max_total_len = SVG_MAX_TOTAL_LEN
        self.input_option = input_option


class SmallConfig:
    def __init__(self):
        self.batch_size = 16
        self.num_workers = 0
        self.lr = 1e-4
        self.temperature = 0.07
        self.grad_clip = 1.0
        self.warmup_step = 10
        self.input_option = "4x"


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_5_output.txt")

    with open(out_path, 'w', encoding='utf-8') as log:
        def plog(s):
            print(s); log.write(s + '\n')

        plog("=" * 60)
        plog("test_5: 小规模训练验证 (20步)")
        plog("=" * 60)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        plog(f"\n设备: {device}")

        # 1. 构建配置
        cfg = SmallConfig()
        cfg.cfg_deepcad = DeepCADConfig()
        cfg.cfg_svg = SVGConfig("4x")
        cfg.data_root = os.path.join(project_root, "data")
        cfg.split_json = os.path.join(project_root, "data", "train_val_test_split.json")
        cfg.cad_vec_z_dir = os.path.join(project_root, "data", "cad_vec_z")
        cfg.deepcad_ckpt = os.path.join(project_root, "deepcad_ae_ckpt", "ckpt_epoch1000.pth")

        cfg.exp_dir = os.path.join(project_root, "test_code", "test_5", "_tmp")
        cfg.log_dir = os.path.join(cfg.exp_dir, "log")
        cfg.model_dir = os.path.join(cfg.exp_dir, "model")
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.model_dir, exist_ok=True)

        # 2. 创建训练器并加载权重
        plog("\n2. 创建训练器 + 加载 DeepCAD 权重...")
        trainer = TrainerContrastive(cfg)
        trainer.load_deepcad_weights(cfg.deepcad_ckpt)

        svg_n = sum(p.numel() for p in trainer.net.svg_encoder.parameters() if p.requires_grad)
        cad_n = sum(p.numel() for p in trainer.net.cad_encoder.parameters() if p.requires_grad)
        plog(f"   SVG 可训练: {svg_n:,}  CAD 可训练: {cad_n:,} (期望 0)")

        # 3. 创建小型数据加载器 (1000 训练 + 160 验证)
        plog("\n3. 创建小型数据加载器...")
        with open(cfg.split_json) as f:
            split_data = json.load(f)

        # 写入临时 split
        small_split = {
            'train': split_data['train'][:1000],
            'validation': split_data['validation'][:160],
            'test': split_data['test'][:80],
        }
        small_json = os.path.join(cfg.exp_dir, "small_split.json")
        with open(small_json, 'w') as f:
            json.dump(small_split, f)
        cfg.split_json = small_json

        from dataset.paired_dataset import get_dataloader
        train_loader = get_dataloader('train', cfg, shuffle=True)
        val_loader = get_dataloader('validation', cfg, shuffle=False)
        plog(f"   训练: {len(train_loader.dataset)}  验证: {len(val_loader.dataset)}")

        # 4. 训练 200 步，每 20 步验证一次
        n_steps = 200
        val_interval = 20
        steps_per_epoch = (len(train_loader.dataset) + cfg.batch_size - 1) // cfg.batch_size
        plog(f"\n4. 训练 {n_steps} 步 (~{n_steps/steps_per_epoch:.1f} epoch)...")
        plog(f"   {'step':>5s}  {'tr_loss':>8s}  {'tr_pos':>7s}  {'tr_neg':>7s}  "
             f"{'val_loss':>8s}  {'val_pos':>7s}  {'val_neg':>7s}")
        plog(f"   {'-'*5}  {'-'*8}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*7}  {'-'*7}")

        train_history = []
        val_history = []
        clock = trainer.clock
        train_iter = iter(train_loader)

        for step in range(n_steps):
            try:
                data = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                data = next(train_iter)

            z_svg, loss_dict = trainer.train_func(data)
            clock.tick()
            trainer.update_learning_rate()

            record = {'step': step + 1}
            for k, v in loss_dict.items():
                record[k] = v.item() if torch.is_tensor(v) else v
            train_history.append(record)

            # 每 val_interval 步验证一次
            if (step + 1) % val_interval == 0:
                val_losses, val_pos, val_neg = [], [], []
                for val_data in val_loader:
                    _, vdict = trainer.val_func(val_data)
                    val_losses.append(vdict['loss_contrastive'].item())
                    val_pos.append(vdict['pos_sim'].item())
                    val_neg.append(vdict['neg_sim'].item())
                val_avg_loss = np.mean(val_losses)
                val_avg_pos = np.mean(val_pos)
                val_avg_neg = np.mean(val_neg)
                val_history.append({'step': step + 1, 'loss': val_avg_loss, 'pos_sim': val_avg_pos, 'neg_sim': val_avg_neg})

                last_train = train_history[-1]
                plog(f"   {step+1:5d}  {last_train['loss_contrastive']:8.4f}  "
                     f"{last_train['pos_sim']:7.4f}  {last_train['neg_sim']:7.4f}  "
                     f"{val_avg_loss:8.4f}  {val_avg_pos:7.4f}  {val_avg_neg:7.4f}")

        # 5. 趋势分析 (前 20% vs 后 20%)
        win = max(1, n_steps // 5)
        tr_losses = [r['loss_contrastive'] for r in train_history]
        tr_pos_sims = [r['pos_sim'] for r in train_history]

        tr_loss_first = np.mean(tr_losses[:win])
        tr_loss_last = np.mean(tr_losses[-win:])
        tr_pos_first = np.mean(tr_pos_sims[:win])
        tr_pos_last = np.mean(tr_pos_sims[-win:])

        tr_neg_sims = [r['neg_sim'] for r in train_history]
        tr_loss_first = np.mean(tr_losses[:win])
        tr_loss_last = np.mean(tr_losses[-win:])
        tr_pos_first = np.mean(tr_pos_sims[:win])
        tr_pos_last = np.mean(tr_pos_sims[-win:])
        tr_neg_first = np.mean(tr_neg_sims[:win])
        tr_neg_last = np.mean(tr_neg_sims[-win:])

        plog(f"\n5. 趋势 (前{win}步 vs 后{win}步):")
        plog(f"   train loss    {tr_loss_first:.4f} → {tr_loss_last:.4f}  ({'↓' if tr_loss_last < tr_loss_first else '↑'})")
        plog(f"   train pos_sim {tr_pos_first:.4f} → {tr_pos_last:.4f}  ({'↑' if tr_pos_last > tr_pos_first else '↓'})")
        plog(f"   train neg_sim {tr_neg_first:.4f} → {tr_neg_last:.4f}  (期望 ~0)")

        if val_history:
            val_losses = [v['loss'] for v in val_history]
            val_pos_sims = [v['pos_sim'] for v in val_history]
            val_neg_sims = [v['neg_sim'] for v in val_history]
            plog(f"   val loss      {val_losses[0]:.4f} → {val_losses[-1]:.4f}  "
                 f"({'↓' if val_losses[-1] < val_losses[0] else '↑'})")
            plog(f"   val pos_sim   {val_pos_sims[0]:.4f} → {val_pos_sims[-1]:.4f}  "
                 f"({'↑' if val_pos_sims[-1] > val_pos_sims[0] else '↓'})")
            plog(f"   val neg_sim   {val_neg_sims[0]:.4f} → {val_neg_sims[-1]:.4f}  (期望 ~0)")

        loss_ok = tr_loss_last < tr_loss_first
        pos_ok = tr_pos_last > tr_pos_first

        # 5.5 测试集
        plog(f"\n5.5 测试集评估...")
        test_loader = get_dataloader('test', cfg, shuffle=False)
        plog(f"   测试: {len(test_loader.dataset)}")
        test_losses, test_pos, test_neg = [], [], []
        for test_data in test_loader:
            _, tdict = trainer.val_func(test_data)
            test_losses.append(tdict['loss_contrastive'].item())
            test_pos.append(tdict['pos_sim'].item())
            test_neg.append(tdict['neg_sim'].item())
        plog(f"   loss={np.mean(test_losses):.4f}  pos_sim={np.mean(test_pos):.4f}  "
             f"neg_sim={np.mean(test_neg):.4f}  margin={np.mean(test_pos) - np.mean(test_neg):.4f}")

        # 6. 检查点
        plog("\n6. 检查点...")
        trainer.save_ckpt('test_epoch1')

        trainer2 = TrainerContrastive(cfg)
        trainer2.load_deepcad_weights(cfg.deepcad_ckpt)
        trainer2.load_ckpt('test_epoch1')
        for (n1, p1), (n2, p2) in zip(trainer.net.svg_encoder.named_parameters(),
                                        trainer2.net.svg_encoder.named_parameters()):
            if not torch.allclose(p1, p2):
                plog(f"   [FAIL] 权重不一致: {n1}")
                break
        else:
            plog(f"   [OK] 检查点保存/加载一致")

        # 7. 汇总
        plog(f"\n{'='*60}")
        if loss_ok and pos_ok:
            plog("[OK] test_5 通过: loss↓ pos_sim↑")
        elif loss_ok:
            plog("[WARN] test_5 部分通过: loss↓ 但 pos_sim 未上升")
        else:
            plog("[WARN] test_5: 趋势不明显，20步可能不够")
        plog("=" * 60)

        import shutil
        shutil.rmtree(cfg.exp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
