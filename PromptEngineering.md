# 对比学习改进 Drawing2CAD —— 分步提示词工程（MVP）

## 背景
- **DeepCAD**：已开源预训练 AE 权重，Encoder 将 CAD 序列编码为 256 维潜向量 z（经 Tanh 约束在 [-1,1]），Decoder 从 z 重建 CAD 序列，重建精度高。
- **Drawing2CAD**：用 SVG 视图数据（npy，每视图 100 行画图序列，1x/3x/4x）预测 CAD 序列，但存在复杂形状无法重建、预测序列渲染报错、参数准确率极低等问题。
- **核心思路**：冻结 DeepCAD 的 Encoder 作为"锚点"，新建 SVG Encoder，用对比学习将 SVG 潜空间与 CAD 潜空间对齐，然后接 DeepCAD 的 Decoder 做推理。

## 数据流概要
```
训练阶段:
  CAD 序列 ──► [DeepCAD Encoder 🔒冻结] ──► z_cad (锚点)
  SVG npy  ──► [SVG Encoder 🟢训练中]  ──► z_svg
                    └── 对比损失 (z_cad, z_svg) ──┘

推理阶段:
  SVG npy ──► [SVG Encoder 🟢] ──► z_svg ──► [DeepCAD Decoder 🔒冻结] ──► CAD 序列
```

其中 `dim_z = 256`，DeepCAD Bottleneck 为 `Linear(256→256) + Tanh`，Drawing2CAD Bottleneck 为残差 GELU 块（维度不变 256→256）。

---


## 第 0 步：创建工作区与软链接数据


**提示词**：

> 我需要在 `e:\Project\MultiView2CAD\` 写代码，用于对比学习实验。请不要修改 DeepCAD/ 和 Drawing2CAD/ 中的任何原有代码，Drawing2CAD和DeepCAD的代码目录仅供参考，不要在任何代码中链接到这两个目录下的文件，以免产生耦合，这是一个独立的项目
使用的数据我已经放在了根目录下的data目录中，包括svg_vec（视图数据）和cad_vec（CAD序列数据）
其中，由于前期进行了数据清洗工作，将结果正确的样本划分为了easy_true、medium_true、hard_true，错误的归到了false里，在filtered_data.json文件中，我们只使用这些true的部分。

> 请继续完成以下操作：
> 1. 直接在根目录下创建结构：
>    ```
>    Muitiview2CAD/
     ├──DeepCAD # 已有，无需改动
     ├── Draing2CAD # 已有无修改动
     ├── data # 已有，仅供参考数据目录写法
>    ├── deepcad_ae_ckpt/            # 用于放置 DeepCAD 预训练权重（先创建空目录）
>    ├── config/
>    │   └── macro.py             # 参考 Drawing2CAD/config/macro.py（公用宏定义）
>    ├── model/
>    │   ├── deepcad_ae.py        # 从 DeepCAD 提取的 AE 模型定义
>    │   ├── svg_encoder.py       # 从 Drawing2CAD 提取的 SVG Encoder 定义
>    │   ├── contrastive_model.py # 对比学习主模型
>    │   └── layers/             # 参考 DeepCAD/model/layers/
>    ├── dataset/
>    │   └── paired_dataset.py    # 配对数据集（同时加载 npy + h5）
>    ├── trainer/
>    │   └── trainer_cl.py # 对比学习训练器
>    ├── train_cl.py     # 训练入口脚本
>    └── test_cl.py      # 推理与评估脚本
>    ```
>
> `requirements.txt`按照Drawing2CAD的

**验证标准**：目录结构完整，`import sys; sys.path.insert(0, '.'); from config.macro import *` 不报错。

---


## 第 1 步：加载 DeepCAD 预训练权重并验证 Encoder/Decoder 可用

**目标**：从 DeepCAD 的 checkpoint 中加载预训练 AE 权重，分别测试 Encoder 编码 + Decoder 解码的完整管线，确认权重可用且重建精度符合预期。

**提示词**：

> 请完成以下任务，在 `contrastive_learning/model/deepcad_ae.py` 中实现 DeepCAD 的 AE 模型加载器：
>
> 1. 直接从 `DeepCAD/model/autoencoder.py` 复制 `CADEmbedding`、`ConstEmbedding`、`Encoder`、`Decoder`、`Bottleneck`、`CADTransformer` 这 6 个类到该文件（不改动原始文件）。
>
> 2. 从 `DeepCAD/model/model_utils.py` 复制需要的辅助函数（不改动原始文件）。
>
> 3. 在 `contrastive_learning/trainer/` 下创建 `deepcad_loader.py`，实现一个 `load_deepcad_ckpt()` 函数：
>    - 接收参数：checkpoint 路径（.pth 文件）
>    - 创建 `CADTransformer` 实例（使用 `ConfigAE` 的默认配置）
>    - 加载 checkpoint 中的 `model_state_dict`
>    - 返回 model（eval 模式，在 cuda 上）
>    - 同时返回 cfg 对象
>
> 4. 在 `contrastive_learning/` 下创建 `verify_deepcad.py` 脚本：
>    - 使用 `DeepCAD/config/configAE.py` 的 `ConfigAE`（设置 phase='test'）
>    - 通过 `DeepCAD/dataset/cad_dataset.py` 的 `get_dataloader` 加载 test 数据（batch_size=4）
>    - 加载 DeepCAD 预训练权重（路径通过命令行参数 `--ckpt` 传入，默认在 `proj_log/<exp_name>/model/latest.pth`）
>    - 对一个 batch 做 encode → decode 重建
>    - 调用 `logits2vec` 转换为 CAD 向量
>    - 打印：
>      - 每个样本的 command accuracy（按 token 比较）
>      - 每个样本的 arg accuracy（对有效参数位置按 tolerance=3 比较）
>      - 潜向量 z 的统计量（mean, std, min, max）——验证 Tanh 约束范围
>    - 打印输出格式示例：
>      ```
>      Sample 0: cmd_acc=0.952, arg_acc=0.783, z_mean=0.12, z_std=0.56, z_min=-0.94, z_max=0.99
>      Sample 1: ...
>      Batch avg: cmd_acc=0.xxx, arg_acc=0.xxx
>      ```
>
> 5. 确保所有 import 使用相对路径（`sys.path.insert(0, ...)` 方式），不对 DeepCAD 或 Drawing2CAD 原始文件做任何修改。
>
> 代码量预估：~150 行新代码。

**验证标准**：运行 `python verify_deepcad.py --ckpt <path>` 后，command accuracy 应在 0.90 以上（对于简单样本），arg accuracy 应在 0.70 以上，z 的各维度值域在 [-1, 1] 之间。

---


## 第 2 步：批量提取 DeepCAD 潜向量作为对比学习的锚点

**目标**：用 DeepCAD 的 Encoder 对所有训练/验证/测试样本的 CAD 序列进行编码，将 z 向量保存到单个 h5 文件中，供后续对比学习直接加载使用（避免每次训练都重新编码）。

**提示词**：

> 请在 `contrastive_learning/` 下创建 `extract_deepcad_z.py` 脚本，完成以下功能：
>
> 1. **加载模型**：复用第 1 步的 `load_deepcad_ckpt()` 加载 DeepCAD 预训练权重。
>
> 2. **遍历数据集**：
>    - 使用 `DeepCAD/dataset/cad_dataset.py` 的 `get_dataloader` 分别加载 train / validation / test 三个 split
>    - 设置 `shuffle=False` 以保持顺序一致
>    - batch_size 设为 256（纯推理，显存压力小）
>
> 3. **编码逻辑**：
>    - 只使用 Encoder（调用 model 的 `encode_mode=True`），不经过 Decoder
>    - 将输出的 z 向量从 GPU 移到 CPU，转为 numpy
>    - z 的形状为 `(N, 1, 256)`，squeeze 为 `(N, 256)`
>    - 同时保存每个样本的 data_id（从 dataloader 返回的 `data['id']` 中提取）
>
> 4. **保存格式**：
>    - 使用 h5py 写入 `contrastive_learning/deepcad_z.h5`
>    - 结构：
>      ```
>      /train_zs        shape (N_train, 256)
>      /train_ids       shape (N_train,)  变长字符串
>      /val_zs          shape (N_val, 256)
>      /val_ids         shape (N_val,)
>      /test_zs         shape (N_test, 256)
>      /test_ids        shape (N_test,)
>      ```
>
> 5. **进度显示**：使用 tqdm 显示每个 split 的处理进度。
>
> 6. **统计输出**：对每个 split 打印：
>    - 样本数量
>    - z 的均值、标准差、最小值、最大值（全局统计量）
>    - 示例：
>      ```
>      train: N=120000, mean=-0.03, std=0.52, min=-1.00, max=0.99
>      val:   N=10000,  mean=-0.02, std=0.51, min=-0.99, max=0.98
>      test:  N=10000,  mean=-0.03, std=0.52, min=-1.00, max=0.99
>      ```
>
> 7. 命令行参数：`--ckpt` 指定 checkpoint 路径，`--data_root` 指定 DeepCAD 数据根目录。
>
> 代码量预估：~100 行新代码。

**验证标准**：运行后生成 `deepcad_z.h5` 文件，h5py 可正常读取，z 的值域严格在 [-1, 1] 范围内（Tanh 激活），train/val 的统计量应高度一致。

---


## 第 3 步：实现配对数据集类（SVG + CAD + 预提取的 z）

**目标**：创建一个 PyTorch Dataset，同时加载 Drawing2CAD 的 SVG npy 数据和对应的 DeepCAD 潜向量 z（从 h5 文件读取），为对比学习提供配对训练数据。

**提示词**：

> 请在 `contrastive_learning/dataset/paired_dataset.py` 中实现 `PairedContrastiveDataset` 类：
>
> 1. **数据加载逻辑**：
>    - 输入：SVG npy 数据目录、CAD h5 数据目录、`deepcad_z.h5` 文件路径、`train_val_test_split.json` 文件路径、phase（train/validation/test）、input_option（1x/3x/4x）
>    - 从 split json 中读取指定 phase 的 data_id 列表
>    - `__getitem__` 返回一个 dict：
>      ```python
>      {
>          "svg_view":    tensor (S_svg,),       # 视图编号
>          "svg_command": tensor (S_svg,),       # SVG 命令
>          "svg_args":    tensor (S_svg, 8),     # SVG 参数
>          "z_cad":       tensor (256,),          # DeepCAD 预提取的潜向量（锚点）
>          "cad_command": tensor (S_cad,),        # CAD GT 命令（评估用，可选）
>          "cad_args":    tensor (S_cad, 16),     # CAD GT 参数（评估用，可选）
>          "id":          str                      # data_id
>      }
>      ```
>
> 2. **SVG 数据解析**（复用 Drawing2CAD 的逻辑）：
>    - 读取 `{svg_vec_dir}/{data_id}.npy`
>    - 根据 `input_option` 切片：
>      - `1x`：`data[300:, :]`（S=100）
>      - `3x`：`data[:300, :]`（S=300）
>      - `4x`：`data[:, :]`（S=400）
>    - 第 0 列为 view，第 1 列为 command，第 2 列起为 args
>
> 3. **潜向量查找**：
>    - 在 `__init__` 中预加载对应 phase 的 zs 和 ids 到内存（256 维 float32，内存占用不大）
>    - 构建 `id → z` 的字典映射，在 `__getitem__` 中 O(1) 查找
>    - 如果 data_id 找不到对应的 z，抛出明确异常（打印缺失的 id）
>
> 4. **DataLoader 工厂函数**：
>    - 实现 `get_paired_dataloader(phase, config, shuffle)` 返回 DataLoader
>
> 5. **数据验证脚本**：
>    - 在文件末尾添加 `if __name__ == '__main__':` 测试块
>    - 创建 dataset 实例，遍历前 5 个样本，打印每个 tensor 的 shape 和 z 的前 5 个值
>    - 验证 SVG 和 CAD 的 data_id 能正确匹配
>
> 代码量预估：~120 行新代码。

**验证标准**：运行 `python dataset/paired_dataset.py` 后，打印的 shape 应与预期一致（SVG S=100/300/400，CAD S=60，z=(256,)），z 值合理，无异常。

---


## 第 4 步：实现 SVG Encoder 模块与对比学习模型

**目标**：从 Drawing2CAD 中提取 SVG Encoder 的核心代码，构建一个独立的 `SVGEncoder`（不带 Decoder），并实现对比学习主模型 `ContrastiveModel`，包含 InfoNCE 对比损失。

**提示词**：

> 请在 `contrastive_learning/model/` 下创建两个文件：
>
> ### 4a. `svg_encoder.py` —— SVG Encoder 模块
>
> 1. 从 `Drawing2CAD/model/model.py` 中提取并复制以下类（不修改原始文件）：
>    - `SVGEmbedding`：SVG 的 view + command + args 嵌入层
>    - `Encoder`：Transformer Encoder（注意 import 路径指向 `model.layers` 软链接）
>    - `Bottleneck`：残差 GELU 瓶颈层（256 → 128 → 256）
>
> 2. 新建一个 `SVGEncoder` 类，组合以上三个模块：
>    ```python
>    class SVGEncoder(nn.Module):
>        def __init__(self, cfg):
>            super().__init__()
>            self.embedding = SVGEmbedding(cfg, seq_len=...)
>            self.encoder = Encoder(cfg)
>            self.bottleneck = Bottleneck(cfg)
>
>        def forward(self, view, command, args):
>            # 返回 z_svg: shape (1, N, 256)
>            # 逻辑与 Drawing2CAD Encoder.forward 一致
>    ```
>
> 3. 从 `Drawing2CAD/model/model_utils.py` 复制所需的辅助函数。
>
> ### 4b. `contrastive_model.py` —— 对比学习主模型
>
> 1. 从 `DeepCAD/model/autoencoder.py` 复制 `CADEmbedding`、`ConstEmbedding`、`FCN`、`Decoder`、`Bottleneck`（如果第 1 步未做，请做）
>
> 2. 实现 `DeepCADEncoder` 类（只编码，不解码）：
>    ```python
>    class DeepCADEncoder(nn.Module):
>        """只包含 DeepCAD 的 Encoder + Bottleneck，输出 z_cad (1, N, 256)"""
>        def __init__(self, cfg):
>            # 使用 DeepCAD 的 Encoder + Bottleneck(Linear+Tanh)
>            # 注意：DeepCAD 的 Encoder 需要 commands, args 输入
>            # Bottleneck 是 Linear(256→256) + Tanh
>    ```
>
> 3. 实现 `ContrastiveModel` 类：
>    ```python
>    class ContrastiveModel(nn.Module):
>        def __init__(self, cfg_deepcad, cfg_drawing):
>            self.svg_encoder = SVGEncoder(cfg_drawing)      # 可训练
>            self.cad_encoder = DeepCADEncoder(cfg_deepcad)   # 冻结
>            self.cad_decoder = Decoder(cfg_deepcad)          # 冻结（推理用）
>
>        def forward(self, svg_view, svg_command, svg_args,
>                    cad_command=None, cad_args=None):
>            z_svg = self.svg_encoder(svg_view, svg_command, svg_args)
>            with torch.no_grad():
>                z_cad = self.cad_encoder(cad_command, cad_args)
>            return z_svg, z_cad
>
>        def decode(self, z_svg):
>            return self.cad_decoder(z_svg)
>    ```
>
> 4. 实现 InfoNCE 对比损失函数 `ContrastiveLoss`：
>    ```python
>    class ContrastiveLoss(nn.Module):
>        def __init__(self, temperature=0.07):
>            # temperature 是可学习的或固定的
>        def forward(self, z_svg, z_cad):
>            # z_svg: (1, N, 256), z_cad: (1, N, 256)
>            # 1. 对每个向量做 L2 归一化
>            # 2. 计算余弦相似度矩阵 (N, N)
>            # 3. 使用 InfoNCE 损失：对角线为正样本对
>            #    - 对称损失：L = (L_svg2cad + L_cad2svg) / 2
>            # 4. 额外计算并返回以下指标（用于监控，不用于梯度）：
>            #    - pos_sim: 对角线（正样本对）的平均余弦相似度
>            #    - neg_sim: 非对角线（负样本对）的平均余弦相似度
>            #    - margin: pos_sim - neg_sim
>    ```
>
> 5. 温度系数 temperature 的推荐默认值为 0.07（CLIP 的经验值），z_cad 经过 Tanh 输出在 [-1,1]，z_svg 经过残差 GELU 无范围约束——L2 归一化后在单位球面上计算余弦相似度，消除模长差异。
>
> 代码量预估：~200 行新代码（svg_encoder.py ~80行，contrastive_model.py ~120行）。

**验证标准**：在 Python 交互环境中实例化 `ContrastiveModel`，构造随机输入做一次 forward，打印 z_svg 和 z_cad 的 shape（均应为 `(1, N, 256)`），运行 ContrastiveLoss 得到合理的标量值（约 log(N) ≈ 5-6 附近）。

---


## 第 5 步：实现对比学习训练器与最小可运行训练脚本

**目标**：实现训练器逻辑（加载预训练权重、冻结 CAD Encoder/Decoder、优化 SVG Encoder），编写一个最小可运行的训练脚本，在小批量数据上验证 loss 能下降。

**提示词**：

> 请在 `contrastive_learning/trainer/` 下创建 `trainer_contrastive.py`，并创建训练入口脚本 `train_contrastive.py`。
>
> ### 5a. `trainer/trainer_contrastive.py` —— 训练器
>
> 1. 从 `Drawing2CAD/trainer/base.py` 复制 `BaseTrainer` 和 `TrainClock` 类（不修改原始文件）。
>
> 2. 实现 `TrainerContrastive` 类，继承 `BaseTrainer`：
>    ```python
>    class TrainerContrastive(BaseTrainer):
>        def build_net(self, cfg):
>            # 创建 ContrastiveModel
>            # cfg_deepcad: 从 ConfigAE 构建
>            # cfg_drawing: 从 Config 构建（Drawing2CAD）
>
>        def load_deepcad_weights(self, ckpt_path):
>            # 加载 DeepCAD 预训练权重到 self.net.cad_encoder 和 self.net.cad_decoder
>            # 使用严格的 state_dict 匹配（只加载存在的 key）
>            # HINT: DeepCAD checkpoint 的 key 前缀是 'encoder.', 'bottleneck.', 'decoder.'
>            # 加载完成后冻结：param.requires_grad = False
>
>        def set_loss_function(self):
>            # 使用 ContrastiveLoss(temperature=cfg.temperature)
>
>        def forward(self, data):
>            # svg_view, svg_command, svg_args = ...
>            # cad_command, cad_args = ...
>            # z_svg, z_cad = self.net(svg_view, svg_command, svg_args, cad_command, cad_args)
>            # loss_dict = self.loss_func(z_svg, z_cad)
>            # 额外在 loss_dict 中加入 pos_sim, neg_sim, margin 等监控指标
>    ```
>
> 3. 重写 `set_optimizer`，只优化 `self.net.svg_encoder.parameters()`。
>
> 4. 重写 `save_ckpt` 和 `load_ckpt`：只保存/加载 SVG Encoder 的权重（因为 CAD Encoder/Decoder 是冻结的预训练权重）。
>
> ### 5b. `train_contrastive.py` —— 训练入口
>
> 1. 使用 argparse 接受以下参数：
>    - `--deepcad_ckpt`：DeepCAD 预训练权重路径（必填）
>    - `--data_root`：数据集根目录（Drawing2CAD 格式）
>    - `--cad_data_root`：DeepCAD CAD 数据根目录
>    - `--z_h5_path`：第 2 步提取的 `deepcad_z.h5` 路径（必填）
>    - `--input_option`：1x / 3x / 4x（默认 3x）
>    - `--batch_size`：默认 128
>    - `--lr`：默认 1e-4
>    - `--temperature`：对比学习温度系数，默认 0.07
>    - `--nr_epochs`：默认 100
>    - `--proj_dir`：日志和模型保存目录
>    - `--exp_name`：实验名称
>    - `--val_frequency`：每 N 步验证一次，默认 50
>
> 2. 训练循环：
>    - 使用 `PairedContrastiveDataset` 和 DataLoader
>    - 每个 step 打印 loss、pos_sim、neg_sim、margin
>    - 格式：`EPOCH[0][10] loss=3.245 pos_sim=0.72 neg_sim=0.05 margin=0.67`
>    - 验证时计算并打印同样的指标
>
> 3. 第一个 checkpoint 在 epoch 1 结束后保存（用于快速验证流程跑通）。
>
> 代码量预估：~180 行新代码（trainer ~100行，train脚本 ~80行）。

**验证标准**：运行训练脚本 1 个 epoch（即使不收敛），确认：
- loss 值从初始的 ~log(batch_size) 附近开始下降
- pos_sim 逐渐上升，neg_sim 逐渐下降
- margin 逐渐增大
- 无 CUDA 报错，checkpoint 正常保存
- 训练速度合理（>10 it/s）

---


## 第 6 步：实现验证阶段的潜空间可视化监控

**目标**：在训练过程中定期对验证集做潜空间分析，生成可视化输出，直观判断对比学习是否有效地将 SVG 和 CAD 潜空间拉近。

**提示词**：

> 请在 `TrainerContrastive` 中增加一个 `validate_latent_space()` 方法，并在训练入口中每 N 个 epoch 调用一次。
>
> 该方法完成以下工作：
>
> 1. **收集验证集潜向量**：
>    - 遍历验证集 DataLoader（shuffle=False）
>    - 对每个 batch 计算 z_svg 和 z_cad
>    - 收集所有 z_svg 和 z_cad（detach → cpu → numpy）
>    - 最终得到两个 `(N_val, 256)` 的矩阵
>
> 2. **计算并打印以下指标**：
>    ```python
>    # a) 配对余弦相似度
>    paired_cos_sim = 逐对计算 cosine_similarity(z_svg[i], z_cad[i]) 的均值、中位数、标准差
>
>    # b) 最近邻检索准确率 (Recall@1)
>    用 z_svg[i] 在 z_cad 全集中检索，看最近邻是不是 i 本身
>    recall_at_1 = 匹配的比例
>
>    # c) 跨模态 vs 同模态相似度对比
>    cross_modal_sim = mean(cos_sim(z_svg[i], z_cad[i]))      # 匹配对
>    svg_self_sim    = mean(cos_sim(z_svg[i], z_svg[j!=i]))   # 不同 SVG 之间
>    cad_self_sim    = mean(cos_sim(z_cad[i], z_cad[j!=i]))   # 不同 CAD 之间
>    ```
>
> 3. **将指标写入 TensorBoard**（复用 `self.val_tb`）：
>    ```python
>    self.val_tb.add_scalar("contrastive/paired_cos_sim_mean", ..., epoch)
>    self.val_tb.add_scalar("contrastive/paired_cos_sim_median", ..., epoch)
>    self.val_tb.add_scalar("contrastive/recall_at_1", ..., epoch)
>    self.val_tb.add_scalar("contrastive/cross_modal_sim", ..., epoch)
>    self.val_tb.add_scalar("contrastive/svg_self_sim", ..., epoch)
>    self.val_tb.add_scalar("contrastive/cad_self_sim", ..., epoch)
>    self.val_tb.add_scalar("contrastive/margin_cross_vs_svg", ..., epoch)
>    ```
>
> 4. **打印格式化输出**（示例）：
>    ```
>    === Latent Space Eval (Epoch 10) ===
>    Paired cos_sim:  mean=0.723  median=0.751  std=0.142
>    Recall@1:        0.654 (6540/10000)
>    Cross-modal sim:  0.723
>    SVG self sim:     0.082
>    CAD self sim:     0.091
>    =====================================
>    ```
>
> 5. 为了控制计算量，如果验证集超过 5000 个样本，随机采样 5000 个做分析。
>
> 代码量预估：~80 行新代码（Trainer 中新增方法，train 脚本中增加调用逻辑）。

**验证标准**：训练几个 epoch 后，日志中能看到 paired_cos_sim 稳步上升，Recall@1 逐步提高，cross_modal_sim 明显大于 self_sim（说明跨模态对齐有效，而非模型坍塌）。

---


## 第 7 步：使用 DeepCAD Decoder 做端到端推理与准确性评估

**目标**：训练完成后（或训练到一定阶段），使用训练好的 SVG Encoder + 冻结的 DeepCAD Decoder 做端到端推理，评估最终 CAD 序列的 command accuracy 和 parameter accuracy，与原始 Drawing2CAD 结果做对比。

**提示词**：

> 请在 `contrastive_learning/` 下创建 `test_contrastive.py` 脚本，实现端到端推理与评估。
>
> 1. **加载模型**：
>    - 初始化 `ContrastiveModel`（SVG Encoder 从对比学习 checkpoint 加载，CAD Encoder/Decoder 从 DeepCAD 预训练权重加载）
>    - 全部设为 eval 模式
>    - CAD Encoder 在推理阶段不需要（仅 Decoder 需要）
>
> 2. **推理流程**（对每个 batch）：
>    ```python
>    z_svg = model.svg_encoder(svg_view, svg_command, svg_args)
>    outputs = model.cad_decoder(z_svg)  # 返回 (command_logits, args_logits)
>    ```
>
> 3. **转换为 CAD 向量**（复用 Drawing2CAD 的 `logits2vec` 逻辑）：
>    ```python
>    out_command = argmax(softmax(command_logits, dim=-1), dim=-1)
>    out_args = argmax(softmax(args_logits, dim=-1), dim=-1) - 1
>    # 用 CAD_CMD_ARGS_MASK 对填充位置填入 -1
>    out_cad_vec = concat([out_command.unsqueeze(-1), out_args], dim=-1)
>    ```
>
> 4. **评估指标**（复现 DeepCAD `evaluate_ae_acc.py` 的逻辑）：
>    - 按 command 类型（Line/Arc/Circle/Ext）分别计算参数准确率
>    - 对需要 tolerance=3 的参数使用容差比较
>    - 对需要严格相等的参数（如 Arc 的 f 标志、Ext 的 b/u）使用精确比较
>    - 输出指标：
>      ```
>      avg command acc (ACC_cmd):    0.xxx
>      avg param acc (ACC_param):    0.xxx
>      each command count:           [...]
>      each command acc:             [...]
>      Line  param acc:              [...]
>      Arc   param acc:              [...]
>      Circle param acc:             [...]
>      Ext   param acc:              [...]
>      ```
>
> 5. **保存推理结果**：
>    - 将每个测试样本的 `out_vec` 和 `gt_vec` 保存到 `{exp_dir}/test_results/` 目录下的 h5 文件
>    - 文件命名：`{data_id}_vec.h5`，包含 `out_vec` 和 `gt_vec` 两个 dataset
>    - 只保存有效部分（EOS 之前）
>
> 6. **对比基线**：
>    - 如果存在 Drawing2CAD 原始模型的测试结果，同时加载并计算其指标
>    - 在同一脚本中打印对比表格：
>      ```
>      Metric              | Original Drawing2CAD | Contrastive (Ours)
>      --------------------+-----------------------+--------------------
>      avg cmd acc         | 0.xxx                 | 0.xxx
>      avg param acc       | 0.xxx                 | 0.xxx
>      Line param acc      | 0.xxx                 | 0.xxx
>      Arc param acc       | 0.xxx                 | 0.xxx
>      Circle param acc    | 0.xxx                 | 0.xxx
>      Ext plane acc       | 0.xxx                 | 0.xxx
>      Ext trans acc       | 0.xxx                 | 0.xxx
>      Ext extent acc      | 0.xxx                 | 0.xxx
>      ```
>
> 7. 命令行参数：`--svg_ckpt`（对比学习 checkpoint），`--deepcad_ckpt`（DeepCAD 预训练权重），`--drawing2cad_ckpt`（原始 Drawing2CAD checkpoint，可选），`--input_option`，`--data_root`。
>
> 代码量预估：~180 行新代码。

**验证标准**：运行后在测试集上得到完整的 accuracy 报告，对比学习方案的各项指标应高于（或至少持平）原始 Drawing2CAD。特别关注复杂形状（非长方体/圆柱）的 accuracy 是否有提升。

---


## 第 8 步（可选进阶）：引入难负样本挖掘与数据增强

**目标**：在第 5-7 步基线跑通后，提升对比学习效果。实现批次内难负样本挖掘（hard negative mining），并对 SVG 数据添加轻量增强。

**提示词**：

> 请对现有对比学习管线做以下改进：
>
> ### 8a. 难负样本挖掘
>
> 1. 修改 `ContrastiveLoss`，增加 `hard_neg_weight` 参数：
>    - 在批次内计算余弦相似度矩阵后
>    - 对每个 anchor，找出相似度最高的 K 个负样本（K 可配置，默认取 batch_size 的 10%）
>    - 对这些"难负样本"在 InfoNCE 损失中赋予更高权重（weight = 2.0）
>
> ### 8b. SVG 数据增强
>
> 2. 在 `PairedContrastiveDataset` 中添加可选的增强：
>    - `--augment` 命令行开关
>    - 增强策略：
>      - 对 SVG 参数做微小随机扰动（加高斯噪声，std=1 个量化单位，然后 clamp 到有效范围）
>      - 随机丢弃 5% 的 SVG command（替换为 EOS 的 token ID）
>    - 增强只在训练时应用，验证/测试时不变
>    - 增强后的 SVG 数据理论上应与同一 z_cad 对齐，这提供了一种数据层面的正则化
>
> 3. 训练时通过 `--augment` 和 `--hard_neg_k 12` 等参数控制开关。

**验证标准**：重新训练后，paired_cos_sim 应更快收敛，Recall@1 应高于不加增强/难负样本挖掘的基线。

---


## 各步骤关系与依赖图

```
第 0 步（工作区搭建）
  └─► 第 1 步（DeepCAD 权重验证）
        └─► 第 2 步（批量提取潜向量）
              └─► 第 3 步（配对数据集）
                    └─► 第 4 步（SVG Encoder + 对比模型）
                          └─► 第 5 步（训练器 + 训练脚本）
                                ├─► 第 6 步（潜空间可视化监控）
                                └─► 第 7 步（端到端推理评估）
                                      └─► 第 8 步（难负样本 + 增强）
```

- 第 0-2 步是**基础设施**，完成后可独立验证
- 第 3-4 步是**核心建模**，完成后可做单元测试
- 第 5 步是**首次可训练**的里程碑，即使只跑 1 epoch
- 第 6-7 步是**评估体系**，与第 5 步可并行开发
- 第 8 步是**进阶优化**，依赖第 5 步跑通

每一步完成后都有明确的可运行脚本和可观测指标，不会出现"写了一大堆代码但跑不起来"的情况。
