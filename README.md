# KDA-Hybrid-LM

从零实现 DeltaNet、Gated DeltaNet 与 KDA 的矩阵记忆更新，构建可配置的小型混合语言模型。

项目研究三个问题：固定大小的状态能记住多少信息；少量全注意力层能否补足检索能力；不同混合比例在语言建模质量、缓存显存和吞吐之间如何取舍。算法来自已有研究，本项目贡献定位为独立实现、正确性验证与可复现的对照分析。

## 当前开发进度

状态核对：2026-12-14。当前已完成递推组件、完整混合模型和最小语言模型训练管线，尚未完成正式研究实验。按照原始计划，阶段 A 的计算组件已具备，MQAR 尚缺；阶段 B/C 的分块尚未实现，Triton 递推前向已编写但待 GPU 验收；阶段 D 已有 FP32 最小流程，BF16 稳定长训练待验收。

| 模块 | 已实现 | 尚缺 |
|---|---|---|
| Mixer | SoftmaxAttention、LinearAttention、DeltaNet、GatedDeltaNet、KDA；统一调用接口 | 分块并行、Triton GPU 验收、参考库对拍 |
| 基础组件 | RMSNorm、SwiGLU、RoPE、因果短卷积 | 短卷积接入模型及组合状态 |
| 模型 | Pre-Norm Block、按层配置 Mixer、下一 token 损失、混合缓存、贪心生成 | 更完整的生成策略 |
| 数据 | TinyStories TXT 下载、训练集 BPE、固定 train/validation/test token 划分 | 通用数据模块目前仍有占位文件 |
| 训练 | 标准 Adam、梯度累积、固定验证、种子复验、配置/源码记录、最终检查点和损失图 | warmup/调度、AMP、周期检查点与断点续训 |
| MQAR | 数据集接口草稿 | 样本生成、训练、准确率与容量曲线 |
| 效率与实验 | 实验设计文档 | 混合比例消融、needle、prefill/decode、显存基准和正式结果 |

当前 GDN/KDA 使用简化的 sigmoid 遗忘门，未复现论文完整门控参数化、卷积和输出门控。LinearAttention 是 L2 归一化 Q/K、不带分母归一化的关联记忆基线。递推实现中的 Python 时间循环用于验证公式，不能据此宣称 GPU 加速。

## 快速开始

Windows 开发环境已经安装在项目 `.venv` 时：

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\start_training.ps1 --mode smoke --device cpu
# 混合模型短试跑，每一项对应一层
.\start_training.ps1 --mode smoke --layer-types gdn gdn gdn softmax
```

新环境安装见 [环境文档](docs/environment.md)。Linux GPU 服务器：

```bash
git clone https://github.com/Unsone/KDA-Hybrid-LM.git
cd KDA-Hybrid-LM
bash scripts/setup_linux.sh
bash start_training.sh smoke
bash start_training.sh prepare --download
bash start_training.sh train --device cuda --steps 100 --seeds 42 --layer-types gdn gdn gdn softmax
```

正式长训练前先验证真实数据上的损失、显存和吞吐。安装与后台运行见 [Linux 指南](docs/linux_server.md)，模型选择与输出说明见 [训练指南](docs/launch_training.md)。smoke 使用合成英文句子和 byte token，仅检查流程。

## 模型与状态

```python
import torch
from kda_hybrid_lm.models import HybridLM, ModelConfig

config = ModelConfig(
    vocab_size=256, hidden_dim=32, intermediate_dim=80, num_heads=4,
    layer_types=("gdn", "gdn", "gdn", "softmax"),
)
model = HybridLM(config)
tokens = torch.randint(256, (2, 16))
output = model(tokens, labels=tokens)
output.loss.backward()
```

模型为 Embedding → 多个 Pre-Norm Block → RMSNorm → 词表投影。每个 Block 包含 Mixer、SwiGLU 和两条残差连接。混合指不同层选用不同 Mixer；3:1 指三层递推 Mixer 配一层全注意力。

SoftmaxAttention 保存 `(K,V)`，各为 `[B,H,L,D]`；四种递推 Mixer 保存 `[B,H,D,D]` 状态，行对应 value，列对应 key。各层状态独立保存。`state` 控制历史读取，`use_cache` 控制新状态返回；返回的状态不会自动截断梯度。固定状态大小不等于训练总显存与序列长度无关。

## 工程结构

```text
src/kda_hybrid_lm/
  mixers/       五种 Mixer 与公共基类
  modules/      Norm、MLP、RoPE、短卷积
  models/       配置、Block、LM、生成、状态
  train/        最小训练器、标准 Adam、损失绘图；调度/续训待做
  kernels/      Triton 递推前向已编写；PyTorch 分块仍占位
  tasks/        MQAR 草稿，其余任务占位
  data/         通用数据组件占位；当前预处理在 scripts/prepare_data.py
  evaluation/   独立评估组件占位；当前 LM 验证在训练器中
  utils/        通用工具占位
scripts/        LM 训练、TinyStories 预处理、训练曲线绘图、Linux 安装
configs/        规划中的配置文件占位，尚未接入加载
experiments/    批量实验占位
bench/          已有 Mixer 前向基准，其余性能基准占位
tests/          组件、模型和训练管线测试；部分文件仍占位
docs/           数学、架构、环境、训练与实验计划
```

数据、检查点、历史结果不默认提交 Git。当前清理只移除优化器尺度研究相关代码，已有本地结果保留；旧实验 CLI 和逐参数日志不再由主线维护。

## 下一步与验收

1. 完成 MQAR 样本生成与准确率计算，比较五种 Mixer 的记忆容量。
2. 实现分块 PyTorch，与递推版对齐输出、最终状态和梯度，并与参考库对拍。
3. 小规模验证纯 Transformer、纯 GDN、3:1、7:1；统一数据、预算、验证集与超参搜索口径，记录真实参数量。
4. 验收 Triton 前向，完善 prefill/decode、缓存显存基准，区分理论复杂度和实测结果。
5. 算力允许后扩展到约 20M、100M 模型，形成多种子曲线与技术报告。

原计划的最低展示标准是递推/分块验证加 MQAR 结果，目前尚未达成。没有正式训练曲线、质量提升、GPU 加速或显存下降的研究结论；测试通过不等于论文效果复现。

## 文档与参考

[文档索引](docs/README.md) · [开发状态](docs/project_status.md) · [架构](docs/architecture.md) · [数学](docs/math.md) · [实验计划](docs/experiments.md) · [基准规范](docs/benchmarks.md)

算法参考：[DeltaNet](https://arxiv.org/abs/2102.11174)、[Gated Delta Networks](https://arxiv.org/abs/2412.06464)、[Kimi Linear / KDA](https://arxiv.org/abs/2510.26692)、[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)。论文指标不等于本仓库结果。

Triton 最新实现与验证边界见 [Triton 文档](docs/triton.md)。仅推理前向，不支持训练反向；尚无 GPU 实测结果。
