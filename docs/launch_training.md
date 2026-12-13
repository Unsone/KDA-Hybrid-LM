# 语言模型训练指南

训练主线是比较 Mixer 与混合层布局，所有架构先使用标准 Adam。优化器尺度分配、理论 RMS、尺度打乱及其搜索/逐参数诊断已经移除。模型与 Mixer 的前向接口保持不变；旧优化器实验命令不再适用，历史结果仍保留在本地或 Git 历史中。

## 最小试跑

```powershell
.\start_training.ps1 --mode smoke --device cpu
.\start_training.ps1 --mode smoke --layer-types gdn gdn gdn softmax
```

跨平台可直接使用 `python scripts/train_lm.py`，Linux 包装入口为 `bash start_training.sh smoke`。smoke 默认两层纯 Transformer、hidden_dim=32、8 步、seed=42，使用内置合成句子与 byte token。它用于检查流程，不提供研究结论。

## 指定架构

`--layer-types` 每项对应一层，可选 softmax、linear、delta、gdn、kda；显式指定后覆盖 `--layers`。不指定时使用 `--layers` 层纯 Transformer。

```bash
# 纯 Transformer / 纯 GDN / 3:1 / 7:1 的布局示例
python scripts/train_lm.py --mode smoke --layer-types softmax softmax softmax softmax
python scripts/train_lm.py --mode smoke --layer-types gdn gdn gdn gdn
python scripts/train_lm.py --mode smoke --layer-types gdn gdn gdn softmax
python scripts/train_lm.py --mode smoke --layer-types gdn gdn gdn gdn gdn gdn gdn softmax
```

这些是功能示例。公平实验还需控制总层数、参数量、token 预算和搜索预算；不能直接把上述不同层数的结果作为混合比例结论。正式批量架构消融入口尚未完成。

## 真实语料

```bash
python scripts/prepare_data.py --download
python scripts/train_lm.py --mode train --device cuda --steps 100 --seeds 42 --layer-types gdn gdn gdn softmax
```

预处理训练集 BPE，保存 train.npy、validation.npy、test.npy、metadata.json 和 tokenizer。可用 `--data-dir` 指向已有预处理目录。下载与安装选项见 [Linux 指南](linux_server.md)。

train 默认六层纯 Transformer、hidden_dim=256、intermediate_dim=688、4 heads，batch=8、accumulation=4、length=256、6104 步，seed=42/43/44 顺序运行。正式默认预算较长，先显式指定短步数和单个种子验收。

每步目标 token 数为 batch_size × accumulation × length。当前为 FP32、恒定学习率（默认 0.001）、Adam betas=(0.9,0.999)、eps=1e-8、weight_decay=0，无 AMP、warmup 或梯度裁剪。验证使用固定、不重叠目标，按 token 数加权 NLL，并计算 PPL。最终 test 在各次训练完成后评估，不应据此调参。

## 输出与复现

每次启动创建新目录，默认 `outputs/metrics/模式-时间戳/`：

- launch.json、code-version.txt、working-tree.patch、source/：参数、可用的 Git 版本记录和源码快照。
- seed42/ 等：config.json、metrics.jsonl、result.json 和 last.pt。
- summary.json：各个种子的训练、验证和最终 test 指标。
- figures/loss.png：训练与验证曲线；`--no-plots` 可关闭。

检查点包含模型、优化器、模型配置、步数、训练元数据与 Torch/数据/CUDA RNG。当前只在单次训练结束时保存，尚未实现周期保存和中断续训。独立运行同一架构、同一种子时可用初始参数摘要核对初始化；不同架构形状不同，不能要求参数摘要相同。

吞吐字段包含验证和日志等训练循环开销，尚未做独立 GPU 同步基准，不能用作纯内核吞吐结论。

下载完整结果目录后可重新绘图，也可叠加不同架构：

```bash
python scripts/plot_training.py --runs /path/to/run-a /path/to/run-b --output outputs/figures/layouts
```

结果目录中的 seed 子目录必须一并保留。旧优化器实验结果格式不由新绘图入口兼容。
