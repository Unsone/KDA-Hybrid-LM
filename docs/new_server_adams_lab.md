# 新 Linux 服务器：单张 RTX 4090 运行四组实验

运行 `AdamS_Lab` 分支。默认模型约 894 万参数、6 层、hidden=256、序列长度 256，FP32，microbatch=8、梯度累计 4。24GB 显存预计足够，具体可用显存以服务器实际占用和 CUDA 检查为准。四组顺序运行，不需要四张卡。下面假设可用 GPU 编号为 0；以 `nvidia-smi` 为准，不沿用旧机器的 4 号卡。

## 1. Clone

```bash
mkdir -p "$HOME/lcx"
cd "$HOME/lcx"
git -c http.version=HTTP/1.1 clone --branch AdamS_Lab --single-branch https://github.com/Unsone/KDA-Hybrid-LM.git
cd KDA-Hybrid-LM
git branch --show-current
nvidia-smi
```

HTTPS 不需要配置 SSH 公钥；显式使用 HTTP/1.1 避免此前出现的 HTTP/2 framing 错误。

## 2. 安装环境

所有命令在仓库根目录执行。明确使用本仓库内部 `.venv`，避免误用旧机器父目录中的环境。

已有 Conda 时，可以显式创建 Python 3.11 环境（只在 `.venv` 尚未创建时执行）：

```bash
conda create --yes --prefix "$PWD/.venv" --override-channels --channel conda-forge python=3.11 pip
export VENV_DIR="$PWD/.venv"
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_linux.sh
```

不必先 conda activate：安装和训练脚本都调用这个目录中的 Python。如果没有 Conda，但已经有 Python 3.11/3.12，直接执行 `export VENV_DIR="$PWD/.venv"` 和安装脚本即可；脚本会创建 venv。系统既无支持版本的 Python、又无 Conda 时，需要先安装其一。

默认安装 `torch==2.9.1+cu126`，与原实验的 CUDA wheel 系列一致。脚本为 Triton 等依赖增加 PyPI 来源；其余包固定在 `requirements-linux.txt`。不需要单独安装系统 CUDA Toolkit，但机器必须有可用的 NVIDIA 驱动和 GPU 访问权限。实际 CUDA 张量乘法检查失败时，不要继续长训练。

```bash
CUDA_VISIBLE_DEVICES=0 "$VENV_DIR/bin/python" -c 'import sys,numpy,torch; print(sys.executable); print(numpy.__version__, torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory/2**30, "GiB")'
```

`PIP_INDEX_URL` 可指定普通依赖镜像；`TORCH_EXTRA_INDEX_URL` 可指定 PyTorch 依赖的备用索引；如使用已装好的环境，可设 `TORCH_BACKEND=existing`。本机 Windows 验证不等于已在新服务器完成 CUDA 安装，最终以此检查和 smoke 为准。

## 3. 数据

Git 不包含训练数据。优先完整复制旧服务器的 `data/processed/tinystories/`，其中包括 `train.npy`、`validation.npy`、`test.npy`、`tokenizer.json`、`metadata.json`。这样保留相同 token 化结果和划分；新入口会校验这些文件的 SHA256。

旧服务器打包：

```bash
cd /data/yyd/lcx/KDA-Hybrid-LM/KDA-Hybrid-LM
tar -czf "$HOME/tinystories-processed.tar.gz" -C data/processed tinystories
```

把此文件传到新服务器 `$HOME/` 后，在新仓库解压：

```bash
mkdir -p data/processed
tar -xzf "$HOME/tinystories-processed.tar.gz" -C data/processed
```

若不复用旧数据且新服务器能访问 Hugging Face，可重新准备：

```bash
bash start_training.sh prepare --download
```

若下载受网络限制，可上传原始 TXT 再执行：

```bash
bash start_training.sh prepare --train-text data/raw/TinyStories-train.txt --valid-text data/raw/TinyStories-valid.txt
```

只选一种准备方式；已存在处理目录时不用再次 prepare。重新训练 BPE 后，不应默认与旧实验逐 token 一致；四组新实验共享同一份新数据仍可内部公平比较，跨旧/新实验比较须核对数据哈希。

## 4. 四组短检查

```bash
CUDA_VISIBLE_DEVICES=0 bash start_training.sh norm-ablation --smoke --device cuda
```

这只检查合成数据上的训练/记录/绘图链路，不能判断模型效果。smoke 的模型更小，不能用于估计正式训练显存峰值。

## 5. 正式从头运行四组 × 三种子

```bash
export VENV_DIR="$PWD/.venv"
mkdir -p outputs/logs
LOG="outputs/logs/norm-ablation-fresh-$(date +%Y%m%d-%H%M%S).log"
CUDA_VISIBLE_DEVICES=0 nohup bash start_training.sh norm-ablation \
  --fresh --data-dir data/processed/tinystories --device cuda \
  > "$LOG" 2>&1 < /dev/null &
echo $! > outputs/logs/norm-ablation.pid
echo "PID=$(cat outputs/logs/norm-ablation.pid) LOG=$LOG"
tail -f "$LOG"
```

Ctrl+C 只退出 tail，训练继续；确认正式训练有输出后可以断开 SSH。`nohup` 防止终端断联中止，不提供服务器重启后的自动恢复；当前入口没有断点续训。

默认四组：A=Adam；B=只对矩阵使用 Adam-S 步长；C=只增大 RMSNorm 步长；D=Adam-S。每组 seeds=42/43/44，共 12 次训练；每次 6104 步 × 8192 target tokens，共 50,003,968 token，总计 73,248 步、600,047,616 token。固定学习率，无额外搜索。预计按旧测量 23 秒/100 步计算约 4.7 小时纯训练；新服务器速度、逐步诊断和绘图会改变耗时，应以新机日志实测为准。

`--fresh` 不复用旧结果；它记录当前 Python/PyTorch/CUDA/GPU 信息，核对数据和 tokenizer 哈希、同 seed 四组初始化、首步损失与验证网格。不同机器不保证逐位复现旧轨迹，新机器内部四组配对才是这次比较基础。

新入口允许仅在 fresh 模式覆盖 `--steps`、`--seeds`、batch/accumulation、模型尺寸等；默认不要修改，以保持原实验预算。若显存意外不足，可以对所有四组统一使用 `--batch-size 4 --accumulation 8`，保留每次更新的 token 数，但这应记录为不同数值执行配置，不能宣称逐位等价。

## 6. 重连检查和结果

```bash
cd "$HOME/lcx/KDA-Hybrid-LM"
ps -p "$(cat outputs/logs/norm-ablation.pid)" -o pid,etime,stat,args
tail -n 30 "$(ls -t outputs/logs/norm-ablation-fresh-*.log | head -n 1)"
nvidia-smi
```

结果在 `outputs/metrics/norm-ablation-时间戳/`，含四组配对对照、所有步的权重/梯度/动量/实际更新统计、`*_updates.png` 和原有图。结束日志出现 `Figures:` 表明训练后的绘图也已完成。环境版本列表保存在 `.venv/server-environment.txt`。
