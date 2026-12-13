# Triton 递推前向内核

更新：2026-12-14。已实现 DeltaNet、GatedDeltaNet、KDA 的 Triton 递推前向，以及显式 Mixer 后端选择。当前是推理前向实现，不是分块训练内核，也没有自定义反向。默认 PyTorch 路径和模型前向接口保持不变。

## 文件与计算

- kernels/triton/_recurrent.py：共用递推内核与输入布局整理。
- delta_net.py、gated_delta_net.py、kda.py：三种更新规则的入口，导入时不要求安装 Triton。
- tests/unit/test_triton.py：可选依赖导入测试，GPU 输出/状态/缓存/低精度/训练拒绝测试。
- bench/bench_kernels.py：完整 Mixer 前向对比，包含投影、布局复制和状态输出，不是训练或纯核心内核基准。

输入 q/k/v 为 [B,H,T,D]，beta 为 [B,H,T,1]；GDN 的 alpha 为 [B,H,T,1]，KDA 为 [B,H,T,D]。归一化和 sigmoid 在 Mixer 内完成，内核接收处理后的 Q/K 与门值。状态 [B,H,D,D] 行为 value、列为 key。输出和最终状态均为 FP32，Mixer 再转换并应用输出投影。初始状态不会被原地修改。

一个 Triton program 负责一个 batch/head 中最多 16 个 value 行，保留这些行的全部 key 列；不同 value 行可独立更新。时间维仍递推，单次启动中依次完成衰减、预测、误差修正、读取输出。key 维补齐到 2 的幂并用 mask 限定合法位置。KDA 逐列衰减，GDN 整体衰减，DeltaNet 跳过衰减。默认关闭乘加融合，以减少相对参考实现的舍入差异，但并行归约顺序仍可能不同。

这个组织减少了 Python 时间循环和反复启动小算子的开销，但布局复制、寄存器压力和低并行度可能抵消收益。没有实测前不宣称加速；长序列训练仍需分块并行算法。

## 环境与调用

在支持 Triton 的 Linux CUDA GPU 环境中，先使用项目 Linux 安装流程，再安装可选依赖：

```bash
.venv/bin/python -m pip install -e '.[triton]'
.venv/bin/python -m pytest tests/unit/test_triton.py -q -rs
```

该命令会执行 28 个 GPU 测试用例（不支持 BF16 的设备会跳过对应项），另有一个无需 GPU 的导入测试。GPU 和 Triton 缺失时测试会跳过，跳过不代表内核正确性已经验证。版本需与服务器 PyTorch、驱动和 GPU 兼容，不要把本机 CPU 环境当作 GPU 验收环境。

```python
import torch
from kda_hybrid_lm.mixers import KDA

mixer = KDA(128, 4).cuda().eval()
mixer.backend = "triton"  # 默认是 "torch"；此开关仅适用于 DeltaNet/GDN/KDA。
x = torch.randn(2, 16, 128, device="cuda")
with torch.inference_mode():
    y, state = mixer(x, use_cache=True)
    next_y, state = mixer(x[:, :1], state=state, use_cache=True)
```

完整 HybridLM 可逐层为上述三种 Mixer 设置 backend；SoftmaxAttention 与 LinearAttention 不切换。开关不是可学习参数，不写入 state_dict，加载权重后需重新设置。需要训练或求梯度时使用 torch 后端。Triton 入口主动拒绝带梯度的调用，避免输出脱离计算图而造成错误训练；仅调用 eval() 不会关闭梯度。

## 性能测量

```bash
.venv/bin/python bench/bench_kernels.py --mixer kda --length 256 --head-dim 64 --output outputs/benchmarks/kda-256.json
.venv/bin/python bench/bench_kernels.py --mixer gdn --length 1 --dtype bfloat16
```

基准先检查输出和最终状态，再使用 triton.testing.do_bench 预热和计时，排除首次 JIT 编译。记录硬件、软件版本、dtype 和形状；length=1 测的是零初始状态的单步，不是完整带历史的端到端 decode。GPU 内存、训练反向、FLA 对拍及分块吞吐仍需单独建设。

## 本次验证边界

开发机为 Windows + CPU PyTorch，没有 CUDA GPU 和 Triton。因此本机可以验证原有 PyTorch 路径、可选导入与 Python 语法；不能编译或执行这些 GPU 内核。提交了待服务器执行的数值测试和基准脚本，尚无 GPU 实测速度、BF16 误差或参考库对拍结果。

参考：[向量加法与启动网格](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)、[Triton 调试](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)。
