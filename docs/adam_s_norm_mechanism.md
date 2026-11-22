# Adam-S 的更新量记录与归一化增益机制

这份说明将严格恒等式、带条件的推导和待检验解释分开。不能由 `s=RMS(W0)` 单独证明 Adam-S 比 Adam 好，也不能由 shuffled 较差推出收益主要来自 Norm。当前工作假设是：**初始尺度差异使矩阵与归一化增益需要不同的更新系数；Adam-S 配合全局学习率调优，可能改善二者的相对步长分配。**

## 1. 记录的“步长”究竟是什么

令第 t 次 optimizer.step 前后权重为 W_(t-1)、W_t。Adam 的一阶、二阶矩作偏差修正后，定义

\[
 u_t=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon},\qquad
 a_{\ell,t}=\begin{cases}\eta_t&\text{Adam}\\\eta_t s_\ell&\text{Adam-S}\end{cases},\qquad
 \Delta W_t=-a_{\ell,t}u_t.
\]

epsilon 在分母内，除法逐元素进行；不能用 `||m|| / sqrt(||v||)` 替代这个向量的范数。普通无动量、无衰减 SGD 则是 `Delta W=-eta*g`；当前实验入口是 Adam 系列，并没有新增 SGD 实验。

日志每行对应一个命名参数张量，不存储每个坐标的完整更新向量。保存其 L2 和 RMS 大小足以绘制逐张量步长曲线，磁盘开销也远小于保存所有坐标。

| weights.csv 字段 | 含义 | 可用性 |
|---|---|---|
| `effective_lr` | a，已包含 Adam-S 的 s；不是实际步长 | 旧日志已有 |
| `adam_direction_norm/rms` | u 的 L2 / RMS，尚未乘 a | 旧日志已有 |
| `update_norm` | 实测 `||W_t-W_(t-1)||` | 旧日志已有 |
| `relative_update` | 实测更新 L2 / 更新前权重 L2 | 旧日志已有 |
| `update_rms` | 实测更新 L2 / sqrt(numel) | 新增；旧数据可还原 |
| `adam_step_norm/rms` | 公式 `a*u` 的 L2 / RMS | 新增；旧数据可用 a 与 direction 还原 |
| `weight_update_dot` | `<W_(t-1), W_t-W_(t-1)>` | 新增 |
| `weight_update_cosine` | 权重与实际更新的夹角余弦 | 新增 |

默认 `--trace-every 1` 每一步记录。梯度是该 optimizer step 中所有微批次平均、累计后的梯度；不是每个微批次分别记录。如果使用大于 1 的采样间隔，只能绘制已记录的点，不能补出未记录的中间步骤。step=0 的更新字段为 NaN；无梯度时 Adam 跳过该参数，实际及公式更新为零；权重范数或更新范数为零时夹角记 NaN。

公式值与实测值在精确运算下相等；FP32 舍入会有差别，极小更新甚至无法改变大权重。当前公式针对本项目无 weight decay、无 AMSGrad 的标准 Adam，不能直接当成未来任意优化器的公式。实测差分则反映所有实际参数变化。

新增每张量 `*_updates.png`，从上到下为：实际更新 L2、实际更新 RMS、乘完有效 LR 后的 Adam 公式更新 RMS、相对更新。跨不同尺寸张量比较优先用 RMS 或相对更新。旧 `*_optimizer.png` 中的 direction 不是乘完学习率后的步长。

重绘旧数据（PowerShell 单行命令）：

```powershell
.\.venv\Scripts\python.exe scripts/plot_comparison.py --runs outputs/metrics/server-results/compare-20261117-141000-525408 --optimizers adam adam_s --plot-kinds updates --output outputs/metrics/server-results/compare-20261117-141000-525408/figures_updates_adam_adam_s
```

`--plot-kinds` 可以选择 `weights optimizer updates`；默认三类都画，loss 总会绘制。旧 CSV 原地保持不变，RMS 等派生量在读图时计算。新夹角由向量直接计算；不从两个接近的权重范数相减恢复旧夹角，以免消去误差。

## 2. 架构无关的恒等式：初始相对更新

设一个张量有 n 个元素，s=RMS(W0)>0，故 `||W0||=s*sqrt(n)`。则

\[
 \frac{\|\Delta W_t^S\|}{\|W_0\|}
 =\frac{\eta_S s\|u_t^S\|}{s\sqrt n}
 =\eta_S\operatorname{RMS}(u_t^S).
\]

Adam 对应为 `eta_A*RMS(u_t^A)/s`。这些式子是各自轨迹上的严格代数关系，不假定两条轨迹的 u 相同。共同初值、数据、矩状态下的第一步，u 才相同。若比较当前权重的相对更新，还需除以 `r_t=||W_(t-1)||/||W0||`。

因此，Adam-S 消除了“相对初值的更新”中显式的 `1/s`。这不是性能定理；不同张量的 u、曲率和功能敏感度仍可能不同。

## 3. 为什么归一化增益可能是最大的变化来源

考虑带仿射增益的归一化层：

\[
 y=\gamma\odot N(x)+\beta.
\]

N 可以是 RMS 归一化，也可以是 LayerNorm 的减均值、除标准差操作。假设 gamma 初始化为全 1，因此 `s_gamma=1`；相邻矩阵 RMS 为 `sigma << 1`。带增益的 RMSNorm / LayerNorm 满足同一推导。无需假定六层、RoPE 或 SwiGLU。

令 `c=eta_S/eta_A`。在共同的参数与矩状态下，两种方法的更新系数比为

\[
 \frac{a^S_\gamma}{a^A_\gamma}=c,\qquad
 \frac{a^S_W}{a^A_W}=c\sigma.
\]

如果为了使代表性矩阵更新系数相当，选取 `eta_S*sigma≈eta_A`，则 `c≈1/sigma`。矩阵保持相近系数，而 Norm 增益系数放大约 `1/sigma` 倍。

这给出一个**条件化的重分配结论**：若全局 LR 主要受矩阵可接受步长限制，普通 Adam 可能让初始值为 1 的增益调整偏慢；Adam-S 的全局 LR 经补偿后，可以给增益更大的更新系数。若两者全局 LR 相同，Norm 系数完全相同，不能说 s=1 本身放大了 Norm 更新。

本项目已选系数 `eta_A=.001, eta_S=.03`，因此 Norm 比值为 30；矩阵比值约 .60、.66、1.08。这里最大的是**系数变化**，不是已经证实的损失贡献，也不是后续每一步实际更新量必为 30 倍。

标准 GPT-2 使用 LayerNorm，增益初始为 1；矩阵通常初始化标准差 .02，但残差投影另有深度缩放。故该候选机制并非 RMSNorm 专属，而且矩阵也不完全等尺度。若实际实验从预训练权重起步，必须用训练起点的实测 RMS，不能套用从头初始化的 .02 和 1。

来源：[GPT-2 v4.55.4 官方实现](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/gpt2/modeling_gpt2.py)、[LayerNorm 原论文](https://arxiv.org/abs/1607.06450)、[RMSNorm 原论文](https://arxiv.org/abs/1910.07467)。这些来源支持层定义与初始化，不证明本机制是 Adam-S 收益的主要来源。

## 4. 更大 Norm 步长何时能降低损失：一个条件命题

在同一检查点，固定本次矩阵更新和 Adam 方向 u_gamma，仅比较 Norm 更新系数 a。定义

\[
 f(a)=L(W+\Delta W,\gamma-a u_\gamma).
\]

设基准 a0 处 `b=-f'(a0)>0`，即继续沿该方向更新仍能降低损失；并假设区间 `[a0,a0+d]` 上 `f''(a)≤K`，其中 K>0。泰勒余项上界给出

\[
 f(a_0+d)-f(a_0)\le -bd+\frac K2d^2.
\]

所以

\[
 \boxed{0<d<2b/K\quad\Longrightarrow\quad f(a_0+d)<f(a_0).}
\]

如果已知该区间 Norm 参数子空间 Hessian 算子范数上界 L_gamma，可取 `K=L_gamma*||u_gamma||²`。这是关于实际损失的局部条件命题，允许任意 Transformer 结构，不要求损失全局二次，也不忽略当前 Adam 动量。但它固定当前方向，不能直接外推整段训练或验证困惑度。b 的符号、曲率和实际系数是否落在有效区间需要测量。

反例也很简单。只优化一个归一化增益，`L(gamma)=.5*(gamma-gamma*)²`，当前误差 e>0，Adam 第一更新方向 `u=e/(e+eps)>0`。采用系数 a 后损失 `.5*(e-a*u)²`。选 `a_A=e/u` 可一步到最优；若 `a_S>2e/u`，损失甚至比更新前更大。故“更大 Norm 步长总有利”不存在无条件证明。

## 5. 怎样检验“主要来自 Norm”，而非仅仅“Norm 可能有作用”

同一状态下，令 `c_l=a_l^S/eta_A`，`g_l` 为梯度。忽略二阶余项的局部展开是

\[
 L(\theta+\Delta^S)-L(\theta+\Delta^A)
 \approx-\eta_A\sum_\ell(c_\ell-1)\langle g_\ell,u_\ell\rangle
 =-G_N-G_M,
\]

其中 G_N 只对归一化增益求和，G_M 对矩阵等其余参数求和。只有当 `G_N>0`、`|G_M|` 相比 G_N 很小且高阶余项不足以抵消它时，才能在这个局部意义下称改善主要来自 Norm。较大的系数、较大的更新范数或较少的参数数量都不能代替这个证据。动量存在时 `<g,u>` 甚至可能为负。

后续对照分两层：

1. 已实现 A/B/C/D 四组训练，矩阵分配与 Norm 系数分别切换，初值、数据、预算配对。看只改 Norm 是否复现 Adam-S 的早期轨迹，恢复小 Norm 系数是否消除效果；同时报告矩阵贡献及交互，不只比较最终 loss。
2. 建议新增、尚未实现：在早期/中期的**同一个**参数和优化器检查点，用同一批次构造四个候选更新，仅作一次更新，另用固定探测批次比较损失。额外检查 Norm 系数附近的多个 a，测量 f(a) 是否处于下降区间。每次试探都恢复相同参数、矩、RNG；不能用两条已分叉轨迹的 u 来声称隔离了系数效果。记录训练批次与探测批次结果，不能用测试集选择 a。

要解释更一般架构，至少在带 LayerNorm 的 GPT-2 风格模型上重复同样消融，明确 bias 的缩放策略、残差初始化、从头训练/微调、权重衰减以及归一化参数是否被优化器排除。当前 B/C 的模块识别只针对本项目 RMSNorm，不能把它当成已支持任意 LayerNorm 模型。参数化为 `1+gamma` 且 gamma 零初始化、无仿射 Norm、冻结增益，都不满足 s_gamma=1 的前提；零初始化的 s 会引出完全不同的行为。

## 6. 权重范数变化与梯度：不要跳过方向

每一步严格有

\[
 \|W_t\|^2-\|W_{t-1}\|^2
 =2\langle W_{t-1},\Delta W_t\rangle+\|\Delta W_t\|^2.
\]

新增 dot / cosine 可区分向内径向更新与较大的切向移动。范数平台不代表参数停止变化。

再看一个归一化后线性投影 `h=W(gamma⊙z)`，其中 `z=N(x)`，上游梯度记为 delta：

\[
 \nabla_W L=\delta(\gamma\odot z)^T,\qquad
 \nabla_\gamma L=(W^T\delta)\odot z.
\]

对单个样本/位置，`||grad_W L||_F=||delta||*||gamma⊙z||`。这说明增益可以影响相邻矩阵梯度，但训练中 delta、z 也会变，批次求和还会发生抵消，不能直接推出 gamma 范数减小就使所有梯度单调减小。沿层检查权重、梯度、矩和实际更新，是验证这条链的必要步骤。

目前可写入结论的是：**Adam-S 提供了一种由初始参数尺度决定的相对步长重分配；当归一化增益的原步长偏小且放大后仍在有效下降区间内，这种分配可改善其局部优化。它是否主导论文中最终困惑度的改善，仍需要原架构、原训练设置的消融证据。**
