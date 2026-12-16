# 第一课：从 Attention 到分块 Online Softmax

本课目标：解释为何无需把完整 score/probability 矩阵写入显存，并将数学状态对应到 FlashAttention-DAS 源码。先限定为单 batch、单 head、无 dropout、无额外 bias 的前向。多 head 可以先理解为多份独立计算。

## 1. 普通 Attention 做了什么

设 Q 为 Nq×d，K 为 Nk×d，V 为 Nk×dv：

$$S=QK^T/\sqrt d,\qquad P=\operatorname{softmax}_{row}(S),\qquad O=PV.$$

对一个 query 行，令已经缩放的分数为 s_j，则：

$$o=\frac{\sum_j e^{s_j}v_j}{\sum_j e^{s_j}}.$$

这说明我们最终需要的是一个加权和以及它的分母，不需要长期保存每一个权重。

直接分开实现 QK、softmax、PV 时，常会物化 Nq×Nk 的 S/P 中间矩阵。例如 Nq=Nk=8192，单个 FP16/BF16 矩阵占 128 MiB；32 个 head 对应 4 GiB。这只是一个中间矩阵的体积，不是整个算子的峰值内存或流量；是否复用存储、采用何种精度都会影响实际值。

分块实现保持一个 Q tile，循环处理 K/V tile，在片上生成小块分数并立即用于更新输出。普通 dense attention 的主要矩阵乘法运算量仍随 Nq×Nk 增长，优化重点是中间结果的存储和数据移动。

```mermaid
flowchart LR
    Q[当前 Q tile] --> S[当前 score tile]
    K[当前 K tile] --> S
    S --> E[更新最大值并求指数]
    E --> U[更新 m / l / u]
    V[当前 V tile] --> U
    U --> N{还有 K/V tile?}
    N -->|有| K
    N -->|无| O[归一化 O = u / l]
```

图示描述逻辑流程；实际 kernel 中 Q、K、V、累加器如何分配到寄存器和 LDS，取决于 traits 与流水线实现。

## 2. 分块的难点：每块不能各自归一化后直接相加

每个 K/V 块只看到部分分数，无法独立知道最终 softmax 分母。对每块单独计算 softmax，再把输出相加或平均，一般都不等于全局结果。

而且直接累加 exp(s) 可能溢出。因此我们对已处理的 key 集合维护三个状态：

$$m=\max_j s_j,\qquad l=\sum_j e^{s_j-m},\qquad u=\sum_j e^{s_j-m}v_j.$$

其中 m 和 l 是标量，u 是 dv 维向量。处理完所有块后，输出为 u/l。

共同减去 m 不改变比值，因为分子、分母都乘了同一个因子 exp(-m)。

## 3. 读入新块时怎样更新

设旧状态为 m、l、u，新块分数为 s_t，对应 V_t。先计算：

$$m'=\max(m,\max s_t),\qquad \alpha=e^{m-m'},\qquad p_t=e^{s_t-m'}.$$

再更新：

$$l'=\alpha l+\sum p_t,\qquad u'=\alpha u+p_tV_t.$$

最关键的是 alpha。以前的统计量以 m 为基准，现在改用 m'，旧贡献必须乘 exp(m-m')：

$$e^{s-m'}=e^{s-m}e^{m-m'}.$$

所以 l 和 u 必须一起重缩放。只缩放分母或只缩放输出累加器都会破坏结果。

在有限实数分数的前提下，m'≥m，因此 0≤alpha≤1。如果最大值没有增加，alpha=1。初始化使用 m=-∞、l=0、u=0；第一块有有效分数时，alpha=0。

对于一个 Q tile，上述 m、l、u 按行分别维护；不是整块 Q 共用一个最大值。

## 4. 两个块的手算例子

已缩放分数取 [0, ln 2, ln 4, ln 8]，对应标量 V=[10,20,30,40]，每块两个 key。

| 步骤 | m | 新块指数权重（减去当前 m 后） | alpha | l | u |
| --- | --- | --- | --- | --- | --- |
| 第一块 | ln 2 | [1/2,1] | 0 | 1.5 | 25 |
| 第二块 | ln 8 | [1/2,1] | 1/4 | 1.875 | 61.25 |

第二块的计算为：

```text
l = 1.5 × 1/4 + 1/2 + 1 = 1.875
u = 25 × 1/4 + 30 × 1/2 + 40 = 61.25
O = 61.25 / 1.875 = 32.6666666667
```

一次性计算的权重比例是 1:2:4:8，因此 O=(10+40+120+320)/15，结果一致。示例程序打印这两个中间状态。

## 5. 对照本仓库源码

以下链接固定在阅读提交 `ab3976747404444a6facb2b74c354a9ffbe04475`。

先看 [Softmax 状态声明](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/softmax.h#L513)。随后阅读 [softmax_rescale_o](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/softmax.h#L687) 的一般 online 分支，暂时跳过 FixedShiftGuard、特殊调度和跳过重缩放的优化分支。

| 数学含义 | 源码名称或动作 |
| --- | --- |
| 最大值 m | `row_max`，但代码通常保存缩放前分数的最大值 |
| 指数和 l | `row_sum`，可能仍分散在各线程，最终还要归约 |
| 未归一化加权和 u | `acc_o`，作为参数传入，不是 Softmax 的成员 |
| 保存旧最大值 | `scores_max_prev` |
| 更新最大值 | `reduce_max` |
| 重缩放系数 alpha | `scores_scale` |
| 重缩放旧分母 | `row_sum(mi) *= scores_scale` |
| 重缩放旧加权和 | 对 `acc_o_rowcol` 的元素乘 `scores_scale` |
| 当前块指数权重 | `scale_apply_exp2` 等路径更新 `acc_s` |
| 累加当前块分母 | `reduce_sum` 等路径 |
| 当前块权重乘 V | 调用方中的 `gemm_rs` |
| 最终除以 l | `normalize_softmax_lse` |

接着看 [调用方](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/flash_fwd_kernel.h#L679)：先 softmax/rescale，再将当前块指数权重转换为矩阵计算使用的类型，最后用 `gemm_rs` 累加 P_tile×V_tile。

注意这里用于 PV 的 P_tile 尚未除以全局分母。最终统一归一化，可在 [normalize_softmax_lse](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/softmax.h#L1068) 看到。LSE 对应缩放后分数的 log-sum-exp，即 m+log(l)。

源码采用 exp2，利用 exp(x)=2^(x·log2(e))。普通缩放路径在 C++ 入口把 `scale_softmax_log2` 设置成 `softmax_scale * M_LOG2E`，所以代码中先对未缩放分数求最大值，再把最大值差乘该系数，与本课对已缩放分数推导的结果对应（这里假设通常的正 softmax_scale）。

这些位置用于建立通用数学与源码的对应关系，不代表 BF16 D128 的所有输入都会执行这里展示的函数。实际 kernel 分派是下一课的内容。FixedShiftGuard 等特化也不能一概解释成“每块都更新在线最大值”。

## 6. 与 DCU 适配的连接

同一个重缩放公式，在这里有不同实现：例如非 gfx928 分支用 `__builtin_hcu_pk_mul_f32` 一次处理两个 float，另一分支逐元素相乘；指数使用 `__builtin_amdgcn_exp2f`。数学状态不变，但数据怎样分给 lane、怎样组织指令会随硬件改变。

后续将沿着“公式 → 寄存器中的数据 → 线程协作 → 指令”逐层学习。这个阶段先记住 m/l/u 的语义，不急于展开所有模板布局。

## 7. 示例与边界条件

运行：

```bash
python3 examples/online_attention.py
```

程序使用 Python float（通常为双精度），包含普通 attention 与分块 attention 两份实现。检查多个 tile 大小、反向遍历 K/V 块、方阵和非方阵的 bottom-right causal mask、极端 logits，以及全 mask 行。

2026-12-16 在 CPU 上执行上述命令：56 组对比全部通过，输出最大绝对误差为 `4.441e-16`；手算案例输出 `32.6666666667`。这些误差属于参考实现的双精度计算，不能作为 BF16/FP8 kernel 的误差阈值。

全 mask 行需要特殊处理，避免计算 -∞-(-∞)。示例明确约定该行 O=0、LSE=-∞。这是教学参考实现的约定，不能据此断言所有库入口都使用相同 LSE 哨兵值；本仓库部分 normalize 路径按 Split 模式使用不同哨兵值。

数学等价也不等于 BF16/FP16/FP8 下逐 bit 一致。代码中指数权重的类型转换和浮点累加顺序都会带来差异。示例没有运行生产 GPU kernel，不能证明某个 kernel 的正确性或性能。

## 8. 复习题

1. 为什么每块单独 softmax 后不能直接相加？
2. 为什么最大值变化时，l 和 u 必须乘同一个 alpha？
3. 如果新块最大值小于旧 m，alpha 是多少？
4. 分块后，哪些 Nq×Nk 中间矩阵不用完整写回显存？主要矩阵乘法运算量是否消失？
5. `softmax_rescale_o` 为什么没有完成新块 P_tile×V_tile 的累加？

<details>
<summary>参考答案（先自己回答）</summary>

1. 每块的归一化分母不同，局部概率没有反映各块相对的总权重。
2. 它们都以旧最大值作为指数平移基准；改变基准必须同时转换分子和分母。
3. alpha=1，旧统计量无需重缩放。
4. 常规融合前向不需要物化完整 S/P；dense QK 和 PV 的主要乘加仍然存在。调试输出完整概率等特殊模式另论。
5. 该函数准备指数权重、分母和旧输出的缩放；调用方随后通过矩阵乘法累加本块权重乘 V。

</details>
