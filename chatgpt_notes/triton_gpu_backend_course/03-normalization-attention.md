# 基础 3. RMSNorm、Online Softmax 与 Attention

代码：[RMSNorm](examples/rmsnorm.py)、[Online Softmax](examples/online-softmax.py)、[Attention](examples/attention.py)。

## 1. RMSNorm：复用 reduction 与 fusion

```text
r = rsqrt(sum(x²) / N + epsilon)
y = x * r * weight
```

重点：

- 通常用 FP32 完成平方、归约和归一化。
- 分母是有效列数 N，不是 padding 后的 BLOCK_SIZE。
- mask 部分的 x 使用 0，使平方和不变。
- 与 LayerNorm 不同：RMSNorm 不减均值。
- 一行一个 program 时，跨 wave 通信发生在 CTA 内，不是 CTA 之间。

本课示例是连续二维输入、连续一维 weight 的教学实现，不是任意 stride / dtype 的通用算子。

## 2. Online Softmax：每块重新校准统计量

为了不一次保存一整行，处理第 t 块时维护：

- m：已处理元素的最大值；
- l：以当前 m 为基准的指数和。

新块 x 到来：

```text
m_new = max(m, max(x))
alpha = exp(m - m_new)
p = exp(x - m_new)
l_new = alpha * l + sum(p)
```

`alpha` 把旧的和转换到新的指数基准，**不是每块各自 softmax 后简单拼接**。

初始化 `m=-∞, l=0`。对含有限有效值的首块，旧项贡献为 0。全 masked / 全 -∞ 块需防止 `-∞ - -∞` 造成 NaN。

独立 softmax 还要输出每个位置的最终概率：本课实现第一遍求全局 m/l，第二遍读 x 并输出。它不等于“只读一次输入就写完所有最终概率”。

## 3. FlashAttention 的核心递推

目标：

```text
O = softmax(Q Kᵀ / sqrt(D)) V
```

按 Q 行块、K/V 列块推进，不在 HBM 中物化完整 N×N score/probability 矩阵。

对每个 Q 行维护 m、l 和未归一化输出 acc：

```text
S = Q_block @ K_blockᵀ / sqrt(D)
m_new = max(m, rowmax(S))
alpha = exp(m - m_new)
P = exp(S - m_new)
l_new = alpha * l + rowsum(P)
acc_new = alpha[:, None] * acc + P @ V_block
```

最后 `O = acc / l[:, None]`。

“每步校准”的对象既包括分母 l，也包括累积输出 acc。只校准 l 而不校准 acc 会错。

因果 mask：有效位置满足 key_index ≤ query_index；还要叠加序列尾部 mask。不能把 block 编号直接当作元素位置。

## 4. 为什么这是芯片后端的好综合测试？

一个 kernel 同时包含：

- 两次矩阵乘法的不同 operand / accumulator layout；
- max/sum reduction、exp 与数值稳定性；
- LDS staging、layout conversion、同步；
- 长生命周期 accumulator 导致的寄存器压力；
- tile 大小、pipeline 与 occupancy 的取舍。

因此它能暴露“普通 GEMM 正确，但组合后的 layout/资源/同步出问题”的情况。

## 5. 本课实现的范围

教学 Attention 是 FP16、单 head、二维连续输入，D=64；causal 分支要求匹配的 query/key 序列长度。P 在矩阵乘前转换为 FP16，和全 FP32 参考存在精度差异。

不包含完整生产版的 batch、多 head/GQA、任意 D、backward、dropout、paged KV 等功能；也不能仅凭使用了 online recurrence 就宣称已达到生产 FlashAttention 性能。

增大 BLOCK_N 可能减少循环与固定开销，但增大寄存器和矩阵片段。静态 MMAC/LDS 指令更多的版本，也可能更快。见[实验记录](91-experiments.md)。

### 自检

能手算两块输入的 m/l 更新，并解释旧 acc 为什么必须乘 alpha；能指出该实验中数据类型转换与 mask 的位置。

