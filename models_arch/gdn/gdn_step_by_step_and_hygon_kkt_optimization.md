# 从零理解 Gated DeltaNet：原理、Chunk 并行与海光 DCU KKT 优化

Gated DeltaNet（GDN）可以看成一种带遗忘机制的在线关联记忆。它不像普通 Attention 那样保存每个历史 token 的 K/V，而是把历史信息压缩进固定大小的状态矩阵，并在每个新 token 到来时对状态进行读取和修正。

本文按照以下顺序展开：

1. 先理解 GDN 保存了什么状态；
2. 再理解 Q、K、V、门控和单 token 更新；
3. 然后解释 Prefill 为什么需要 chunk 并行；
4. 推导 KKT、W/U 和并行状态更新公式；
5. 最后分析 SGLang 与 KsanaLLM 在海光 DCU 上的实现，以及小规模 KKT 求解的专项优化。

---

## 1. GDN 解决什么问题

普通自回归 Attention 会保存历史 token 的 KV Cache：

```text
token 0: K0, V0
token 1: K1, V1
token 2: K2, V2
...
```

序列越长，需要保存的 K/V 越多。GDN 采用另一种思路：把历史 token 压缩进固定大小的 `recurrent_state`。

```text
历史 token
    ↓ 持续更新
固定大小的 recurrent_state
```

因此，GDN 的状态大小不随上下文长度线性增长。代价是它保存的是压缩后的关联记忆，而不是可以逐 token 精确回看的 KV Cache。

---

## 2. recurrent_state 是什么

在 KsanaLLM 的实现中，完整状态池的逻辑 shape 是：

```text
[num_state_slots, value_heads, value_dim, key_dim]
```

例如：

```text
num_state_slots = 64
value_heads     = 32
value_dim       = 128
key_dim         = 128
```

则：

```text
recurrent_state.shape = [64, 32, 128, 128]
```

四个维度分别表示：

- `num_state_slots`：状态池可容纳的请求槽位；
- `value_heads`：每个请求的 value/output head 数；
- `value_dim`：每个 head 输出内容的维度；
- `key_dim`：每个 head 的地址空间维度。

一个正在生成的请求会获得一个 slot。例如请求被分配到 `slot_id=5`：

```text
recurrent_state[5]       → 该请求全部 GDN head 的历史状态
recurrent_state[5, 3]    → 该请求第 3 个 value head 的状态矩阵
```

单个 head 的状态是：

$$
S\in\mathbb{R}^{V\times K}
$$

它表示一张从 key 特征空间到 value 特征空间的关联记忆：

$$
S k \rightarrow v
$$

其中每个元素 `S[i,j]` 可以理解为：key 的第 `j` 个特征与 value 的第 `i` 个特征之间的关联强度。

### 2.1 为什么按 value head 保存状态

K 也有 head，但 key head 数与 value head 数可以不同。例如：

```text
key_heads   = 16
value_heads = 32
```

这时一个 key head 服务两个 value heads：

```text
K head 0 → V head 0、V head 1
K head 1 → V head 2、V head 3
...
```

两个 value heads 可以共享相同的地址空间 K，但需要保存不同的输出内容，因此各自维护一张 `[value_dim, key_dim]` 状态矩阵。状态第一维自然是 `value_heads`。

### 2.2 为什么不是分别保存 K 和 V

GDN 保存的不是独立的 K 集合和 V 集合，而是二者之间的关联。一次写入采用外积：

$$
\Delta v\,k^\top
$$

shape 为：

```text
[value_dim, 1] × [1, key_dim]
              ↓
     [value_dim, key_dim]
```

因此状态矩阵把“地址 K”和“内容 V”结合成了一张映射，而不是两个相互独立的缓存。

---

## 3. GDN 的输入投影

设当前输入为：

```text
hidden_states: [T, hidden_size]
```

Qwen3.5/3.6 GDN 通过投影得到：

```text
Q、K、V、Z、b、a
```

海光 DCU 路径将投影合并为：

```text
in_proj_qkvz(hidden) → [Q | K | V | Z]
in_proj_ba(hidden)   → [b | a]
```

其中：

```text
Q: [T, key_heads,   key_dim]
K: [T, key_heads,   key_dim]
V: [T, value_heads, value_dim]
Z: [T, value_heads, value_dim]
b: [T, value_heads]
a: [T, value_heads]
```

`a` 和 `b` 都来自当前 token 的 hidden state，但用途不同：

- `a` 控制当前 token 的遗忘速度；
- `b` 控制当前 token 的写入强度。

---

## 4. 短期状态：causal Conv1D

投影后的 Q/K/V 不会立即进入 Delta Rule，而是先经过 depthwise causal Conv1D 和激活：

```text
[Q, K, V] → causal Conv1D + SiLU → [Q', K', V']
```

如果卷积宽度是 4，则当前 token 会融合当前值和前 3 个 token 的局部信息。对应卷积状态大致为：

```text
conv_state:
[num_state_slots, qkv_dim, conv_width - 1]
```

GDN 因而有两类状态：

| 状态 | 作用 |
|---|---|
| `conv_state` | 保存最近几个 token，建模短期局部模式 |
| `recurrent_state` | 压缩整个历史，承担长期关联记忆 |

只有 Q/K/V 经过 causal Conv1D；Z、a、b 不经过这条卷积分支。

---

## 5. Q、K、V 分别做什么

先看一个 value head：

```text
S: [value_dim, key_dim]
K: [key_dim]
V: [value_dim]
Q: [key_dim]
```

可以用以下直觉理解：

- K 是写入地址；
- V 是希望保存在该地址上的内容；
- Q 是读取地址；
- S 是从地址到内容的关联记忆。

写入建立 `K → V` 的关联，读取执行：

$$
o=S q
$$

如果 Q 与某些历史 K 的方向相似，就更容易读出这些 K 所关联的 V 内容。

### 5.1 Q/K L2 归一化

卷积后的 Q 和 K 会进行 L2 归一化：

$$
q\leftarrow\frac{q}{\lVert q\rVert_2},\qquad
k\leftarrow\frac{k}{\lVert k\rVert_2}
$$

这样做有两个作用：

1. 点积主要表达方向相似度，不被向量模长支配；
2. Delta 更新的尺度更加稳定。

例如忽略遗忘并令 `beta=1`：

$$
S_{new}=S+(v-Sk)k^\top
$$

用相同的 k 查询：

$$
S_{new}k=Sk+(v-Sk)(k^\top k)
$$

归一化后 `kᵀk=1`，因此：

$$
S_{new}k=v
$$

即一次完整写入后，用同一地址查询可以得到目标 V。

---

## 6. 两个门：遗忘多少、写入多少

### 6.1 遗忘门

GDN 计算：

$$
g_t=-\exp(A_{log})\operatorname{softplus}(a_t+dt_{bias})
$$

真正乘在状态上的保留系数是：

$$
\alpha_t=\exp(g_t)
$$

因为 `g_t≤0`：

$$
0<\alpha_t\le 1
$$

因此：

```text
alpha 接近 1 → 旧记忆保留较多
alpha 接近 0 → 旧记忆快速衰减
```

三个参数的来源是：

| 参数 | 来源 | 含义 |
|---|---|---|
| `A_log` | 每层、每个 value head 的训练权重 | head 的基础记忆时间尺度 |
| `dt_bias` | 每层、每个 value head 的训练权重 | 遗忘步长的固定偏置 |
| `a_t` | 当前 token hidden state 的投影 | 当前 token 动态选择的遗忘速度 |

`A_log` 采用 FP32、log-space 参数化，实际使用：

$$
A=\exp(A_{log})>0
$$

这样既保证衰减系数的符号约束，也能稳定表达不同时间尺度。

遗忘门不会直接读取 recurrent state。它主要由当前 token 和训练参数决定。但当前 hidden state 通常已经包含前面网络层编码的上下文，所以仍可能间接包含历史信息。

### 6.2 写入门

写入强度为：

$$
\beta_t=\operatorname{sigmoid}(b_t)
$$

因此：

$$
0<\beta_t<1
$$

`b_t` 同样由当前 token 的 hidden state 投影得到。其含义类似在线更新的学习率：

```text
beta 接近 0 → 当前 token 几乎不写入状态
beta 接近 1 → 强力修正状态
```

---

## 7. 单 token 的完整状态更新

处理 token `t` 时分为四步。

### 7.1 衰减旧状态

$$
\bar S_t=\alpha_tS_{t-1}=\exp(g_t)S_{t-1}
$$

### 7.2 用旧记忆预测当前 V

$$
\hat v_t=\bar S_tk_t
$$

这表示：根据历史记忆，在当前 K 地址上已经能预测出什么内容。

### 7.3 计算预测误差

$$
\Delta v_t=\beta_t(v_t-\hat v_t)
$$

GDN 不会无条件重复写入 V，只修正历史记忆尚未准确表示的部分。

### 7.4 写回状态

$$
S_t=\bar S_t+\Delta v_tk_t^\top
$$

合并后得到：

$$
\boxed{
S_t=
\exp(g_t)S_{t-1}
+
\beta_t\left(v_t-\exp(g_t)S_{t-1}k_t\right)k_t^\top
}
$$

参考实现对应：

```cpp
state *= exp(g);
predicted = state @ k;
delta = beta * (v - predicted);
state += delta[:, None] * k[None, :];
```

这个过程可以概括为：

```text
先忘掉一部分旧记忆
→ 检查旧记忆已经知道什么
→ 只写入预测错误的部分
```

---

## 8. 用 Q 读取，并用 Z 控制输出

更新完状态后，用 Q 读取：

$$
o_t=\frac{S_tq_t}{\sqrt{K}}
$$

一个 head 的 shape 为：

```text
[value_dim, key_dim] @ [key_dim]
                  ↓
             [value_dim]
```

读取结果随后执行 gated RMSNorm：

$$
y_t=
\operatorname{RMSNorm}(o_t)
\odot W_{norm}
\odot\operatorname{SiLU}(z_t)
$$

Z 同样来自当前 hidden state 的输入投影。可以这样区分：

```text
Q：决定从记忆中读取什么
Z：决定读取结果的哪些通道适合向后输出
```

`SiLU(Z)` 不是严格位于 `[0,1]` 的概率门，因此除了抑制，也可以放大或轻微反向部分通道。最后将所有 value heads 合并，通过 `out_proj` 投影回模型 hidden size。

---

## 9. Prefill 与 Decode

### 9.1 Decode

Decode 通常每个请求每次处理一个新 token：

```text
读取请求对应的 conv_state 和 recurrent_state
→ 更新 causal convolution
→ 计算 g 和 beta
→ 更新 recurrent_state
→ 用 Q 读取
→ gated RMSNorm + out_proj
→ 将状态写回原 slot
```

这条路径天然适合递推，因为每个请求只新增一个 token。

### 9.2 Prefill

Prefill 一次需要处理完整 prompt。如果完全按单 token 公式执行：

```text
S0 → token 0 → S1 → token 1 → ... → token T-1 → ST
```

状态存在长串行依赖，无法充分利用 GPU/DCU 的矩阵计算能力。因此 GDN 把序列划分成固定大小的 chunk，当前实现通常使用：

```text
chunk_size = 64
```

优化目标不是近似或删除 token 依赖，而是把 chunk 内依赖改写成一个小规模下三角线性方程，再用矩阵乘法和分块求解并行计算。

---

## 10. 从逐 token 递推推导 chunk 并行

下面只考虑一个 head。令 chunk 开始前状态为：

$$
H_0\in\mathbb{R}^{V\times K}
$$

token `i` 的递推是：

$$
\bar H_i=\alpha_iH_{i-1}
$$

$$
\delta_i=\beta_i(v_i-\bar H_ik_i)
$$

$$
H_i=\bar H_i+\delta_ik_i^\top
$$

定义 chunk 内累计 gate：

$$
G_i=\sum_{t=0}^{i}g_t
$$

将 `i` 之前的状态更新全部展开：

$$
\bar H_i=
e^{G_i}H_0+
\sum_{j<i}e^{G_i-G_j}\delta_jk_j^\top
$$

代入 `delta_i`：

$$
\delta_i+
\sum_{j<i}
\beta_i e^{G_i-G_j}(k_i^\top k_j)\delta_j
=
\beta_i v_i-\beta_i e^{G_i}H_0k_i
$$

定义严格下三角矩阵：

$$
L_{ij}=
\begin{cases}
\beta_i e^{G_i-G_j}(k_i^\top k_j),&i>j\\
0,&i\le j
\end{cases}
$$

将一个 chunk 的所有修正量堆成：

```text
Delta: [64, value_dim]
```

得到：

$$
(I+L)\Delta=
\beta V-(\beta e^G K)H_0^\top
$$

令：

$$
R=(I+L)^{-1}
$$

则：

$$
\Delta=
R(\beta V)-R(\beta e^GK)H_0^\top
$$

定义：

$$
U=R(\beta V)
$$

$$
W=R(\beta e^GK)
$$

最终：

$$
\boxed{\Delta=U-WH_0^\top}
$$

这就是 W/U 的来源：

- U 是经过 chunk 内依赖修正后的有效目标 V；
- W 是经过 beta、gate 和 chunk 内依赖修正后的有效写入地址；
- `U-WH₀ᵀ` 是整个 chunk 所有 token 真正需要补写的 value 修正量。

得到 Delta 后，chunk 末尾状态为：

$$
H_{end}=
e^{G_{last}}H_0+
\sum_i e^{G_{last}-G_i}\delta_i k_i^\top
$$

矩阵 shape 可以理解为：

```text
Delta^T: [V, 64]
K:       [64, K]

Delta^T @ K → [V, K]
```

最终 `[V,K]` 结果写回 persistent `recurrent_state`。

因此，chunk 并行并没有消除依赖，而是把依赖集中编码进下三角矩阵 L，再一次性求出所有 token 的 Delta 修正量。

---

## 11. KKT 到底是什么

这里代码中的 `KKT` 指由 `K @ K^T` 得到的 token-token Gram 矩阵，不是优化理论中的 Karush–Kuhn–Tucker 条件。

假设一个 chunk 的 K 为：

```text
K_chunk: [64, key_dim]
```

首先计算：

$$
K_{chunk}K_{chunk}^\top
$$

得到 `64×64` 的 token 两两相似度矩阵：

$$
(KK^\top)_{ij}=k_i^\top k_j
$$

原始 `KKᵀ` 是对称稠密矩阵。GDN 再执行：

1. 乘 row-wise `beta_i`；
2. 乘累计遗忘因子 `exp(G_i-G_j)`；
3. 使用 causal mask 仅保留 `i>j`。

于是得到前一节中的严格下三角矩阵 L：

$$
L_{ij}=
\beta_i(k_i^\top k_j)e^{G_i-G_j},\quad i>j
$$

最后加单位矩阵：

$$
M=I+L
$$

M 是单位下三角矩阵，因此总是可逆。GDN 的“小规模 KKT 求解”实际求的是：

$$
R=M^{-1}=(I+L)^{-1}
$$

### 11.1 一个 4-token 示例

假设：

$$
K=
\begin{bmatrix}
1&0\\
1&1\\
0&1\\
1&-1
\end{bmatrix}
$$

则：

$$
KK^\top=
\begin{bmatrix}
1&1&0&1\\
1&2&1&0\\
0&1&1&-1\\
1&0&-1&2
\end{bmatrix}
$$

为了简化，令 `beta=0.5`、`G=0`，应用严格因果 mask：

$$
L=
\begin{bmatrix}
0&0&0&0\\
0.5&0&0&0\\
0&0.5&0&0\\
0.5&0&-0.5&0
\end{bmatrix}
$$

加单位矩阵：

$$
M=I+L=
\begin{bmatrix}
1&0&0&0\\
0.5&1&0&0\\
0&0.5&1&0\\
0.5&0&-0.5&1
\end{bmatrix}
$$

这就是需要进行下三角求逆的矩阵。

---

## 12. 通用下三角求逆与 GDN 的分块优化

分块方法并不是 KKT 专属，而是通用于对角块可逆的块下三角矩阵。

例如：

$$
M=
\begin{bmatrix}
B_0&0\\
C&B_1
\end{bmatrix}
$$

令：

$$
D_0=B_0^{-1},\qquad D_1=B_1^{-1}
$$

则：

$$
M^{-1}=
\begin{bmatrix}
D_0&0\\
-D_1CD_0&D_1
\end{bmatrix}
$$

两个对角块可以独立求逆，跨块区域使用矩阵乘法恢复。

这个方法适用于：

- 一般下三角矩阵；
- 块下三角矩阵；
- 对角块可逆的单位下三角矩阵。

对普通对角矩阵，直接逐元素取倒数更简单；对一般稠密矩阵，由于上三角块不为零，不能直接使用该递推，需要 LU、QR 等通用分解。

---

## 13. SGLang 在 Hygon DCU 上如何实现 KKT

当前 SGLang GDN Prefill 的主调用链为：

```text
chunk_gated_delta_rule
  → chunk_local_cumsum
  → fused KKT + solve_tril
  → recompute W/U
  → chunk state propagation
  → chunk output
```

其中每个 Triton program 处理：

```text
一个 64-token chunk × 一个 value head
```

启动 grid 为：

```text
(number_of_chunks, batch × value_heads)
```

### 13.1 原始通用实现

逻辑上需要三个阶段：

```text
kernel 1：构造 KKT 下三角矩阵 L
kernel 2：计算 (I+L)^-1
kernel 3：根据 inverse 计算 W/U
```

如果 KKT 构造和求逆分离，原始 L 需要先写入 HBM，再由求逆 kernel 读回，产生额外 launch 和中间显存往返。

### 13.2 SGLang 当前融合实现

当前实现将前两个阶段融合：

```text
kernel 1：fused KKT + solve_tril
kernel 2：recompute W/U
```

在融合 kernel 内：

1. 将 64 个 token 分成 4 个 16-token 子块；
2. 计算下三角区域的 10 个 `16×16` KKT 子块；
3. 在寄存器中应用 gate、beta 和 causal mask；
4. 对 4 个对角子块分别执行前向替代；
5. 使用 `tl.dot` 恢复 6 个非对角逆矩阵块；
6. 将完整 `(I+L)⁻¹` 写出，供 W/U kernel 使用。

key dimension 使用 `BK=32/64` 分段累计，warp 数在 `1/2/4` 中 autotune。Hygon DCU 上由 Triton HIP backend 编译执行；如果平台不支持 TF32，跨块 `tl.dot` 使用 IEEE 精度。

AITER 可以接管后续 chunk state propagation 和 output，但 KKT/inverse 本身仍由这条 SGLang Triton kernel 完成。

---

## 14. KsanaLLM 海光 DCU GDN Prefill 执行链

KsanaLLM 面向 Qwen3.6 的固定几何构建了 Triton AOT 路径。完整链路为：

```text
causal-conv1d prefill
  → Triton AOT prepare
  → Triton AOT cumsum
  → Triton AOT KKT/inverse
  → Triton AOT W/U
  → AITER chunk state propagation
  → Triton AOT output
  → gated RMSNorm
  → output projection
```

五个 AOT kernel 的职责是：

| Kernel | 作用 |
|---|---|
| `prepare` | 拆分 Q/K/V、GQA head 映射、Q/K L2Norm、计算 g 和 beta |
| `cumsum` | 按 packed sequence、按 chunk 计算 G=`cumsum(g)` |
| `kkt` | 构造 KKT 下三角矩阵并计算 `(I+L)⁻¹` |
| `wu` | 计算 `W=R(beta·exp(G)·K)` 和 `U=R(beta·V)` |
| `output` | 合并 chunk 起点状态和 chunk 内 causal 项，产生 core output |

首期专用形状为：

```text
BF16
key_dim = value_dim = 128
chunk_size = 64

TP2: key_heads=8,  value_heads=16
TP1: key_heads=16, value_heads=32
```

这些 kernel 预编译为 HSACO，并在模型初始化时完成 metadata、架构、symbol 和 ABI 校验及预加载，运行期不再调用 Triton 编译器。未命中特化条件时，仍保留 ATen/AITER correctness fallback。

### 14.1 persistent state 衔接

KsanaLLM 的状态池按请求 slot 和 GDN layer 组织，物理 stride 不满足 AITER 假设的紧密 `[slot,H,V,K]`。因此调用 AITER 前需要：

```text
按 active state_indices gather
→ compact_state
→ AITER 原地更新
→ scatter 回 persistent state pool
```

`chunk_state` 是每个 chunk 边界的状态快照，用于计算该 chunk 内输出；真正跨请求执行阶段长期保存的是写回状态池的 final recurrent state。

---

## 15. KsanaLLM 专用 KKT 求解如何实现

### 15.1 优化前的问题

每个 chunk、每个 value head 都需要求解一个 `64×64` 单位下三角矩阵。如果直接对完整矩阵执行前向替代：

- 后一行依赖前面已经完成的行；
- 串行依赖链接近 62 行；
- 完整 `64×64` 活跃矩阵带来较高寄存器压力；
- shared memory/LDS 占用较大；
- occupancy 受限；
- DCU 的矩阵乘法能力没有得到充分利用。

### 15.2 `4×4` 个 `16×16` 子块

将完整矩阵写成：

$$
M=
\begin{bmatrix}
M_{00}&0&0&0\\
M_{10}&M_{11}&0&0\\
M_{20}&M_{21}&M_{22}&0\\
M_{30}&M_{31}&M_{32}&M_{33}
\end{bmatrix}
$$

首先分别求四个对角块：

$$
D_i=M_{ii}^{-1}
$$

然后通过块前向替代恢复六个非对角块：

$$
R_{10}=-D_1M_{10}D_0
$$

$$
R_{21}=-D_2M_{21}D_1
$$

$$
R_{20}=-D_2(M_{20}D_0+M_{21}R_{10})
$$

$$
R_{32}=-D_3M_{32}D_2
$$

$$
R_{31}=-D_3(M_{31}D_1+M_{32}R_{21})
$$

$$
R_{30}=-D_3(M_{30}D_0+M_{31}R_{10}+M_{32}R_{20})
$$

![GDN Prefill KKT 分块求逆：64×64 单位下三角矩阵拆成 4×4 个 16×16 子块](./gdn_kkt_block_inverse.png)

在实现中：

- 4 个对角块的串行前向替代长度降到每块约 14 行；
- 6 个跨块区域使用 `tl.dot` 完成；
- KKT 构造、gate/beta 缩放、causal mask 和 inverse 在同一专用 kernel 中完成；
- 上三角区域直接写零，不要求调用方预清空输出；
- 针对 `K=128、BT=64、BC=16` 固定几何做 AOT specialization。

### 15.3 优化前后资源对比

| 项目 | 原实现 | 新实现 |
|---|---:|---:|
| 求解规模 | 完整 `64×64` | 4 个 `16×16` 对角块 |
| 串行依赖 | 约 62 行 | 每块约 14 行 |
| 非对角求解 | 逐行更新 | `tl.dot` 块矩阵乘法 |
| Warp 数 | 4 | 1 |
| 寄存器 | 154 | 108 |
| Shared memory / LDS | 16 KB | 1 KB |
| KKT kernel launch 数 | 不变 | 不变 |

这里“launch 数不变”特指这次 KKT kernel 内部算法替换：优化前后仍是一次 KKT solve launch。整条 GDN Prefill AOT 重构则通过融合和替换通用 ATen 操作，减少了更多框架调用、中间 Tensor 和小 kernel。

### 15.4 为什么性能提升明显

性能收益主要来自：

1. **缩短串行依赖链**：从完整 64 行求解缩短为 4 个较短的 16 行求解；
2. **降低寄存器压力**：单个 program 同时维护的数据更少；
3. **降低 LDS 占用**：从 16 KB 降到 1 KB；
4. **提高 occupancy**：更低的寄存器和 LDS 占用允许更多 wave 常驻；
5. **利用矩阵指令**：将跨块串行更新转化为 DCU 更擅长的 `tl.dot`；
6. **固定形状特化**：去除通用实现中的动态分支和不必要的布局处理。

在 matched xsys trace 中：

- KKT 平均时间从约 **3.835 ms** 降至 **0.327 ms**；
- 单算子时间下降约 **91.5%**；
- 两张卡累计 GPU kernel 时间从 **2.175 s** 降至 **1.753 s**；
- 两卡累计 GPU kernel 时间下降约 **19.4%**。

KKT 单算子下降比例远大于整条执行链，是因为端到端 GPU 时间中还包含 causal convolution、W/U、AITER state propagation、output、RMSNorm、MoE、通信等其他部分。

这些数据属于特定 shape、模型、设备和 trace 条件下的测量结果，不应脱离测试条件外推为所有 GDN workload 的固定收益。

---

## 16. 从数学到实现的完整对应关系

| 数学对象 | 实现张量/阶段 | 是否持久化 |
|---|---|---|
| `g` | token 级 log decay gate | 否 |
| `G=cumsum(g)` | chunk 内累计 gate | 否 |
| `beta` | token 级写入强度 | 否 |
| `L` | gate/beta 缩放后的 causal KKT | 否 |
| `R=(I+L)^-1` | KKT/inverse kernel 输出 | 否 |
| `W=R(beta·exp(G)·K)` | 有效写入地址 | 否 |
| `U=R(beta·V)` | 有效目标 value | 否 |
| `Delta=U-WH0^T` | chunk 内所有 token 的 value 修正 | 否 |
| `chunk_state` | chunk 边界状态快照 | 仅本次 forward |
| `recurrent_state` | 请求长期关联记忆 `[slot,HV,V,K]` | 是 |
| `conv_state` | 最近若干 token 的卷积历史 | 是 |

这张表也说明：KKT 的 `64×64` 元素不会直接写入 recurrent state。它只用于解开 chunk 内 token 依赖。真正进入 recurrent state 的，是经过 W/U 和旧状态修正后的 Delta 与 K 的加权外积累加结果。

---

## 17. 总结

GDN 可以用一句话概括：

> 用固定大小的矩阵保存历史 K→V 关联；每个 token 先动态遗忘旧状态，再根据预测误差写入新信息，最后用 Q 读取，并通过 Z 控制输出。

单 token 递推的核心公式是：

$$
S_t=
e^{g_t}S_{t-1}
+
\beta_t\left(v_t-e^{g_t}S_{t-1}k_t\right)k_t^\top
$$

Prefill 的核心则是把 64 个 token 的串行依赖改写为：

$$
(I+L)\Delta=
\beta V-(\beta e^GK)H_0^\top
$$

并通过：

$$
R=(I+L)^{-1},\qquad
U=R(\beta V),\qquad
W=R(\beta e^GK)
$$

得到：

$$
\Delta=U-WH_0^\top
$$

海光 DCU 上的小规模 KKT 优化进一步利用了矩阵的单位块下三角结构：将 `64×64` 求解拆为四个 `16×16` 对角块求逆和六个 `tl.dot` 跨块恢复，在不改变数学结果和 KKT kernel launch 数的前提下，大幅缩短串行链、降低寄存器与 LDS 压力，并显著提高执行效率。

从整体上看，GDN 的高性能实现包含三个层次：

1. **数学改写**：将 token 串行递推改写为 chunk 下三角系统；
2. **算子设计**：融合 KKT、gate/beta、求逆、W/U 和 output 中的关键阶段；
3. **系统集成**：使用 AOT HSACO、persistent state pool、packed varlen 元数据和 AITER state kernel，形成适合海光 DCU 的完整 Prefill/Decode 路径。

---

## 18. 代码阅读入口

建议按下面的顺序对照源码：

| 文件 | 重点 |
|---|---|
| `sglang-das/python/sglang/srt/layers/attention/linear/gdn_backend.py` | GDN 后端入口、状态组织和 Prefill/Decode 调度 |
| `sglang-das/python/sglang/srt/layers/attention/fla/fused_gdn_gating.py` | `A_log`、`dt_bias`、`a/b` 到 `g/beta` 的计算 |
| `sglang-das/python/sglang/srt/layers/attention/fla/chunk.py` | `chunk_gated_delta_rule` 总体流程 |
| `sglang-das/python/sglang/srt/layers/attention/fla/chunk_fwd.py` | fused KKT、分块下三角求逆、state/output kernel |
| `sglang-das/python/sglang/srt/layers/attention/fla/wy_fast.py` | 根据 inverse 计算 W/U |
| `/public2/home/dingf/ksanallm/csrc/kernels/hygon/qwen_gdn_wrapper.cpp` | KsanaLLM 海光 GDN wrapper、状态 gather/scatter 和调用链 |
| `/public2/home/dingf/ksanallm/3rdparty/LLM_kernels/csrc/kernels/hygon/gdn_prefill/qwen_gdn_prefill.py` | KsanaLLM Triton AOT prepare/cumsum/KKT/WU/output 实现 |
| `/public2/home/dingf/ksanallm/3rdparty/LLM_kernels/csrc/kernels/hygon/gdn_prefill/test_qwen_gdn_prefill.py` | AOT kernel 正确性与形状测试 |
