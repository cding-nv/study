# DFlash2 Paged Attention 优化原理：多 token GQA 折叠与 KV 复用

整理日期：2026-12-21。本文以 DCU gfx936 上的 DFlash2 Draft Attention 为例，分析旧 `flash_fwd_splitkv_kernel` 与 DAS 原生 Paged Attention 的计算组织、访存和并行度差异。

历史实测中，六层 Draft Attention 耗时由 2.296 ms/轮降低至 0.278 ms/轮，加速约 8.25 倍。主要收益来自共享 KV head 的多个 Query token/head 联合计算、减少重复访存，以及短 Query 场景下更充分的矩阵计算单元利用率。Paged KV 的直接寻址、窗口裁剪和 KV partition 调度也有贡献。

## 1. 为什么 DFlash 的 Q 很短，而 KV context 很长？

LLM 推理分为 Prefill 和 Decode。假设输入长度为 20,000 tokens，完成 Prefill 后，历史 token 的 K/V 已经保存在 KV cache 中。Decode 只需要计算本轮新增位置的 Query，并通过 Attention 访问历史上下文。

| 阶段 | 本轮 Query length | KV context length（示意） |
| --- | ---: | ---: |
| Prefill | 20,000 | 20,000 |
| 普通 Decode | 1 | 约 20,001 |
| 多 token Verify（例如 MTP） | 4 | 约 20,004 |
| DFlash2 Draft | 8 | 约 20,008 |
| DFlash2 Target Verify | 最多 8 | 约 20,008 |

实际长度取决于本轮 Anchor、有效候选数量、已提交 token 和缓存状态。表中的长度仅用于说明短 Q、长 KV 的形状关系。

DFlash2 在 block size=8 时，Draft 输入由一个 Anchor 和七个 MASK 组成。Target Model 已验证的 hidden states 经 Feature Injection 生成各 Draft 层的历史 K/V，新一轮 Draft Transformer 一次并行计算整个 block。

```text
     已验证的历史上下文                      本轮 Draft Block
[          paged KV cache           ] [Anchor, MASK, ..., MASK]
              长度 L                              8 个位置
                         ↑                         │
                         └────── Attention ─────────┘
```

因而每轮计算的 Q 数据量很小，而历史 K/V 可以达到数千至数万个 tokens。五个 sliding-window 层只关注各自窗口内的历史位置，最后一个 full-attention 层读取完整的有效上下文。

## 2. DFlash2 的实际计算形状

所分析的六层 Draft 模型具有 32 个 Query heads、8 个 KV heads、head dimension=128。本次部署将 block size 设置为 8，并采用 TP2，单卡形状为：

| 参数 | 数值 |
| --- | ---: |
| Batch size | 1 |
| Query length S | 8 |
| Query heads Hq | 16 |
| KV heads Hkv | 4 |
| GQA group size G = Hq / Hkv | 4 |
| Head dimension D | 128 |
| KV page size | 64 tokens |
| Sliding window | 4096 tokens（前五层） |
| Q/K/V dtype | BF16 |

```text
Q     [B, 8, 16, 128]
K/V   [num_pages, 64, 4, 128]     (BSHD paged layout)
O     [B, 8, 16, 128]
```

GQA 将多个 Query heads 映射到同一个 KV head。对于单个 KV head，每轮共有 `S × G = 8 × 4 = 32` 个 Query 向量需要访问相同的 K/V。

## 3. 什么是 Query token 和 Query head 的折叠？

先用一个更小的例子理解。假设 S=2、Hq=4、Hkv=2、D=128、KV length=1024。每两个 Query heads 共享一个 KV head。

```text
             Head 0    Head 1    Head 2    Head 3
Token 0       Q00       Q01       Q02       Q03
Token 1       Q10       Q11       Q12       Q13
             └── KV head 0 ──┘  └── KV head 1 ──┘
```

每个 Qij 是一个 128 维向量。只考虑 KV head 0。

### 3.1 旧版按 Query head 组织计算

```text
Head 0: [Q00; Q10] [2,128] × K0ᵀ [128,1024] → S0 [2,1024]
Head 1: [Q01; Q11] [2,128] × K0ᵀ [128,1024] → S1 [2,1024]
```

两个计算任务使用相同的 K0 和 V0。如果任务由独立 CTA 执行，通常会分别发起 K/V 加载。每个任务内部已经可以在两个 token 间复用 K/V。

### 3.2 按 KV head 组织计算

把共享同一 KV head 的 token/head 组合展平到 GEMM 的 M 维度：

```text
Q_folded = [ Q00 ]  Token 0, Head 0
           [ Q01 ]  Token 0, Head 1
           [ Q10 ]  Token 1, Head 0
           [ Q11 ]  Token 1, Head 1
```

一次联合计算对应：

```text
S = Q_folded [4,128] × K0ᵀ [128,1024] → [4,1024]
P = row_wise_softmax(S × scale + mask) → [4,1024]
O = P [4,1024] × V0 [1024,128] → [4,128]
```

然后将输出映射回原来的 token/head 布局。每行保留独立的 Attention score、mask、Softmax 和输出，数学计算等价。

一般形式为 `M = S × (Hq / Hkv)`。对于 DFlash TP2，一个 KV head 的四个 `[8,128]` Q 矩阵变成一个逻辑 `[32,128]` 矩阵。Kernel 可以直接在 LDS / register 中形成这种布局，无需将整个 Q 预先复制成新的全局内存 tensor。

## 4. Split-KV 为什么存在？旧代码是否已经想到 GQA 折叠？

### 4.1 Split-KV 解决设备并行度问题

在 batch=1、Q 很短、KV 很长时，如果每个 Query head 只启动一个 CTA，16 个 heads 只有 16 个 CTA，很难充分利用设备的 CU。

Split-KV 将 KV 长度方向切成多个 partition。例如将 20,000 个 KV tokens 切为 20 个等长分区：

```text
Q head 0 × KV[0:1000]        → 局部 Attention 状态 0
Q head 0 × KV[1000:2000]     → 局部 Attention 状态 1
...
Q head 0 × KV[19000:20000]   → 局部 Attention 状态 19
                              ↓
                          Combine
```

16 heads × 20 partitions = 320 个 CTA，提供更多并行任务。分区间通过局部最大值、指数和与加权输出进行稳定归并。

对于每个分区 i，记 `m_i = max(s_i)`、`l_i = sum(exp(s_i - m_i))`、`u_i = sum(exp(s_i - m_i) * v_i)`。全局输出为：

```text
m = max_i(m_i)
l = sum_i(exp(m_i - m) * l_i)
u = sum_i(exp(m_i - m) * u_i)
O = u / l
```

Paged Attention 同样可以通过 KV partition + combine 实现这个算法。分页寻址、KV sequence 切分和 Q/head 折叠是可以同时使用的三个优化维度。

### 4.2 旧 FlashAttention 已有 GQA fold，但分派存在限制

在历史 `flash-attention-cutlass` 的 `d06fd1` 版本中，`flash_api.cpp` 的 varlen 入口有 `seqlenq_ngroups_swapped` 判断。其条件包括 `max_seqlen_q == 1`、`num_heads > num_heads_k`、无 sliding window、无 dropout 等。满足条件时将 `max_seqlen_q` 改为 `ngroups`，将 `num_heads` 改为 `num_heads_k`，并调整 Q layout。

以普通 GQA decode 为例，`[B,1,16,128]` 可以折叠为 `[B,4,4,128]`。同一旧版本的其他入口还存在 `seqlen_q < 64` 的无窗口多 token folding 分支。

历史 Ksana DFlash 的 varlen/paged split-KV 路由采用 8-token Q，五层还需要 sliding-window/causal mask，无法依靠上述单 token 折叠条件获得完整的 multi-token GQA 复用。针对新场景，需要兼顾新的 Q layout、mask、分区归并和输出映射。

### 4.3 多 token folding 必须保留真实位置

例如两个 Query token 的逻辑位置分别为 100、101，每个 token 对应两个 Query heads：

| Folded row | 原始 Query | Causal 可见 KV 位置（无窗口） |
| ---: | --- | --- |
| 0 | Token 0, Head 0 | 0～100 |
| 1 | Token 0, Head 1 | 0～100 |
| 2 | Token 1, Head 0 | 0～101 |
| 3 | Token 1, Head 1 | 0～101 |

四行 Q 只有两个真实 token 位置。Kernel 必须通过 `token_index = folded_row / G` 和 `group_head = folded_row % G` 恢复 mask 与输出语义。Sliding window 还要按每行的真实位置计算左边界。

## 5. DAS Paged Attention 的源码证据

阅读源码基线为公开的 [HYGON-AI/flash-attention-das，ab39767](https://github.com/HYGON-AI/flash-attention-das/tree/ab3976747404444a6facb2b74c354a9ffbe04475)。它比历史优化使用的 `f98fea` 更新，两者的核心 Q 折叠与 KV 复用思路一致，具体 launcher 和调度策略已有演进。

### 5.1 Launcher 将 Q token 数与 head 数相乘

`paged_attention_interface.cu` 中以 `mtp` 表示 Q sequence length，计算 `num_heads = mtp * q_heads`，并根据 `num_heads / num_kv_heads` 选择 reuse 配置。DFlash TP2 的结果为 `128 / 4 = 32`。

`paged_attention_structs.h` 中的 grid 以 KV head、Q tile 和 KV partition 为任务维度。对于 32 行复用配置，opt 路径的 Q tile 数为 1。若复用行数超过 32，可能拆成多个 Q tile，以控制片上资源占用。通过 KV partition 继续提供足够的并行度。

源码：[参数与 reuse 配置](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_interface.cu#L183)、[Q tile 划分](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_opt_launch_template.h#L474)、[grid 组织](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_structs.h#L192)。

### 5.2 Q folding 在 LDS 中实现

`prefetch_q_to_lds_b16_to_b16` 根据当前 KV head 找到对应的 Q head group，并按 token/group-head 顺序将 Q 向量加载至共享内存。折叠后的 M 行数由 `num_heads / num_kv_heads` 得到。

源码：[paged_attention_query_deal.h](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_query_deal.h#L23)。

### 5.3 K/V fragment 加载后复用

`qk_gemm_bshd_single_buffer_mmac_b16` 的重要特征是 K fragment 的 global memory 加载和布局转换位于多个 Q tile 的 MMAC 循环之外。概念伪代码如下：

```text
for each KV page and channel tile:
    K_fragment = load_and_transform(K)
    for each Q row tile:
        S_partial += MMAC(Q_fragment, K_fragment)
```

PV GEMM 对 V 也是同样的组织方式。V fragment 完成加载与变换后，多个 P tile 使用相同的寄存器 fragment，得到各自的输出累加值。

源码：[K 加载](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_qk_gemm_bshd.h#L56)、[跨 Q tile 复用 K](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_qk_gemm_bshd.h#L120)、[跨 P tile 复用 V](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/paged_attention/paged_attention_pv_gemm_bshd.h#L111)。

## 6. 性能收益的本质

### 6.1 减少重复 KV 访存，提高算术强度

以单个 KV head、KV length=20,000、D=128、BF16 为示例（不含窗口及页边界开销）。

```text
K/V 有效数据量 = 2 × 20000 × 128 × 2 bytes
               = 10.24 MB
```

如果旧 kernel 在每个 Query head 内复用 8 个 token，但跨 head 分别加载同一份 K/V，四个 Query head 的理想化逻辑加载量为 40.96 MB。将 32 行 Q 联合计算后，理想化加载量降为 10.24 MB，即减少 4 倍。QK 与 PV 的有效计算量均保持不变。

如果进一步假设每个 KV head 的 K/V 只从 global memory 读取一遍，且忽略 Q、O 和中间状态的访存，BF16 Attention 的近似算术强度为 `4 × M × L × D / (4 × L × D) = M FLOP/byte`。单个 8-token Q head 对应 8 FLOP/byte，折叠后的 32 行 Q 对应 32 FLOP/byte。

上述是数据重用模型。实际访存还受 K/V tile 划分、L2 命中率、内存事务、波前间复用与中间状态影响。Global memory load 指令的次数、逻辑数据量和 HBM 实际传输量需要分别测量。

“旧接口读取 8 次 KV，新 PA 读取 1 次”能够形象说明消除重复读取的机制。历史旧 kernel 已有 token tile 内复用，不应直接把 Q length=8 等同于 8 次 HBM 读取。当前没有当时的完整 kernel 实例与硬件访存计数器，无法确认精确的 HBM 流量下降倍数。

### 6.2 提高矩阵计算利用率

历史 CUTLASS 通用 split-KV dispatcher 设置 `kBlockM=64`，按 Query head 划分任务时单个 head 只有 8 行有效 Q。如果执行整块计算，有效行比例仅为 8/64=12.5%。折叠后的 32 行 Q 可以填满两个 16 行 MMAC tile，有效行比例达到 100%。

这个比例表示矩阵 tile 的有效行填充情况，实际计算吞吐还取决于模板实例、寄存器压力、LDS、wave 调度与流水等因素。在历史通用 dispatcher 的计算模型中，四个 64 行 tile 对比一个 32 行逻辑 tile，也意味着最多 8 倍的 M 维计算填充差异。

### 6.3 KV partition 并行与滑动窗口优化

新 PA 在 KV head 内复用 Q，随后沿长 KV context 切分任务以保持设备并行度。历史 `f98fea` 的 full-attention 路径在 `reuse_kv > 16`、`mtp > 1`、QK/V head dimension 相同、page size=64、无窗口等条件下选择优化后的 `_opt` launcher。

Sliding-window 路径根据窗口覆盖的 page 范围生成 active partitions，避免为窗口外的历史页启动无效任务。旧 split-KV 也包含窗口范围裁剪，因此窗口裁剪的独立收益需要受控 A/B 测量。

旧 split-KV 已支持直接通过 block table 访问 paged KV。Ksana 接入原生 PA 后能够减少 fallback 路径中的数据整理、临时输出拷贝和额外 launch。历史主 kernel 的大幅加速应主要从计算与访存组织变化解释。

## 7. 这种优化只有 GQA 才有用吗？

假设 Q length=8、Q heads=16：

| Attention 类型 | KV heads | Group size | 每个 KV head 的逻辑 Q 行数 |
| --- | ---: | ---: | ---: |
| MHA | 16 | 1 | 8 |
| GQA | 4 | 4 | 32 |
| MQA | 1 | 16 | 128 |

MHA 可以在多个 Q tokens 之间复用历史 K/V。GQA 和 MQA 还能跨 Query heads 复用，因此 folding 的潜在收益更大。MQA 的 128 行只是逻辑上的完整 group，在具体实现中可能需要拆分，并受 kernel 支持的最大复用行数限制。

原生多 token PA 尤其适合 DFlash、MTP 和其他投机解码验证等小 Q、长 KV 的 GQA 场景。DFlash 的 `M=32` 是当前实现很有代表性的优势形状。

## 8. 历史实测结果

来源为 2026-11-06 记录的 BF16、TP2、block size=8 Draft Attention trace（`trace_20261106_131141`），以及当时保留的优化总结。这里采用按单卡、每轮六层 Draft Attention 归一化的 GPU kernel 耗时。2026-12-21 的工作属于源码和原理复核，没有重新执行设备 benchmark。

| 路径 | 主 kernel | Combine | 六层合计/轮 |
| --- | ---: | ---: | ---: |
| Ksana 旧 split-KV | 2.296 ms | — | 2.296 ms |
| Ksana 新 DAS PA | 0.236 ms | 0.042 ms | 0.278 ms |
| SGLang DAS PA | 0.229 ms | 0.038 ms | 0.267 ms |

旧路径五个 sliding-window 层各约 0.310 ms，最后一个 full-attention 层约 0.746 ms。新路径五层使用 paged kernel，最后一层使用 paged kernel opt，另有相应 combine。

- Attention 模块加速约 8.25 倍，耗时降低约 87.9%。
- 新 Ksana 和 SGLang 的 Attention 模块耗时差距缩小至约 4.1%。
- 当时同一短测输出一致，记录为 accepted=20、proposed=84、verify_steps=12。
- 同阶段服务端平均 TPOT 由 15.78 ms 降至 11.92 ms，降低约 24.5%，体现该优化对整体 decode 的实际贡献。

历史结果支持该计算映射的性能优势。由于这次未找到原始的 11 月 6 日 trace 文件，不能将 8.25 倍加速精确分摊给 HBM、MMAC、window compaction 或其他因素。也不能将六层 Attention 模块的加速倍数直接作为整个模型的端到端加速倍数。

历史记录索引（原工作区）

- `dlfash_/ksana_dflash_optimization_summary_20261113.md`，第 6.2 节。
- `dlfash_/ksana_dflash_trace_optimization_plan_20261105.md`，11 月 6 日 paged launcher 实测记录。
- `dlfash_/sglang_dcu_dflash_implementation_analysis_20261104.md`，DFlash2 模型配置。
- 旧版 FlashAttention `d06fd1`，`csrc/flash_attn_cutlass/flash_api.cpp` 的 `seqlenq_ngroups_swapped`，以及 `src/flash_fwd_launch_template.h` 的 `run_mha_fwd_splitkv_dispatch`。
- 历史新版 FlashAttention `f98fea`，`src/paged_attention_bshd.cu` 和 `src/paged_attention_refactoring_bshd.cu` 中的 Q/head folding 及 grouped KV 计算。

## 9. 总结

传统 Split-KV 主要在长 KV 维度增加并行任务。多 token GQA Paged Attention 同时从 Q 维度提高数据复用，将共享同一 KV head 的 `query length × group size` 个向量组织到 GEMM 的 M 维度，使同一份 K/V fragment 服务更多有效 Q 行，再利用 KV partition 保持设备并行度。

在 DFlash 的 8-token、GQA group=4、D128 场景下，这种计算组织兼顾了 KV 访存效率、MMAC tile 利用率以及 CU 并行度，是原生 PA 相较旧通用 split-KV 获得大幅性能提升的主要技术原因。
