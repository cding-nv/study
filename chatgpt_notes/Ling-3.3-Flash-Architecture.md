# Ling-3.3-Flash 模型结构解析

2026-12-30 · 会话记录

**提问**　[ModelScope · inclusionAI/Ling-3.3-flash/config.json](https://modelscope.cn/models/inclusionAI/Ling-3.3-flash/file/view/master/config.json)　这个模型结构

**回答**

蚂蚁集团 inclusionAI 发布的 **Ling-3.3-Flash，是一个融合线性注意力、压缩稀疏注意力、MoE 和多模态视觉编码器的大模型**。

从 SGLang/DCU 适配的角度来看，这个模型同时涉及 Kimi 的 KDA、DeepSeek 风格的 MLA、稀疏 Attention、MoE 和 FP8 量化。

ModelScope 页面无法直接读取正文，以下参数依据同一发布方在 Hugging Face 上的 [config.json](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/config.json)、[官方模型说明](https://huggingface.co/inclusionAI/Ling-3.3-flash)和 [SGLang 部署文档](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash)。

## 一、核心架构参数

| 参数 | 数值 | 说明 |
|---|---:|---|
| Model Architecture | BailingMoeV3VLForConditionalGeneration | 多模态生成模型 |
| 总参数量 | 560B | 5600 亿 |
| 每 token 激活参数量 | 25B | 250 亿 |
| Hidden Size | 4096 | 隐藏层维度 |
| Transformer Layers | 72 | 语言模型层数 |
| KDA Layers | 63 | 线性注意力 |
| CSA Layers | 9 | 压缩稀疏注意力 |
| Dense Layers | 4 | 前四层使用普通 FFN |
| MoE Layers | 68 | 后续使用专家网络 |
| Attention Heads | 64 | 注意力头数 |
| Routed Experts | 512 | 路由专家 |
| Shared Experts | 1 | 共享专家 |
| Top-K Experts | 8 | 每 token 选择 8 个路由专家 |
| Expert Intermediate Size | 1280 | 单个专家中间维度 |
| Dense Intermediate Size | 10240 | 普通 FFN 中间维度 |
| Max Context Length | 1,048,576 | 1M 上下文 |
| Vocabulary Size | 157184 | 词表大小 |
| 权重量化 | FP8 E4M3 | 128×128 Block |
| 视觉编码器 | Qwen3 MoE ViT | 27 层 |

## 二、模型整体结构

```mermaid
flowchart TD
    A[Text Tokens] --> B[Embedding]
    C[Image / Video] --> D[Vision Transformer × 27]
    D --> E[Visual Projector]
    B --> F[Multimodal Embeddings]
    E --> F
    F --> G["Layer 0–3 · KDA + Dense FFN"]
    G --> H["Layer 4–6 · KDA + MoE"]
    H --> I["Layer 7 · CSA + MoE"]
    subgraph R["Layer 8–71 · 以下组合重复 8 次"]
        J["KDA + MoE × 7"] --> K["CSA + MoE × 1"]
    end
    I --> J
    K --> L[Final RMSNorm]
    L --> M[LM Head]
    M --> N[Next Token]
    style G fill:#dbeafe,color:#111
    style H fill:#dbeafe,color:#111
    style I fill:#fed7aa,color:#111
    style J fill:#dbeafe,color:#111
    style K fill:#fed7aa,color:#111
```

整个模型有两个相互独立的混合维度。

- **Attention 维度**采用 KDA 和 CSA 混合。
- **FFN 维度**采用 Dense FFN 和 MoE 混合。

### 2.1 每一层具体使用什么结构

配置文件中有一个非常关键的字段。

```json
{
  "layer_group_size": [
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0,
    1,1,1,1,1,1,1,0
  ]
}
```

其中 1 对应 KDA，0 对应 CSA。

| Layer ID（从 0 开始） | Attention | FFN |
|---|---|---|
| 0–3 | KDA | Dense |
| 4–6 | KDA | MoE |
| 7 | CSA | MoE |
| 8–14 | KDA | MoE |
| 15 | CSA | MoE |
| 16–22 | KDA | MoE |
| 23 | CSA | MoE |
| … | … | … |
| 64–70 | KDA | MoE |
| 71 | CSA | MoE |

全部 CSA 层为以下 9 层。

```python
csa_layers = [7, 15, 23, 31, 39, 47, 55, 63, 71]
```

从代码实现角度，可以用下面的伪代码理解。

```python
for layer_id in range(72):
    if layer_id % 8 == 7:
        attention = CompressedSparseAttention()
    else:
        attention = KimiDeltaAttention()

    if layer_id < 4:
        ffn = DenseMLP()
    else:
        ffn = MoE()
```

## 三、KDA —— 63 层线性注意力

KDA 全称 **Kimi Delta Attention**，占全部 Attention 层的 87.5%。

### 3.1 配置参数

```json
{
  "num_attention_heads": 64,
  "head_dim": 128,
  "short_conv_kernel_size": 4,
  "linear_silu": true,
  "no_kda_lora": true,
  "kda_safe_gate": true,
  "kda_lower_bound": -5.0,
  "gated_attention_proj_granularity_type": "head_wise"
}
```

### 3.2 物理意义

你之前研究过 Qwen3.5 的 Gated DeltaNet（GDN），KDA 与它属于同一个技术家族。

传统 Softmax Attention 在增量推理时通常保存历史 token 的 K、V。

$$
O_t=\operatorname{Softmax}\left(\frac{Q_tK_{1:t}^{T}}{\sqrt d}\right)V_{1:t}
$$

KDA 将历史信息持续更新到一个固定大小的状态矩阵中。简化其核心计算过程如下。

$$
\bar S_t=\operatorname{diag}(\alpha_t)S_{t-1}
$$

$$
S_t=\bar S_t+\beta_t k_t(v_t-\bar S_t^Tk_t)^T
$$

$$
o_t=S_t^Tq_t
$$

- $S_t$ 是历史记忆矩阵。
- $\alpha_t$ 控制历史记忆的衰减。
- $\beta_t$ 控制新信息的写入强度。
- $v_t-\bar S_t^Tk_t$ 表示已有记忆与当前信息之间的误差。

可以理解为，模型不断读取、修正和更新自己的历史记忆。

### 3.3 KDA 与 GDN 的关键区别

| 特性 | Gated DeltaNet | KDA |
|---|---|---|
| 历史信息 | State Matrix | State Matrix |
| Delta Rule | 支持 | 支持 |
| 遗忘控制 | 通常每个 head 一个标量 | 每个 head 内各通道独立控制 |
| Decode 历史状态空间 | 固定 | 固定 |
| Prefill 计算复杂度 | O(N) | O(N) |
| Decode 单步复杂度 | O(1) | O(1) |

这里的复杂度仅考虑序列长度 N。KDA 可以更加细粒度地决定哪些历史特征需要保留、哪些需要遗忘。

**这与你之前优化的 Ksana GDN Prefill KKT 算子有很强的技术关联性。** 但 KDA 的通道级衰减会影响部分矩阵计算，已有 GDN Kernel 不能直接假定完全兼容。

## 四、CSA —— 9 层压缩稀疏注意力

CSA 全称 **Compressed Sparse Attention**。我认为这是适配该模型时最值得优先研究的部分。它包含两个核心组件。

1. MLA（Multi-head Latent Attention）
2. Compressed Sparse Indexer（压缩稀疏索引器）

### 4.1 MLA 参数

```json
{
  "num_attention_heads": 64,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "qk_head_dim": 192
}
```

这些参数非常像 DeepSeek V3 的 MLA。

| 参数 | Ling-3.3-Flash |
|---|---:|
| Hidden Size | 4096 |
| Q LoRA Rank | 1536 |
| KV LoRA Rank | 512 |
| QK NoPE Dim | 128 |
| QK RoPE Dim | 64 |
| QK Head Dim | 192 |
| V Head Dim | 128 |
| Heads | 64 |

按照标准 MLA 的逻辑，计算结构如下。

```mermaid
flowchart TD
    X["Hidden State 4096"]
    X --> QA["Q Down Projection 1536"]
    QA --> QB["Q Up Projection 64 × 192"]
    QB --> QN["Q NoPE 64 × 128"]
    QB --> QR["Q RoPE 64 × 64"]
    X --> KV["KV Down Projection 512 + 64"]
    KV --> C["Compressed KV 512"]
    KV --> KR["K RoPE 64"]
    C --> UP[KV Up Projection]
    UP --> K["K NoPE 64 × 128"]
    UP --> V["V 64 × 128"]
    C --> CACHE[KV Cache]
    KR --> CACHE
    style CACHE fill:#fed7aa,color:#111
    style C fill:#dcfce7,color:#111
```

MLA 可以将每个 token 的主要 KV Cache 压缩为 $512+64=576$ 个元素。采用 BF16 存储时，每个 token 每层需要 $576\times2=1152$ 字节。这还没有包含额外的 Indexer Cache。

### 4.2 Compressed Sparse Indexer

```json
{
  "index_n_heads": 32,
  "index_head_dim": 128,
  "index_topk": 2048,
  "index_compress_ratio": 4,
  "index_weighted_pooling": true,
  "index_k_norm_type": "LayerNorm",
  "indexer_rope_interleave": true
}
```

| 参数 | 含义 |
|---|---|
| index_n_heads | 32 个索引头 |
| index_head_dim | 每个索引头 128 维 |
| index_topk | 选择 2048 个 token 的预算 |
| index_compress_ratio | 索引压缩比例 4 |
| index_weighted_pooling | 加权池化压缩 |
| index_k_norm_type | Index Key 使用 LayerNorm |

[vLLM 部署说明](https://recipes.vllm.ai/inclusionAI/Ling-3.3-flash)将这 9 层描述为带压缩索引器的稀疏 MLA。

### 4.3 举个具体例子

假设当前上下文已经有 131072 个 token。传统 Full Attention 在 Decode 阶段，需要当前 Query 和全部 131072 个历史 Key 计算 Attention。Ling-3.3-Flash 的 CSA 可以简化理解为以下过程。

```mermaid
flowchart TD
    A["历史 131072 Tokens"] --> B["Indexer Weighted Pooling · 每 4 个位置压缩为一组"]
    B --> C["32768 个索引候选"]
    C --> D[Indexer Score]
    Q[Current Query] --> D
    D --> E["选择约 512 个相关组"]
    E --> F["展开为约 2048 个 Token 位置"]
    F --> G[Gather MLA KV Cache]
    G --> H[Sparse MLA Attention]
    Q --> H
    H --> I[Output]
    style E fill:#fed7aa,color:#111
    style H fill:#dcfce7,color:#111
```

这里采用完整分组的简化示例，末尾未满组及因果边界需要在实际实现中单独处理。[第三方实现说明](https://github.com/zephel01/Abyss/blob/main/docs/MODELS.md)也描述了这种按组筛选再展开的机制。

仅考虑主 Attention 参与计算的历史 token 数量，可得下表。

| Context Length | Full Attention | CSA | 理论缩减倍数 |
|---:|---:|---:|---:|
| 8192 | 8192 | 2048 | 4× |
| 32768 | 32768 | 2048 | 16× |
| 131072 | 131072 | 2048 | 64× |
| 1048576 | 1048576 | 2048 | 512× |

实际性能还需要考虑 Indexer、Top-K、Gather、访存不连续等开销。

**Indexer 压缩 4 倍，并不意味着主 MLA KV Cache 也压缩 4 倍。** 这是适配 Cache Manager 和 Attention Backend 时需要区分的地方。

## 五、MoE 结构

### 5.1 配置参数

```json
{
  "first_k_dense_replace": 4,
  "num_experts": 512,
  "num_experts_per_tok": 8,
  "num_shared_experts": 1,
  "moe_intermediate_size": 1280,
  "moe_shared_expert_intermediate_size": 1280,
  "router_dtype": "fp32",
  "score_function": "sigmoid",
  "n_group": 8,
  "topk_group": 4,
  "routed_scaling_factor": 2.5,
  "norm_topk_prob": true,
  "topk_method": "noaux_tc"
}
```

### 5.2 路由过程

```mermaid
flowchart TD
    X["Hidden State 4096"]
    X --> R["Router 4096 → 512"]
    R --> S[Sigmoid + Expert Bias]
    S --> G["512 Experts · 分为 8 组，每组 64 个"]
    G --> T["选择 4 组 · 256 个候选专家"]
    T --> K[Top 8 Experts]
    K --> M[Grouped GEMM]
    M --> W[Weighted Sum]
    X --> SH[Shared Expert]
    W --> ADD[Add]
    SH --> ADD
    ADD --> O["Output 4096"]
    style K fill:#fed7aa,color:#111
    style SH fill:#dcfce7,color:#111
```

每个 token 经过 8 个 Routed Experts 和 1 个 Shared Expert。因此每个 MoE 层实际参与计算的是 9 个专家网络。

### 5.3 为什么总参数量有 560B

单个专家采用 SwiGLU，包含 Gate、Up、Down 三个矩阵。

```python
gate_proj = Linear(4096, 1280)
up_proj   = Linear(4096, 1280)
down_proj = Linear(1280, 4096)
```

单个专家参数量约 15.73M。

$$
3\times4096\times1280=15{,}728{,}640
$$

每层 513 个专家，共约 8.07B 参数。

$$
15{,}728{,}640\times513\approx8.07\text{ B}
$$

68 层 MoE 的专家权重合计为

$$
15{,}728{,}640\times513\times68\approx548.68\text{ B}
$$

**仅 MoE 专家权重就有约 549B 参数。** 再加上 Attention、Embedding、Dense FFN、Router、视觉编码器等参数，就接近官方公布的总规模。

每个 token 实际激活的 MoE 专家参数量为

$$
15{,}728{,}640\times9\times68\approx9.63\text{ B}
$$

这也解释了为什么模型可以拥有极大的总参数量，同时保持相对较低的单 token 激活规模。9.63B 只统计专家矩阵，官方的 25B 采用全模型激活参数口径。

## 六、KV Cache 和 State Cache 分析

这一部分对推理框架适配非常重要。Ling-3.3-Flash 至少涉及以下几种逻辑缓存。

| Cache 类型 | 所属模块 | 是否随序列增长 |
|---|---|---|
| Recurrent State | KDA | 否 |
| Conv State | KDA | 否 |
| MLA KV Cache | CSA | 是 |
| Indexer Cache | CSA | 是 |
| Pooling 中间状态 | CSA Indexer | 取决于实现 |

### 6.1 KDA State Cache

假设 64 个 head，每个 head 的状态矩阵为 128×128，采用 FP32 存储。单层所需空间为

$$
64\times128\times128\times4=4\text{ MiB}
$$

63 层共 $63\times4=252\text{ MiB}$。

无论上下文是 4K、128K 还是 1M，单个序列的这部分当前状态大小保持不变。这是按上述状态布局估算的结果，未计入并行切分、额外状态快照及 Conv State。

### 6.2 CSA KV Cache

假设采用 BF16 MLA 压缩缓存，每层每 token 为 576 个元素，共 9 层。

$$
9\times576\times2=10368\text{ Bytes/token}
$$

| Context Length | 9 层 MLA KV Cache |
|---:|---:|
| 4K | 40.5 MiB |
| 32K | 324 MiB |
| 128K | 1.27 GiB |
| 256K | 2.53 GiB |
| 512K | 5.06 GiB |
| 1M | 10.13 GiB |

以上均为单序列逻辑容量估算，不包括 Indexer Cache、页对齐和多卡复制。[SGLang 官方部署方案](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash)中，CSA 使用 BF16 KV Cache 和 64-token Page。

只有 9 层需要保存这种随上下文增长的 MLA 缓存，这是该模型能够支持 1M 上下文的重要原因。

## 七、FP8 量化结构

```json
{
  "quantization_config": {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128]
  }
}
```

采用 Block-wise FP8 量化，部分模块保留 BF16。

| 模块 | 数据类型 |
|---|---|
| MoE Expert GEMM 主体 | FP8 |
| 大部分语言模型 Linear | FP8 |
| Vision Encoder | BF16 |
| Visual Projector | BF16 |
| Embedding | BF16 |
| LM Head | BF16 |
| CSA Indexer | BF16 |
| MLA kv_b_proj | BF16 |
| Router | BF16 权重，FP32 路由计算配置 |

SGLang 文档给出的 checkpoint 大小约 567 GB。

这里还有一个容易忽略的适配问题。单个专家中间维度是 1280，FP8 Block 是 128。假设 TP=8、EP=2，则专家内部切分后每片宽度为

$$
1280/(8/2)=320
$$

320 无法被 128 整除。因此需要特别注意专家权重切分和量化 Scale 对齐。[SGLang 官方方案](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash)也明确限制了部分 EP 组合。

## 八、从架构设计的角度理解这个模型

我认为 Ling-3.3-Flash 的核心设计思想，可以概括为将不同类型的记忆和计算分配给不同模块。

| 模块 | 物理意义 | 解决的问题 |
|---|---|---|
| KDA | 持续更新的压缩记忆 | 长序列计算成本 |
| MLA | 低维表示历史 KV | KV Cache 容量 |
| CSA Indexer | 从历史中检索相关信息 | 长上下文访存及计算量 |
| MoE | 根据输入选择不同知识网络 | 模型容量与计算量的矛盾 |
| FP8 | 降低数值表示成本 | 显存和计算吞吐 |
| ViT | 将视觉信息转换成特征 | 多模态输入 |

### 为什么每 7 层 KDA 还要插入 1 层 CSA？

KDA 将大量历史信息压缩到固定大小的矩阵中，难以保留所有细节。例如给模型输入一份 100 万 token 的文档，然后要求它回答下面的问题。

> 在第 123456 个 token 附近出现的某个产品序列号具体是什么？

仅依靠固定大小的状态矩阵，很难保证能够精确保留所有细节。CSA 则保留了可以按位置检索的历史 KV 表示，能够通过 Indexer 找到相关历史位置，再执行精细的 Attention 计算。能否找回具体序列号仍然取决于检索是否命中和模型的读取能力。

**KDA 负责持续理解和更新上下文，CSA 负责按需回查历史细节，MoE 负责提供大容量的参数化知识和计算能力。**

这是一种在计算效率、记忆容量和精确检索能力之间取得平衡的设计。

## 九、针对 SGLang/DCU 适配任务的建议

结合你之前做过的 GDN、MLA Decode、Split-KV、PagedAttention 和 DeepSeek 模型适配，我建议按照以下优先级拆解。难度和优先级属于工程预估，尚未在目标 DCU 上实测。

| 优先级 | 模块 | 适配难度预估 | 可参考已有实现 |
|---|---|---|---|
| P0 | KDA Prefill | 高 | Kimi Linear、FLA、GDN |
| P0 | KDA Decode | 中高 | Fused Recurrent GDN |
| P0 | CSA Indexer | 很高 | DeepSeek DSA Indexer |
| P0 | Sparse MLA | 很高 | NSA、Sparse MLA Backend |
| P0 | Hybrid Cache Manager | 很高 | Qwen3.5 Hybrid Cache |
| P0 | FP8 MoE | 高 | DeepSeek FP8 MoE |
| P1 | MLA Projection | 中 | DeepSeek V3 |
| P1 | Grouped Top-K | 中 | DeepSeek MoE Router |
| P1 | Vision Encoder | 中 | Qwen3-VL |
| P2 | DSpark 投机推理 | 高 | 独立 Draft Model |

官方 SGLang 和 vLLM 已经提供了部署方案，可以作为 DCU 移植时的行为参考。

- [SGLang Ling-3.3-Flash 官方部署文档](https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.3-flash)
- [vLLM Ling-3.3-Flash 官方部署文档](https://recipes.vllm.ai/inclusionAI/Ling-3.3-flash)
- [官方模型仓库](https://huggingface.co/inclusionAI/Ling-3.3-flash)

**我建议你首先吃透 KDA 和 CSA，尤其是 CSA。** 这个模型的 MoE、FP8、MLA 都有较多现成技术可以借鉴，而压缩索引、稀疏 MLA、混合状态缓存之间的协同，很可能是本次 DCU 适配最有技术含量的部分。
