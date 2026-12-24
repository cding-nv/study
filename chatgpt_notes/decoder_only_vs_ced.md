# 从一个 Token 看懂 Decoder-only 与 DeepSeek V4.1-Flash 的 CED

沿着一个 Token 追踪两件事：**它用什么表示去查询？它读到的历史信息来自哪一层？**

## 1. Decoder-only 中，一个 Token 怎样更新自己？

以标准因果全注意力为例。序列是 A、B、C，观察最后一个 Token C。单个注意力头用 C 的 Query 与 A、B、C 的 Key 分别做点积，缩放后经 Softmax 得到权重，再对三个 Value 加权求和。

$$
o_C = \alpha_A v_A + \alpha_B v_B + \alpha_C v_C, \qquad
\alpha = \operatorname{softmax}\!\left(\frac{q_C K^\top}{\sqrt{d_k}}\right)
$$

这就是“C 和前面的 Token 以及自身发生关系”的具体含义。Q 决定要查什么，K 参与计算匹配程度，V 提供实际读出的内容。多头输出经过投影、残差连接和 FFN 等操作，得到 C 的新表示。

**下一层的 K、V 从哪里来？** 每个位置都用自己的新表示做投影。B 的新表示可以融合 A、B 的信息，C 的新表示可以融合 A、B、C 的信息。所以下一层 C 再看 B 时，读到的 B 已经带有上文信息。

## 2. CED 改了哪条依赖？

记 $H_i$ 为经过前 $i$ 层后的全部表示，$C_i$ 为其中 C 的一行。先只看全局注意力，暂时忽略局部窗口和稀疏选择。

| 正在计算 | 两种架构的 Q 来源 | 标准 Decoder-only 的 KV 来源 | V4.1-Flash 的全局 KV 来源 |
|---|---|---|---|
| 第 21 层 | C₂₀ | A₂₀、B₂₀、C₂₀ | A₂₀、B₂₀、C₂₀ |
| 第 22 层 | C₂₁ | A₂₁、B₂₁、C₂₁ | A₂₀、B₂₀、C₂₀ |
| 第 40 层 | C₃₉ | A₃₉、B₃₉、C₃₉ | A₂₀、B₂₀、C₂₀ |

标准 Decoder-only 中，查询者和被查询的表示都逐层变化。V4.1-Flash 的后 20 层中，**C 带着更新后的表示，反复查询由 $H_{20}$ 生成的同一份全局 KV**。即使读同一份 KV，各层的 Q 不同，得到的注意力权重和输出也可以不同。

这解释了为什么可以省计算。第 22 层只需 $C_{21}$ 就能投影出 C 的 Q，全局 KV 又已就绪。仅看这条路径，第 21 层就可以跳过 $A_{21}$ 和 $B_{21}$ 的计算。真实模型还需为局部注意力保留最近一段历史。

## 3. 最近 128 个 Token 在哪里？

V4.1-Flash 的 40 层主干同时使用两种缓存。下表按源码从 0 编号，ID 20 对应上文的第 21 层。

| 层 ID | Local KV（SWA） | Global KV 的生成层 ID |
|---|---|---|
| 0–1 | 每层独立，窗口 128 | 无 |
| 2–7 | 每层独立，窗口 128 | 2 |
| 8–13 | 每层独立，窗口 128 | 8 |
| 14–19 | 每层独立，窗口 128 | 14 |
| 20–39 | 每层独立，窗口 128 | 20 |

- **Local KV** 保存最近 128 个位置（含当前 Token）在各层的局部表示。Decode 时，每层把新 KV 写入环形缓存，逻辑槽位为 `position % 128`。
- **Global KV** 覆盖更长的历史。后 20 层共享一份全局 KV，序列压缩比为 1，仍然每个 Token 对应一个全局位置。稀疏索引决定一次查询实际读取哪些位置。

两者可以重叠。最近的 Token 既有逐层更新的局部 KV，也可以被全局索引选中。滑出窗口后，它的局部 KV 会被覆盖，但第 40 层仍可通过全局 KV 读到来自 $H_{20}$ 的信息。

## 4. 代码里，哪些计算移出了循环？

以下伪代码只比较后 20 层的 Prefill 数据依赖。省略归一化、位置编码和索引细节，`finish_block` 包含残差及 FFN。

```python
# 标准 Decoder-only
x = H20
for layer in layers[20:40]:
    q = layer.query(x)
    kv = layer.project_kv(x)           # 每层从自己的输入生成全序列 KV
    x = layer.finish_block(x, causal_attention(q, kv))

# V4.1-Flash CED，按单次完整 Prefill 展开
global_kv = layers[20].build_global_kv(H20)
x = H20[-128:]                         # 仅沿序列维取末尾窗口
for layer in layers[20:40]:
    q = layer.query(x)
    local_kv = layer.build_local_kv(x) # 每层仍需独立生成
    out = sparse_attention(q, local_kv, global_kv)
    x = layer.finish_block(x, out)
```

对于 4096 个输入 Token，前 20 层处理全部位置。后 20 层仍需从完整的 $H_{20}$ 构建一次全局 KV，但只重放末尾 128 个位置来建立局部状态。**这是有界重放的近似策略**，因为窗口最左侧的位置缺少更早的局部上下文，这种影响会逐层传递。普通 Decode 时，每个新增 Token 仍要经过全部 40 层。

## 5. 前 20 层能用 Decoder-only 的写法吗？

可以。前 20 层同样采用因果注意力，追加 Token 时能复用历史 KV。“Causal Encoder”描述的是它们在整个模型中的职责，即为后半段生成可持续追加的全局信息。

判断一个模型能否省掉大部分 Decoder Prefill，关键看**下一层还需要哪些历史位置的输出**。如果仍要用它们逐层生成全局 KV，就不能直接跳过。已有的普通 Decoder-only 权重也不能仅靠修改缓存指针获得等价结果。

---

官方资料：[模型说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [层配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) · [注意力实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py) · [DeepInfer 有界重放说明](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)
