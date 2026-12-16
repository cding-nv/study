# FlashAttention-4：Blackwell 上的算法与 Kernel 流水线协同设计

整理于 2026-12-16 · [MLSys 2026 论文](https://proceedings.mlsys.org/paper_files/paper/2026/hash/ae8b0b5838ba510daff1198474e7b984-Abstract-Conference.html) · [论文全文](https://arxiv.org/html/2603.05451v1) · [官方仓库](https://github.com/Dao-AILab/flash-attention)

截至整理日，Dao 团队公开论文系列的最新一代为 **FlashAttention-4（FA4）**。算法代际与 Python 包版本号分开看。论文 *Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling* 关注一个问题：当 Tensor Core 吞吐翻倍，指数单元和共享内存带宽却没有同步增长，怎样让矩阵计算持续运行？

**前向重点是提高指数吞吐、减少历史输出重缩放，并用 TMEM 解耦各阶段。反向重点是减少 SMEM 流量和 dQ 原子归约。** FA4 仍计算稠密注意力，未通过丢弃 token 降低计算量。浮点近似与运算顺序会影响逐位结果。

## 1. 四代算法的演进

| 版本 | 代表硬件 | 主要手段 | 主要瓶颈 |
|---|---|---|---|
| [FA1](https://arxiv.org/abs/2205.14135)，2022 | A100 | 分块、Online Softmax、反向重算，避免把完整注意力矩阵写回 HBM | HBM 流量与中间存储 |
| [FA2](https://arxiv.org/abs/2307.08691)，2023 | A100 | 沿序列增加并行度，Sliced-Q 让 Warp 各自负责输出行，推迟归一化 | SM 利用率、跨 Warp 通信 |
| [FA3](https://arxiv.org/abs/2407.08608)，2024 | H100 | TMA、WGMMA、Warp 专门化、矩阵计算与 Softmax 重叠、FP8 | 流水线空闲 |
| [FA4](https://arxiv.org/abs/2603.05451)，2026 | B200、GB200 | 混合 Exp2、条件重缩放、TMEM、2-CTA MMA | 指数吞吐、片上带宽与数据依赖 |

## 2. 为什么只有少量 Exp，却可能比 GEMM 更慢？

以一个有效的 $M\times N$ 分数块为例，令 Q/K 和 V 的头维度均为 $D$。省略掩码与缩放，计算为 $S=QK^T$、$P=\mathrm{softmax}(S)$、$O=PV$。下文分块算法中的 $P$ 特指尚未除以行和的指数权重。

| 操作 | 主要执行资源 | M=N=D=128 时的工作量 |
|---|---|---:|
| QKᵀ | Tensor Core | 4,194,304 FLOPs |
| RowMax、RowSum | 通用算术与必要的线程间归约 | 各约 16,384 次操作 |
| Exp2 | MUFU，部分用 FP32 FMA | 16,384 次 |
| PV | Tensor Core | 4,194,304 FLOPs |
| 历史输出缩放 | 通用算术及累加器读写 | 最多 16,384 次乘法 |

按一次 FMA 计两次浮点运算，每个分数对应的矩阵工作量为

$$
\frac{2MND+2MND}{MN}=4D.
$$

| D | 32 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|
| 每次 Exp 对应的 GEMM FLOPs | 128 | 256 | 512 | 1024 | 2048 |

若矩阵吞吐为 $F$ FLOP/s，指数吞吐为 $E$ 次/s，理想重叠下的耗时下界为 $\max(4MND/F,MN/E)$。当 $F/E>4D$，指数阶段比两次矩阵乘法合计更耗时。这个模型忽略搬运、归约和同步，只用于判断优化方向。对 MLA 等头维度不同的情况，比例改为 $2(D_{QK}+D_V)$。

从 H100 SXM 到 B200，典型稠密 BF16 峰值约从 989 增至 2250 TFLOPS，HBM 带宽约从 3.35 增至 8 TB/s。片上指数单元和 SMEM 带宽的增长相对滞后。具体峰值随产品配置而异，分析时要统一稀疏性、频率和设备范围。详见[论文第 2、3 节](https://arxiv.org/html/2603.05451v1)。

## 3. 混合 Exp2：让 FMA 分担指数计算

论文第 3.1.3 节将同一行约 **10%～25%** 的元素交给多项式，其余使用硬件 `MUFU.EX2`。两条路径处理不同元素，最终按原布局提供给 PV。

~~~mermaid
flowchart TD
    A["一行分数"] --> B["75%～90% 硬件 MUFU.EX2"]
    A --> C["10%～25% 范围缩减"]
    C --> D["FP32 FMA 多项式与指数位重构"]
    B --> E["分块权重 P"]
    D --> E
~~~

令 $n=\lfloor x\rfloor$、$r=x-n$，则 $0\le r<1$，并且

$$
2^x=2^n2^r\approx 2^n(1+c_1r+c_2r^2+c_3r^3).
$$

整数部分可利用 IEEE 754 指数位构造，小数部分用 Horner 法计算。下面仅展示正常数范围内的原理，系数由近似误差目标决定。

~~~cpp
// 示意代码。要求 -126 <= n <= 127，且 x 有限。
int n = __float2int_rd(x);
float r = x - float(n);
float p = fmaf(c3, r, c2);
p = fmaf(p, r, c1);
p = fmaf(p, r, 1.0f);
return __int_as_float((n + 127) << 23) * p;
~~~

实际实现还要处理下溢、掩码产生的负无穷和舍入。论文使用 Sollya 选择系数，并用位操作优化重构。软件路径增加临时寄存器、寄存器带宽和依赖链长度，比例过高可能导致 spill。

**论文表 2** 在 $[0,1)$ 上抽样 400 万次，以 FP64 为参考。

| 方法 | FP32 最大相对误差 | 转 BF16 后最大相对误差 |
|---|---:|---:|
| MUFU.EX2 | 1.41e-7 | 3.89e-3 |
| 三阶多项式 | 8.77e-5 | 3.90e-3 |
| 四阶多项式 | 3.05e-6 | 3.89e-3 |
| 五阶多项式 | 1.44e-7 | 3.89e-3 |

BF16 舍入主导了这项测试的误差。该结论仅覆盖单次指数测试，完整 Attention 仍需验证输出、行归一化统计量和梯度。

## 4. 条件重缩放：何时可以保留旧基准？

传统 Online Softmax 对每行维护最大值 $m$、指数和 $\ell$ 和未归一化输出向量 $U$。把分数乘以 $\log_2 e$，以下统一使用以 2 为底的指数。

$$
m'=\max(m,\max S_j),\quad \alpha=2^{m-m'},\quad P_j=2^{S_j-m'}
$$

$$
\ell'=\alpha\ell+\sum P_j,\qquad U'=\alpha U+P_jV_j,\qquad O=U_{\rm final}/\ell_{\rm final}.
$$

重缩放 $U$ 要读写一整行向量。关键观察是对任意公共基准 $b$，分子和分母中的 $2^{-b}$ 可以约掉。

$$
\frac{\sum_i 2^{s_i-b}v_i}{\sum_i 2^{s_i-b}}
=\frac{\sum_i 2^{s_i}v_i}{\sum_i 2^{s_i}}.
$$

因此可以把 $m$ 改为**当前缩放基准**。仅当新块最大值比基准高出阈值时才整体换基准。论文第 3.1.4 节的典型阈值为 8，对应 $2^8=256$。若直接使用自然指数，等效阈值为 $8\ln 2$。

| KV 块 | 块最大值 | 传统基准 | 条件基准 | 条件重缩放 |
|---|---:|---:|---:|---|
| 0 | 10 | 10 | 10 | 初始化 |
| 1 | 11 | 11 | 10 | 否 |
| 2 | 13 | 13 | 10 | 否 |
| 3 | 15 | 15 | 10 | 否 |
| 4 | 17 | 17 | 10 | 否 |
| 5 | 19 | 19 | 19 | 是 |
| 6 | 20 | 20 | 19 | 否 |

示例中有效重缩放从 6 次减至 1 次。比较对象始终是上次实际使用的基准，所以第 5 块比较的是 19 与 10。

~~~python
# 单个 query 行的伪代码。分数已缩放到 log2 域，屏蔽位置为 -inf。
base, denom, acc = None, 0.0, zeros(dv, dtype=float32)
for scores, V in blocks:
    peak = max(scores)
    if peak == -inf:
        continue
    if base is None:
        base = peak
    elif peak - base > 8.0:
        alpha = exp2(base - peak)
        acc *= alpha
        denom *= alpha
        base = peak
    p = exp2(scores - base)
    acc += p @ V
    denom += sum(p)

# 此处约定全掩码行输出零，实际遵循框架约定。
out = acc / denom if denom else zeros_like(acc)
lse = (base + log2(denom)) * log(2.0) if denom else -inf
~~~

如果只跳过历史输出缩放、仍用新最大值计算当前权重，就会混用两个基准。实现还要检查低精度 P 能否容纳大于 1 的值，以及逐行条件能否真正省掉 Warp 级读写。
 
## 5. TMEM 如何改变数据路径

Hopper 的 WGMMA 把累加结果写入寄存器。Blackwell 每个 SM 增加 256 KiB Tensor Memory，按 32 列（16 KiB）粒度管理。典型 MMA 的 M 维从 64 扩大到 128。一个 128×128 的 FP32 累加器占 64 KiB，两个就占 128 KiB。把累加器放到 TMEM 可以缓解寄存器压力，但需要规划容量、生命周期和同步。

~~~mermaid
flowchart TD
    A["HBM 中的 Q、K、V"] -->|TMA| B["SMEM"]
    B --> C["tcgen05.mma 计算 QKᵀ"]
    C --> D["TMEM 分数 S"]
    D -->|tcgen05.ld| E["寄存器中做 Softmax"]
    E -->|tcgen05.st| F["TMEM 权重 P"]
    E --> G["缩放因子"]
    G --> H["Correction 更新历史累加器"]
    I["TMEM 历史 U"] --> H
    F --> J["tcgen05.mma 累加 PV"]
    H --> J
    B -->|V| J
    J --> K["TMEM 新 U"]
~~~

| 存储 | 访问与管理方式 | 典型用途 |
|---|---|---|
| Register File / VGPR | 线程使用，主要由编译器分配 | 通用 ALU 运算、行统计和临时量 |
| SMEM / LDS | CTA 内共享，显式规划布局 | 缓冲 Q、K、V，重排数据 |
| TMEM | Warp 协作访问，显式分配与释放 | 矩阵累加器、S 和 P 的交接 |

Softmax 仍需把分数载入寄存器。TMEM 分担了矩阵结果存储，通用寄存器仍负责向量计算。部分块缩放 MMA 还通过 TMEM 布局提供缩放因子，不能据此推断每种芯片都存在独立的 Scale Memory SRAM。参见 [PTX Tensor Memory 文档](https://docs.nvidia.com/cuda/parallel-thread-execution/) 和[片上布局笔记](gpu_layout_and_vgprless_architecture.md)。

## 6. Warp 分工和流水线

FA4 前向利用 TMEM 在不同 Warp 组之间传递数据。论文方案让两个 S 块分别与对应的 P 复用空间，启动时可先发出两次 QKᵀ。覆盖 S 之前必须确保相应分数已经读出。

| 角色 | 工作 | 必须等待的条件 |
|---|---|---|
| Load Warp | 用 TMA 预取 Q、K、V | 目标 SMEM 缓冲已释放 |
| MMA Warp | 发射异步 QKᵀ 和 PV | 操作数就绪，目标累加器可写 |
| 两组 Softmax Warpgroup | 分别读 S，求最大值、指数、转换精度、求行和 | 对应的 QKᵀ 完成 |
| Correction Warpgroup | 必要时修正历史 U | 缩放因子和历史累加器就绪 |
| Epilogue | 最终归一化、转换和写回 | 最后一块累加与行统计结束 |

**重叠发生在多个块和不同执行单元之间。** 例如 Softmax 组处理第一块分数时，Tensor Core 可计算第二块 QKᵀ，TMA 可预取后续数据。独立的 Correction 组能与部分 Softmax 工作重叠。同一输出的 PV 累加仍要等历史 U 完成修正。上图表达数据依赖，具体 Warp 数量与时序由内核配置决定。

## 7. 反向的 2-CTA MMA

设两个线程块分别计算 C₀=A₀B 和 C₁=A₁B。独立执行时，两边可能重复暂存 B。Blackwell 的 `tcgen05.mma.cta_group::2` 允许同一 Cluster 中的 CTA 对共同执行一次 MMA。

~~~mermaid
flowchart TD
    B["共享操作数 B"] --> C["CTA 0 暂存一半"]
    B --> D["CTA 1 暂存另一半"]
    C --> E["协作 MMA"]
    D --> E
    E --> F["CTA 0 TMEM"]
    E --> G["CTA 1 TMEM"]
~~~

论文第 3.2.3 节利用这种分工减少 SMEM 流量，并重新组织 dQ 的部分和，使相关原子归约次数减半。这个比例只对应特定的 dQ 归约，不能推导出整个反向加速两倍。代价包括成对调度、同步和统一的 TMEM/MMA 协作模式。

## 8. CuTe DSL 源码阅读路线

FA2、FA3 主要使用 CUDA C++ 模板。FA4 通过嵌入 Python 的 CuTe DSL 表达布局、异步指令和流水线。论文报告相对传统 C++ 模板方案编译提速 20～30 倍。这个数字衡量编译时间。

| 官方源码 | 阅读重点 |
|---|---|
| [interface.py](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/interface.py) | 从输入形状、精度和掩码追踪内核选择 |
| [flash_fwd_sm100.py](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd_sm100.py) | 找到 Warp 分工、TMEM 分配和同步点 |
| [softmax.py](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/softmax.py) | 跟踪缩放基准、行和、指数计算 |
| [utils.py](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/utils.py) | 检查底层数学与布局辅助函数 |
| [flash_bwd_sm100.py](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_bwd_sm100.py) | 对照 dQ、dK、dV 的数据依赖与归约 |

链接跟随主分支。复现实验时应记录具体 commit 和工具链版本。

## 9. 性能与后续的 MXFP8 扩展

| 来源 | 场景 | 报告峰值 |
|---|---|---:|
| [FA4 原论文](https://arxiv.org/abs/2603.05451) | B200 BF16 前向 | 1613 TFLOPS，约 71% 利用率 |
| [PyTorch 低精度扩展](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/) | MXFP8 前向 | 2850 TFLOPS |
| 同上 | MXFP8 反向 | 2000 TFLOPS |

原论文在所测配置下，相对 cuDNN 9.13 最高加速 1.3 倍，相对 Triton 基线最高加速 2.7 倍。MXFP8 扩展在前向和反向引入块缩放，需要同时考虑缩放因子生成、布局和访问成本。不同精度和形状下的峰值不能直接相除作为部署加速比。

## 10. 在 AMD GPU 或海光 DCU 上如何验证

以下是移植实验建议，尚无目标设备实测数据。

| 优先级 | 实验 | 判断依据 |
|---|---|---|
| 高 | 比较每块重缩放、仅最大值变化时缩放、阈值缩放 | 实际跳过比例、向量指令数、累加器流量、输出误差 |
| 高 | 分别测 v_exp_f32、v_fma_f32 及混合指令流，扫描 0%、10%、15%、25% 软件比例 | 是否共享发射或执行资源，VGPR、spill、吞吐是否改善 |
| 高 | 调整 MMAC 与 Softmax 重叠、LDS 布局及缓冲级数 | 矩阵单元利用率、LDS bank conflict、等待周期、occupancy |
| 中 | 单独分配 Wave 负责 Correction | 与节省的工作量相比，额外同步和通信是否划算 |
| 依硬件而定 | MXFP8、专用累加存储、跨 CTA 协作 | 检查 ISA、数据布局和硬件支持，再选择等价实现 |

建议先固定 batch、序列长度、掩码与精度，逐项开启优化。用 FP32 参考核对输出及 LSE，覆盖全掩码行、极端分数、阈值边界、尾块和长序列。训练还应验证 dQ、dK、dV。预热后同时记录延迟中位数、尾延迟与硬件计数器。

**Prefill 和 Decode 分开测。** 长序列 Prefill 更容易暴露矩阵与指数吞吐不匹配。小批量 Decode 往往受 KV Cache 读取限制。对 MLA Decode，先检查 KV 带宽、SplitKV 并行度、归约开销和图回放收益，再判断 Softmax 优化能缩短多少端到端延迟。

## 11. 后续研究方向（推测）

截至整理日，未查到官方 FA5 论文。以下问题适合用于后续架构评估。

- 如果专用单元融合 RowMax、Exp、RowSum 和重缩放，能否同时减少同步与中间数据搬运？
- 矩阵输出能否直接供向量单元消费？哪些布局转换仍需显式执行？
- 对 Q、K、V、P 分别采用 MXFP8、FP4 或更高精度时，缩放与异常值处理要付出多少代价？
- 编译器能否根据序列长度、头维度和硬件吞吐自动选择 Tile、Warp 分工和指数模拟比例？
- 累加器、缩放因子和行统计量的生命周期与带宽需求，是否值得为其配置不同的片上存储？

评价新方案时，先从每个有效分数需要多少矩阵运算、指数运算和片上读写入手，再用实测确认究竟哪个阶段限制了吞吐。
