# 第二课：追踪 BF16 D128 定长前向调用链

目标：从一次 Python 调用，推导该输入在指定源码和硬件条件下选择的模板、tile 和 grid。

源码基线为 `ab3976747404444a6facb2b74c354a9ffbe04475`，设备条件为 gfx936、80 CU。本课是静态源码追踪，没有用 profiler 确认已安装二进制；已安装包的构建提交与源码不同，因此二者不能直接等同。

## 1. 上一课答案

online softmax 将最大值从 m 更新为 m' 时，旧指数贡献统一乘 alpha=exp(m-m')。分母 l 与加权和 u 必须一起缩放。

上一课第二块的 alpha=1/4。若只缩放分母：

```text
错误分子 = 25 + 0.5×30 + 40 = 80
正确分子 = 25×1/4 + 0.5×30 + 40 = 61.25
分母     = 1.5×1/4 + 0.5 + 1 = 1.875
错误输出 = 42.6666667
正确输出 = 32.6666667
```

错误输出甚至超过最大 value=40；对于这里没有 dropout 的标量正权重平均，这已说明结果不可能正确。

## 2. 固定输入，避免同时追踪所有分支

| 属性 | 本课设定 |
| --- | --- |
| Q/K/V | 各自独立分配，contiguous，形状 `(1,1024,8,128)` |
| layout | BSHD |
| dtype | BF16 |
| head | MHA，Q/K/V 均为 8 个 head |
| causal | False |
| dropout / softcap | 0 / 0 |
| window | `(-1,-1)` |
| alibi / sinks | None / None |
| autograd | 关闭，无需反向 |
| 返回值 | 只返回 O |

对应调用形式如下。这是阅读用示例，本课未执行设备计算：

```python
import torch
from flash_attn import flash_attn_func

with torch.no_grad():
    q, k, v = [torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.bfloat16)
               for _ in range(3)]
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
```

Hygon PyTorch 沿用 `torch.cuda` 和 `device="cuda"`。三份独立 Q/K/V 也避免触发 C++ 入口的 Q/K 指针相同处理。

## 3. 调用链地图

```mermaid
flowchart TD
    A[flash_attn_func] --> B[FlashAttnFunc.apply / forward]
    B --> C[_wrapped_flash_attn_forward]
    C --> D[_flash_attn_forward]
    D --> E[flash_attn_cuda.fwd]
    E --> F[C++ mha_fwd]
    F --> G[set_params_fprop]
    G --> H[run_mha_fwd]
    H --> I[run_mha_fwd_ BF16 / 128 / false]
    I --> J[run_mha_fwd_hdim128]
    J --> K[run_flash_fwd_16x64_prefetch]
    K --> L[flash_fwd_kernel_16x64_prefetch]
    L --> M[compute_attn_16x64_prefetch]
    M --> N[compute_attn_1rowblock_16x64_prefetch]
```

这里的绝大部分节点在 CPU 上做参数整理与分派。`<<<grid, threads, smem, stream>>>` 才是设备 kernel 发射点；后面的 `compute_attn_*` 是设备函数。

## 4. Python：补默认值和统一接口

阅读 [flash_attn_func](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/flash_attn/flash_attn_interface.py#L1656)、[FlashAttnFunc.forward](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/flash_attn/flash_attn_interface.py#L1094)、[_flash_attn_forward](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/flash_attn/flash_attn_interface.py#L75)。

对当前输入逐项代入：

- `softmax_scale=None` 被补成 `128**(-0.5)`，约 0.08838835。
- D128 已是 8 的倍数，不需要 padding。
- 最后一维 stride=1，`maybe_contiguous` 不复制数据。
- 无梯度，不保存用于 backward 的 tensor。
- Q/K/V head 数为 8、序列长度为 1024，不触发 API 顶部的长序列 K padding 分支。
- 对支持 custom op 的 PyTorch，wrapper 经过 `torch.ops.flash_attn._flash_attn_forward`；注册的实现再调用扩展。

`import flash_attn_2_cuda as flash_attn_cuda` 只是扩展模块命名。其 C++ 绑定 [m.def("fwd", &mha_fwd)](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/flash_api.cpp#L3116) 把 Python `.fwd` 对应到 C++ `mha_fwd`。

## 5. C++：检查参数并构造 Flash_fwd_params

阅读 [mha_fwd 入口](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/flash_api.cpp#L980)。

入口会检查 dtype、device、shape 和末维 stride，并分配输出以及 softmax LSE。当前 QK/V 维度相同，不进入 MLA 分支；定长入口中所示 HG 前向提前分派条件针对 D16，当前 D128 不命中。不要把 varlen、paged、backward 中的 HG 条件直接套到这个入口。

随后 [set_params_fprop](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/flash_api.cpp#L647) 将 tensor 描述转换成设备可用的指针、stride 和标量：

| 参数 | 本例取值 |
| --- | --- |
| b / h / h_k | 1 / 8 / 8 |
| seqlen_q / seqlen_k | 1024 / 1024 |
| d / d_value | 128 / 128 |
| q_row_stride | 8×128=1024 个元素 |
| q_head_stride | 128 个元素 |
| q_batch_stride | 1024×8×128=1048576 个元素 |
| is_bf16 / is_fp8 | true / false |
| cu_seqlens_q / cu_seqlens_k | nullptr / nullptr |
| num_splits | 结构体清零后为 0，本路径未启用 split |
| scale_softmax | 1/√128 |
| scale_softmax_log2 | `(1/√128)×log2(e)` |
| params.p_dropout | 1，即保留概率 |

stride 的单位是元素，不是字节。连续 BSHD 中，`Q[b,s,h,d]` 的元素偏移为：

```text
b×1048576 + s×1024 + h×128 + d
```

完整 score/probability 矩阵不会因为这次普通调用而分配；接口内部仍分配较小的 LSE 和 RNG 状态等辅助 tensor。因此“无大矩阵中间结果”不等于“完全没有辅助分配”。

## 6. 运行时参数怎样变成编译期模板

[run_mha_fwd](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/flash_c_api.cpp#L96) 位于 `flash_c_api.cpp`。当前不是 FP8，经过 `FP16_SWITCH`、`HEADDIM_SWITCH` 和 `BOOL_SWITCH`，选出：

```cpp
run_mha_fwd_<hytlass::bfloat16_t, 128, false>(params, stream);
```

这是运行时选择已经编译好的模板特化，不是每次调用重新编译。

对应的 [自动生成实例文件](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/f16fwd/flash_fwd_hdim128_bf16_sm80.cu) 转调 `run_mha_fwd_hdim128<hytlass::bfloat16_t,false>`。文件名中的 `sm80` 是保留的命名，不能单凭它认定这是 NVIDIA 执行路径。

## 7. 代入调度条件，确定 tile

阅读 [run_mha_fwd_hdim128](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/flash_fwd_launch_template.h#L465)。在 gfx936 分支，代码先按 M=64 估算 block 数：

```text
mblocks = ceil(1024 / 64) = 16
候选 block 数 = h × b × mblocks = 8 × 1 × 16 = 128
阈值 = 4 × sm_count = 4 × 80 = 320
```

因为 128<320，选择：

```cpp
Flash_fwd_kernel_16x64_prefetch_traits<
    128,  // HeadDim
    64,   // BlockM：每个 block 负责的 Q 行数
    64,   // BlockN：每轮处理的 K/V 行数
    4,    // wave 数
    hytlass::bfloat16_t,
    3,    // kStages，具体流水线用途后续展开
    false // 不启用 skip softmax
>
```

在该 [traits](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/kernel_traits.h#L964) 中，`kNThreads=kNWarps*64`，因此每个 block 为 256 线程。`16x64` 的函数名不等于 BlockM=16：实际 thread block tile 必须看 traits。

选择更小 BlockM 的合理解释是保留更多独立 block，增加覆盖 CU 的机会。这里的 `4×CU` 是代码使用的启发式阈值，不是硬件 occupancy 的计算公式，也不是保证最优的证明。

## 8. Launch 参数与一个 block 的工作

阅读 [run_flash_fwd_16x64_prefetch](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/flash_fwd_launch_template.h#L251)。本例是 noncausal：

```text
grid = (ceil(1024/64), heads, batch) = (16,8,1)
block threads = 256
总 block 数 = 128
```

当前 traits 的 K/V LDS layout 各覆盖 8192 个 BF16 元素；`kLongContext=false` 时取二者最大值，故该 launch 请求的动态 LDS 为 16384 字节（16 KiB）。不要把这个值扩大解释为整个 kernel 的寄存器或总资源开销。

本例序列长度整除 tile、D 正好为 128，且没有其他功能，选中的模板开关为：

```text
Is_dropout=false, Is_causal=false, Is_local=false, Has_alibi=false
Is_even_MN=true, Is_even_K=true, Is_softcap=false, Return_softmax=false
```

这些编译期常量使编译器能够裁剪对应的可选逻辑，降低通用处理成本。

发射 `flash_fwd_kernel_16x64_prefetch` 后，设备函数 [compute_attn_16x64_prefetch](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/flash_fwd_kernel.h#L9030) 对 noncausal 输入取：

```text
m_block = blockIdx.x
head    = blockIdx.y
batch   = blockIdx.z
```

例如 block `(2,3,0)` 负责 batch 0、head 3、query 行 128～191。它内部循环遍历 16 个 K/V tile，完成该组 query 的全部 key 累加，再归一化、写出。

这里每个 block 包含 64×128 的输出元素，由 256 个线程共同完成。线程并非简单地一人负责一整行；具体 lane 和矩阵片段布局是下一课的重点。

最终进入 [compute_attn_1rowblock_16x64_prefetch](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/csrc/flash_attn_cutlass/src/flash_fwd_kernel.h#L3149)。能在其中看到上一课的 `softmax_rescale_o`、PV 计算及最终 `normalize_softmax_lse`，同时也多出了预取和指令调度。

## 9. 为什么不能把这个结论套到所有 BF16 D128

如果只把序列长度改为 4096：候选 block 数为 8×ceil(4096/64)=512，已不小于 320，BlockM 选择会变成 128。

而在当前源码中，这条较大 tile 分支还进入 `run_flash_fwd_fixed_shift_guarded`，可能涉及边界检查和附加 kernel。因此不能只说“长度变大，kernel 名不变、只多循环几次”。是否满足条件、模板是什么、发射几个 kernel，都必须逐层确认。

本例也不能直接代表 varlen、paged KV、FP8、反向或所有 GQA 场景。

## 10. 阅读检查与下一课问题

本课逐项核对了 Python、C++、实例文件、launch、traits 和设备入口，未修改算子源码、未编译，也未采集 GPU trace。

复习时应该能够回答：

1. Python `.fwd` 对应哪个 C++ 函数？
2. dtype、D 和 causal 如何选择模板？
3. 为什么本例 BlockM=64？
4. 每个 block 负责哪些输出？为什么 grid 没有 K tile 维度？
5. `sm80`、`16x64`、`p_dropout` 这些名字各有什么容易误读的地方？

下一课思考题：如果把每个 K tile 也拆成独立 block，并让它们同时计算同一批 query，最终要合并哪些统计量，为什么不能直接相加各自归一化后的输出？这会连接 online softmax、线程分工与后续 Split-KV。
