# CuTe 与 CuTe DSL：从 Layout 代数到 GPU Kernel

2026-12-16 · 关联笔记：[GPU Layout 与无 VGPR 架构](gpu_layout_and_vgprless_architecture.md) · [FlashAttention-4](flash_attention_4.md)

**CuTe** 是 NVIDIA CUTLASS 中用于描述张量、线程分工、数据搬运和矩阵计算的一套 C++ 模板抽象。**CuTe DSL** 是嵌入 Python 的领域专用语言，沿用 CuTe 的布局代数与硬件抽象，并通过编译器生成 GPU 代码。

理解它们，可以从一个具体问题开始：**Warp 中的 Lane 3 要取第 2 个值，它应该读哪个地址？这个值能直接交给 MMA 吗？** 前一个问题由布局映射回答，后一个问题还需要知道 MMA 指令规定的操作数分布。

## 1. CUDA、CUTLASS、CuTe 和 Triton 的关系

| 名称 | 定位 | 开发者主要决定什么 |
|---|---|---|
| CUDA | NVIDIA 并行计算平台与编程体系 | 线程、内存、同步、Kernel 调度 |
| cuBLAS | 预实现的线性代数库 | 运算、形状、数据类型和库接口参数 |
| CUTLASS | CUDA Templates for Linear Algebra Subroutines | 如何组合矩阵计算、数据搬运、主循环和 Epilogue |
| CuTe C++ | CUTLASS 3.x 起的核心基础抽象之一，也可单独用于 Kernel | Tensor、Layout、Copy 和 MMA 的映射 |
| CuTe DSL | CUTLASS 4.x 引入的 Python DSL | 用 Python 表达布局、硬件操作和调度策略 |
| Triton | GPU Kernel 语言与编译器 | 经典接口主要描述程序实例对一块张量的操作 |

~~~mermaid
flowchart TD
    A["CUDA C++ 开发"] --> B["CUTLASS 算子组件"]
    A --> C["CuTe C++"]
    B --> C
    C --> D["CUDA C++ 编译工具链"]
    E["Python 开发"] --> F["CuTe DSL"]
    E --> G["Triton"]
    F --> H["CuTe DSL 编译器"]
    G --> I["Triton 编译器"]
    D --> J["NVIDIA GPU 机器码"]
    H --> J
    I --> J
~~~

图中仅展示 NVIDIA 目标。CuTe DSL 与 C++ CuTe 共享编程概念，Python 源码可以经编译器直接降低为 GPU 代码，无需先生成一份 C++ 模板源码。

## 2. 一个 GEMM 中有多少种布局？

对 $C=AB$，以需要通过寄存器提供 MMA 输入的实现为例：

| 阶段 | 需要描述的布局 | 优化目标 |
|---|---|---|
| Global Memory | 行主序、列主序、Leading Dimension | 跨线程合并访存 |
| Global Load | Thread-Value Layout | 满足向量宽度和对齐 |
| Shared Memory | 分块、Padding、Swizzle | 降低 Bank Conflict |
| Register File | 每线程持有的 Fragment | 让数据位于正确的 Lane 和槽位 |
| Tensor Core | MMA A/B Operand Layout | 满足指令约束 |
| Accumulator | MMA C/D Layout | 跨 K 块累加 |
| Epilogue | 输出重排和写回布局 | 转精度、融合操作、合并写回 |

手写 CUDA 时常见如下索引计算：

~~~cpp
int lane = threadIdx.x % 32;
int row = lane / 4;
int col = (lane % 4) * 4;
int offset = row * 128 + col;
~~~

这里把每 4 个 Lane 分为一组，每个 Lane 负责 4 个连续元素，行距为 128。换一种线程分工或内存布局，就要重新推导地址。CuTe 将这两项单独建模，再组合起来。实际硬件也可能用 TMA 绕过通用寄存器搬入 SMEM，或用 TMEM 保存累加结果。

## 3. Layout 是坐标到索引的函数

基本 Layout 由 Shape 和 Stride 组成。对于二维布局 $(M,N):(s_m,s_n)$：

$$
L(i,j)=i s_m+j s_n.
$$

对普通内存 Tensor，偏移量通常以元素为单位。若起始字节地址为 $p$，元素大小为 $w$，则目标字节地址是 $p+wL(i,j)$。

~~~cpp
using namespace cute;
auto row = make_layout(make_shape(4, 8), make_stride(8, 1));
auto col = make_layout(make_shape(4, 8), make_stride(1, 4));
// row(2, 3) == 19
// col(2, 3) == 14
~~~

同一个 4×8 逻辑矩阵的两种存储方式如下。表内数字为元素偏移。

| 布局与行号 | j=0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 行主序 0 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| 行主序 1 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| 行主序 2 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| 行主序 3 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 |
| 列主序 0 | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 |
| 列主序 1 | 1 | 5 | 9 | 13 | 17 | 21 | 25 | 29 |
| 列主序 2 | 2 | 6 | 10 | 14 | 18 | 22 | 26 | 30 |
| 列主序 3 | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 |

改变同一指针上的 Layout 会改变坐标读到的值。若要求每个逻辑坐标的值保持不变，转换存储顺序通常需要实际搬运数据。

## 4. Thread-Value Layout：同样 128 个 FP32，怎样分给 32 个 Lane？

令 $t$ 为 Lane ID，$v$ 为线程内从 0 开始的 Value ID。每个 Lane 拥有 4 个值。

~~~cpp
auto vec   = make_layout(make_shape(32, 4), make_stride(4, 1));
auto strip = make_layout(make_shape(32, 4), make_stride(1, 32));
~~~

| Lane | 连续分配 $4t+v$ | 交错分配 $t+32v$ |
|---|---|---|
| 0 | 0, 1, 2, 3 | 0, 32, 64, 96 |
| 1 | 4, 5, 6, 7 | 1, 33, 65, 97 |
| 2 | 8, 9, 10, 11 | 2, 34, 66, 98 |
| 3 | 12, 13, 14, 15 | 3, 35, 67, 99 |
| 31 | 124, 125, 126, 127 | 31, 63, 95, 127 |

回到开头的问题，Lane 3 的第 2 个值取 $v=1$。两种映射分别得到 13 和 35，对应 FP32 字节偏移 52 和 140。

- **连续分配**适合每线程加载连续 16 字节。满足对齐、类型和编译条件时，可能生成 NVIDIA 的 `LDG.E.128` 或 AMD 对应的 `buffer_load_dwordx4`。
- **交错分配**下，每次固定 $v$，相邻线程读取相邻 FP32，适合分四轮标量合并加载。
- **向量化**关注单线程一次访问几个元素，**合并访存**关注同一指令下多个线程访问哪些内存段。两者可以同时成立。用 ISA 和访存计数器验证实际效果。
- Value ID 是逻辑槽位。低精度元素可能打包到同一个 32 位寄存器，编译器也可能复用寄存器或发生 spill。

## 5. Layout Algebra：复合、分块与层次结构

### 5.1 复合

把线程到逻辑元素的映射记为 $f$，把逻辑索引到内存偏移的映射记为 $g$。最终地址映射为 $h(t,v)=g(f(t,v))$。

~~~cpp
auto result = composition(memory_layout, thread_value_layout);
~~~

CuTe 的复合要求形状与索引域兼容。举例，令 $f(t,v)=4t+v$，$g(k)=2k$。则线程 3 的第 2 个值最终位于元素偏移 $2(4\times3+1)=26$。此时相邻逻辑值在物理内存中间隔两个元素，不能直接沿用连续向量加载的判断。

### 5.2 层次化布局

`((4,8),4):((1,4),32)` 把线程维分成组内编号 $i$ 与组号 $j$，每组 4 个线程，共 8 组。每线程有 4 个值。

$$
L((i,j),v)=i+4j+32v.
$$

令 $t=i+4j$，可知它和前面的交错分配具有相同的偏移，同时保留了线程组结构。这种表示适合描述 MMA Fragment 和多级 Tile。

### 5.3 常见操作

| 操作 | 用途 |
|---|---|
| `composition` | 串联两次映射 |
| `coalesce` | 在保留映射的前提下合并可简化的维度，与硬件合并访存是两个概念 |
| `complement` | 在给定范围内构造补充布局 |
| `logical_divide` | 按 Tile 分解逻辑空间 |
| `zipped_divide` | 将块内维度和块间维度分别归组 |
| `tiled_divide` | 保留块内结构并展开剩余模式 |
| `logical_product` | 按布局复制和扩展 Tile |
| `local_tile` | 给定块坐标提取局部张量 |
| `local_partition` | 按线程等参与者提取分区 |
| `Swizzle` | 重映射地址位，常用于缓解 SMEM Bank Conflict |

## 6. Tensor = Engine + Layout

Engine 提供存储或访问方式，Layout 负责索引。以下 C++ 片段假设 `ptr` 指向有效的设备数组。

~~~cpp
using namespace cute;
auto layout = make_layout(make_shape(Int<128>{}, Int<128>{}),
                          make_stride(Int<128>{}, Int<1>{}));
auto tensor = make_tensor(make_gmem_ptr(ptr), layout);
float x = tensor(2, 3);  // ptr[259]
~~~

`Int<128>{}` 将常量编码到类型中，方便编译期推导。`make_gmem_ptr`、`make_smem_ptr`、`make_rmem_ptr` 分别标记全局、共享和寄存器存储空间。Blackwell TMEM 有专门的地址及访问规则。指针标签本身不会执行数据搬运。

## 7. MMA Atom 与 Copy Atom

### 7.1 从一条 MMA 指令推导 Fragment

以 Ampere 的 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` 为例，32 个线程协作完成 $D_{16\times8}=A_{16\times16}B_{16\times8}+C_{16\times8}$。

| 操作数 | 元素总数 | 每线程元素 | 每线程 32 位操作数寄存器 |
|---|---:|---:|---:|
| A FP16 | 256 | 8 | 4 |
| B FP16 | 128 | 4 | 2 |
| C FP32 | 128 | 4 | 4 |
| D FP32 | 128 | 4 | 4 |

表内是指令接口的寄存器数量。C 和 D 可以复用位置，不能把四列操作数的占用简单相加作为 Kernel 寄存器数。元素总数只能推导数量，具体每个 Lane 持有哪几个矩阵坐标要查指令规范或 MMA Traits。

~~~cpp
using namespace cute;
using Op = SM80_16x8x16_F32F16F16F32_TN;
using Atom = MMA_Atom<Op>;
auto tiled_mma = make_tiled_mma(
    Atom{}, Layout<Shape<_2, _2, _1>>{});
auto thr_mma = tiled_mma.get_slice(threadIdx.x);
// 假设 sA、sB、gC 是与 Tile 兼容的 Tensor
auto tCsA = thr_mma.partition_A(sA);
auto tCsB = thr_mma.partition_B(sB);
auto tCgC = thr_mma.partition_C(gC);
~~~

Atom 及其 Traits 封装硬件操作、形状、类型和线程到操作数的映射。示例沿 M、N 各安排两组 Atom，K 方向一组，形成 4 个 Warp 的协作布局。`partition_A/B/C` 得到每线程的视图。真正的加载、计算和写回还要另外发出。

### 7.2 Copy Atom 与 Tiled Copy

Copy Atom 描述基本搬运操作及源、目的布局约束。Tiled Copy 组织多个线程和多个值协作搬运。

| 指令或机制 | 常见方向 |
|---|---|
| LDG、STS | Global → Register、Register → Shared |
| LDSM / ldmatrix | Shared → Register |
| cp.async | Global → Shared |
| TMA | Global ↔ Shared 等 |
| tcgen05.ld / tcgen05.st | TMEM ↔ Register |

~~~mermaid
flowchart TD
    A["Global Tensor"] --> B["Tiled Copy"]
    B --> C["SMEM 布局"]
    C --> D["按 MMA 输入要求加载"]
    E["MMA Atom 的 A/B 映射"] --> D
    D --> F["寄存器 Fragment"]
    F --> G["Tiled MMA"]
    G --> H["累加器与 Epilogue"]
~~~

判断一次加载能否直接供 MMA 使用，需要比较 Copy 的目的映射与 MMA 输入映射。若两者只差局部索引重解释，可用视图解决。若同一元素需要从 Lane 3 转交 Lane 7，就需要 Shuffle、共享内存重排或改变上游加载方案。

## 8. 从 C++ CuTe 到 Python CuTe DSL

CuTe DSL 让开发者用 Python 组织 Kernel 特化、布局构造和启动逻辑，同时保留对 MMA、Copy、同步和流水线的控制。JIT 编译区只支持部分 Python 语义，使用时要区分编译期对象与设备运行期值。

~~~cpp
// C++ CuTe
auto layout = make_layout(make_shape(Int<128>{}, Int<64>{}),
                          make_stride(Int<64>{}, Int<1>{}));
auto tensor = make_tensor(make_gmem_ptr(ptr), layout);
auto result = composition(layout_a, layout_b);
~~~

~~~python
# CuTe DSL，ptr 为已标记地址空间的 CuTe 指针
import cutlass.cute as cute
layout = cute.make_layout((128, 64), stride=(64, 1))
tensor = cute.make_tensor(ptr, layout)
result = cute.composition(layout_a, layout_b)
~~~

两段代码表达相同的布局意图。C++ 用模板类型传递静态信息，DSL 编译器在特化过程中处理静态形状与参数。Python 便于组织不同 Tile、数据类型与流水线级数的搜索，实际编译成本取决于特化数量和缓存命中情况。

## 9. Vector Add 的三种写法

以下是教学片段，假设输入输出均为连续一维数组、长度 N 为正。省略内存分配、框架张量转换、流管理和测试框架，未在 GPU 上编译验证。

### CUDA C++

~~~cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
~~~

### CuTe DSL

~~~python
import cutlass
import cutlass.cute as cute

@cute.kernel
def add_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
               n: cutlass.Int32):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    i = bid * 256 + tid
    if i < n:
        c[i] = a[i] + b[i]

@cute.jit
def add(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
        n: cutlass.Int32):
    add_kernel(a, b, c, n).launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
    )
~~~

- `@cute.kernel` 定义设备 Kernel。
- `@cute.jit` 标记参与 JIT 编译的函数，这里用于启动 Kernel。
- `cutlass.Constexpr` 可标记编译期参数，例如将固定的 256 改成可特化的块大小。

### 经典 Triton

~~~python
import triton
import triton.language as tl

@triton.jit
def add_kernel(a, b, c, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(a + i, mask=mask, other=0.0)
    y = tl.load(b + i, mask=mask, other=0.0)
    tl.store(c + i, x + y, mask=mask)
~~~

当 BLOCK=256 时，Triton 的一个程序实例描述 256 个逻辑元素。实际线程数由配置及后端决定。上面的 CuTe DSL 明确启动 256 个线程，每个负责一个元素。相同的逻辑分块可以对应不同的物理线程分配。

## 10. 编程模型如何选择

| 维度 | CUDA C++ | CuTe C++ | CuTe DSL | 经典 Triton |
|---|---|---|---|---|
| 主要抽象 | 线程、指针 | Layout、Tensor | Layout、Tensor | Block Tensor |
| 线程分工 | 手工索引 | 显式映射 | 显式映射 | 通常由编译器分配 |
| Shared Memory | 手工管理 | 布局及 Copy 抽象 | 布局及 Copy 抽象 | 通常由编译器管理 |
| 矩阵指令 | Intrinsic、PTX 等 | MMA Atom | MMA 操作与 Atom | 常用 tl.dot |
| 调度 | 手工 | 显式流水线 | 显式流水线 | 编译器和配置参数共同决定 |
| 典型适用场景 | 底层实验与定制 | 复用 C++ 模板组件 | Python 中精细控制 NVIDIA 硬件 | 快速开发块级算法和多后端实验 |

例如 CuTe DSL 可以分别建立线程与线程内值的布局，再用于兼容的 Tiled Copy 构造：

~~~python
thread_layout = cute.make_layout((8, 4), stride=(4, 1))
value_layout = cute.make_layout((1, 4), stride=(4, 1))
~~~

这两行只定义映射，实际加载还要选择 Copy Atom，并检查源、目的张量布局和对齐。Triton 生态中的 Gluon 也能显式表达较底层的布局。比较时要注明使用的接口与后端。

## 11. 编译路径和 TritonGPU IR 的对应关系

下面是面向 NVIDIA 的概念图。不同版本可能合并或拆分若干中间步骤。

~~~mermaid
flowchart TD
    A["Triton Python"] --> B["Triton IR"]
    B --> C["TritonGPU IR"]
    D["CuTe DSL Python"] --> E["CuTe 相关 MLIR 表示"]
    C --> F["LLVM / NVVM 相关降低"]
    E --> F
    F --> G["PTX"]
    G --> H["汇编为 GPU 机器码"]
~~~

| TritonGPU 概念 | CuTe 中可对照的概念 |
|---|---|
| Blocked Encoding | Thread-Value Layout、分块与线程分区 |
| Shared Encoding | SMEM Layout 和 Swizzle |
| Dot Operand Encoding | MMA A/B 操作数布局 |
| MMA Encoding | MMA Atom、Tiled MMA 和累加器布局 |
| ConvertLayout | 视图变换或实际数据重排 |

这是概念对照，无法据此推断两边一定生成相同指令。检查转换开销时，先列出每个元素转换前后的所属线程和槽位，再查看编译结果中是否出现 Shuffle、共享内存读写或额外同步。

## 12. 为什么 FlashAttention-4 适合用 CuTe DSL？

FA4 要同时安排 TMA 预取、异步 tcgen05.mma、TMEM 分配和读写、Softmax 与 Correction 的 Warp 分工，以及反向的 2-CTA MMA。CuTe DSL 让这些调度和布局选择能在 Python 中显式表达。[FA4 论文](https://arxiv.org/abs/2603.05451)报告，相对于传统 C++ 模板方案，编译速度提高 20～30 倍。该指标衡量编译阶段，不能用来估计 Kernel 运行加速比。

阅读 [SM100 Forward 源码](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd_sm100.py) 时，建议追踪同一块分数的生命周期：

1. Q、K 经 TMA 进入哪一块 SMEM？布局如何匹配 MMA？
2. QKᵀ 写入哪些 TMEM 列？哪个同步事件说明结果可读？
3. Softmax Warp 如何把分数载入寄存器，又如何将权重交给 PV？
4. 如果 S 与 P 复用空间，旧值何时可以覆盖？历史输出修正何时完成？

## 13. 对 AMD GPU 和海光 DCU 的启发

可迁移的是布局代数与分层设计。移植到不同 ISA 时，需重新定义操作数布局、Wave 宽度、同步语义和支持的指令。下面是架构设计对照，未假设 CuTe DSL 已有通用 DCU 后端。

| 抽象 | NVIDIA | AMD / DCU 的候选实现 |
|---|---|---|
| 线程组 | Warp | Wavefront，宽度依架构而定 |
| 通用向量存储 | 每线程寄存器 | VGPR |
| 共享存储 | SMEM | LDS |
| MMA Atom | MMA、WGMMA、tcgen05 | MFMA、MMAC 等目标指令 |
| 全局访存 | LDG 等 | buffer_load、global_load 等 |
| 共享访存 | LDS、STS、LDSM | ds_read、ds_write 等 |
| 同步和等待 | Barrier、异步完成机制 | s_barrier、s_waitcnt 等，分别处理协作与等待 |

~~~mermaid
flowchart TD
    A["Python Kernel DSL"] --> B["Tensor 与 Layout Algebra"]
    B --> C["Tiled Copy"]
    B --> D["Tiled MMA"]
    B --> E["Pipeline"]
    C --> F["目标平台访存操作与布局"]
    D --> G["目标平台矩阵指令与操作数布局"]
    E --> H["目标平台同步和等待机制"]
~~~

一个适合验证抽象的实验是固定 GEMM Tile，分别用连续和交错两种 Thread-Value Layout 加载。比较全局访问指令数、LDS Bank Conflict、VGPR 数量、矩阵单元利用率和端到端时间。若向量加载减少了指令但增加了操作数重排，就要把两段成本一起计入。

## 14. 学习顺序与官方资料

| 步骤 | 阅读材料 | 动手验证 |
|---|---|---|
| 1 | [Quickstart](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/00_quickstart.html) · [Layout](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html) | 打印 4×8 行列主序以及 32×4 线程映射 |
| 2 | [Layout Algebra](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html) | 验证嵌套布局、Composition、Divide 与 Product |
| 3 | [Tensor](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/03_tensor.html) | 用不同 Engine 和 Layout 访问同一逻辑 Tile |
| 4 | [MMA Atom](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html) · [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) | 对照指令规范检查每个 Lane 的 A、B、C 坐标 |
| 5 | [CUTLASS 源码](https://github.com/NVIDIA/cutlass) | 追踪 Tiled Copy、Tiled MMA、Partition 和 Swizzle |
| 6 | [CuTe DSL 概览](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) · [API](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute.html) · [限制](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/limitations.html) | 从 Vector Add 过渡到分块矩阵计算 |
| 7 | [FlashAttention CuTe 源码](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute) | 跟踪 TMA、TMEM 与流水线中的一次完整数据交接 |

读任何高性能 Kernel 时，都可以先问三个问题：一个元素存在哪里，哪个线程持有它，下一条硬件指令要求它出现在哪里？三个答案之间的差异决定了哪些搬运可以消除，哪些重排必须保留。
