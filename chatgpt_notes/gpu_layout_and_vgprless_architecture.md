# GPU / AI 加速器 Layout：从 Global Memory 到矩阵计算单元

本文整理此前关于 Blocked Layout、Shared Layout、Dot Operand Layout、MMA Accumulator Layout、Global-to-LDS、LDS-to-VGPR 的讨论，重点分析没有通用 VGPR、以 LDS/SRAM 为主要可寻址存储的硬件如何解决 Layout 问题。

说明：以下小矩阵、4 lane、4 bank 和示意 ISA 均为教学模型，不代表任何特定芯片的真实映射。AMD 指令支持与同步语义需按目标 ISA 核实。

## 1. Layout 的本质

Layout 描述逻辑 tensor 元素与物理资源之间的映射，不改变矩阵数学内容。
- Blocked Layout：逻辑元素到 CTA/warp/lane/register 的映射，便于通用计算、合并访存及向量化。
- Shared Layout：逻辑元素到 LDS 字节地址的映射，兼顾 bank conflict、宽读写和 tile 共享。
- Dot Operand Layout：逻辑元素到矩阵指令要求的输入 fragment 的映射。
- MMA Accumulator Layout：逻辑输出元素到累加器 fragment 的映射。

传统 GPU 的典型数据流：

```text
Global Memory
  | buffer_load
  v
VGPR (Blocked)
  | ds_write
  v
LDS (Shared)
  | ds_read
  v
VGPR (Dot Operand)
  | MMAC / MFMA
  v
Accumulator (MMA Layout)
  | convert_layout (if needed)
  v
VGPR (Blocked)
  | buffer_store
  v
Global Memory
```

并非所有算子都经过全部阶段。Layout conversion 可以是纯编译期重命名、lane 内重排、跨 lane shuffle 或 LDS 搬运；跨 wave 通常需要共享存储及同步。

## 2. 用 4×4 FP32 GEMM 理解四种 Layout

假设 4 个 lane，A、B、C 都是 4×4，Global Memory 为 row-major。

```text
A =
a00 a01 a02 a03
a10 a11 a12 a13
a20 a21 a22 a23
a30 a31 a32 a33
```

### 2.1 Blocked Layout

| Lane | v0 | v1 | v2 | v3 |
|---|---|---|---|---|
| 0 | a00 | a01 | a02 | a03 |
| 1 | a10 | a11 | a12 | a13 |
| 2 | a20 | a21 | a22 | a23 |
| 3 | a30 | a31 | a32 | a33 |

教学用 Triton encoding：

```mlir
#blocked = #ttg.blocked<{
  sizePerThread = [1, 4],
  threadsPerWarp = [4, 1],
  warpsPerCTA = [1, 1],
  order = [1, 0]
}>
```

每个 lane 读取连续 16 字节，有机会使用 buffer_load_dwordx4。真实 GPU 的 wave size 与 tile 参数不同；向量化还取决于对齐、mask 和编译器分析。

### 2.2 Dot Operand Layout

假设矩阵单元要求 A 按列、B 按行分布：

| Lane | A fragment | B fragment |
|---|---|---|
| 0 | a00 a10 a20 a30 | b00 b01 b02 b03 |
| 1 | a01 a11 a21 a31 | b10 b11 b12 b13 |
| 2 | a02 a12 a22 a32 | b20 b21 b22 b23 |
| 3 | a03 a13 a23 a33 | b30 b31 b32 b33 |

A 的 lane 0 从全局内存直接读取时地址为 base+0、16、32、48，不能用一条普通 128-bit 连续 load。跨 lane 仍可能 coalesce，但单 lane 向量化受到限制。

Triton dot operand encoding 的 opIdx 区分 A/B，parent 指向 MMA encoding，kWidth 描述与 K 维组织相关的参数；真实 fragment 由硬件决定。

### 2.3 Shared Layout

利用 LDS 进行跨 lane 重排：先按行写入，再按列读取。普通 row-major 地址为 offset = 4*m+k（元素单位）。如果有 4 个 bank，每个 bank 宽 4 字节，则 bank = offset % 4。

若同一周期需要读一列的四个不同元素，它们落入同一 bank。可用 XOR swizzle：

```cpp
offset = 4*m + (k ^ m); // 仅适用于这个 4×4 示例
```

LDS 物理内容：

```text
          bank0 bank1 bank2 bank3
row 0     a00   a01   a02   a03
row 1     a11   a10   a13   a12
row 2     a22   a23   a20   a21
row 3     a33   a32   a31   a30
```

每一列的逻辑元素均分布于四个 bank。更一般的 Triton swizzle 示例：

```cpp
phase = (row / perPhase) % maxPhase;
swizzled_col = ((col / vec) ^ phase) * vec + col % vec;
```

必须同时评估读写指令的实际分组、bank 宽度、端口和广播行为，不能仅凭逻辑矩阵断言真实硬件无冲突。

### 2.4 MMA Accumulator Layout

假定每个 lane 持有 2×2 输出 fragment：

| Lane | 输出 fragment |
|---|---|
| 0 | c00 c01 c10 c11 |
| 1 | c02 c03 c12 c13 |
| 2 | c20 c21 c30 c31 |
| 3 | c22 c23 c32 c33 |

K tile 迭代时直接使用 accumulator 继续累加。最终可以转为每 lane 一行的 blocked layout，以实现宽 global store；转换是否值得需比较实际成本。

## 3. buffer_load 的宽度

| 指令 | 每 lane 字节数 |
|---|---:|
| buffer_load_ubyte / sbyte | 1 |
| buffer_load_ushort / sshort | 2 |
| buffer_load_dword | 4 |
| buffer_load_dwordx2 | 8 |
| buffer_load_dwordx3 | 12 |
| buffer_load_dwordx4 | 16 |

Wave64 全活跃时，dwordx4 共请求 1024 B，不等于一次硬件 memory transaction。宽 load 降低指令数量，但实际性能取决于 coalescing、alignment、寄存器存活区间、cache 和流水线。BF16 每 16B 包含 8 个元素。

## 4. Global Memory → LDS

### 4.1 经过 VGPR

```asm
buffer_load_dwordx4 v[4:7], v0, s[0:3], 0 offen
s_waitcnt vmcnt(0)
ds_write_b128 v1, v[4:7]
s_waitcnt lgkmcnt(0)
```

v0 是每 lane 的全局字节偏移，v1 是每 lane 的 LDS 字节地址，v[4:7] 为数据。每 lane 可独立指定目的地址，因此容易实现 swizzle。

### 4.2 Direct-to-LDS

传统 GFX9 风格示意：

```asm
s_mov_b32 m0, s4
buffer_load_dword v0, s[0:3], 0 offen lds
s_waitcnt vmcnt(0)
```

简化语义：global_addr = buffer_base + v0[lane]；lds_addr = M0 + lane_id * 4。省略了其他偏移、边界、目标架构特有语义。LDS 地址规则受硬件限制，可以调整源地址实现部分重排。较新架构存在更宽的 direct-to-LDS 形式，但具体指令名称、宽度、地址规则和 wait counter 必须核查目标 ISA，不应把某一代 AMD GPU 的特性直接套用到其他硬件。

直接搬运省去中转数据 VGPR 和显式 ds_write，但窄 direct load 未必快于宽 global load + 宽 LDS write。

## 5. LDS → VGPR

普通 ds_read 可以直接读到 VGPR：

```asm
ds_read_b128 v[4:7], v0
s_waitcnt lgkmcnt(0)
```

每 lane 读取连续 16B。若 LDS 为 row-major 而目标是每 lane 一列，可使用：

```asm
ds_read_b32 v4, v0 offset:0
ds_read_b32 v5, v0 offset:16
ds_read_b32 v6, v0 offset:32
ds_read_b32 v7, v0 offset:48
s_waitcnt lgkmcnt(0)
```

也可考虑 ds_read2_b32（其 offset 编码单位需按 ISA 核实）。如果 LDS 已经按列存放，可直接用宽 ds_read，但写入可能变贵。部分硬件提供专用 transpose read，例如 AMD CDNA4 的 ds_read_b64_tr_b16，用于特定 fragment 重排。跨 wave 的生产者/消费者还需要适当的 barrier；waitcnt 不等同于跨 wave barrier。

---

## 6. 重点问题：对于没有寄存器 VGPR 的硬件设计，只有 LDS，这种 Layout 问题怎么解决？

### 6.1 核心结论

没有程序员可见的 VGPR，不代表物理硬件完全没有寄存器。流水线 latch、FIFO、operand buffer、PE accumulator 等通常仍然存在。如果连这些都没有，矩阵累加必须频繁读写 SRAM，吞吐和功耗会成为严重瓶颈。

没有通用 VGPR 后，Layout 从「元素归哪个 lane/register」变为「元素存在哪个 SRAM bank/row，以什么顺序、通过哪个端口、在哪个周期送给哪个计算单元」。

```text
传统 GPU:
HBM -> VGPR -> LDS -> VGPR -> MMAC -> Accumulator

Scratchpad-centric accelerator:
HBM -> DMA -> Banked SRAM
                | 
       Address Generator / Operand Fetch
                |
       Routing / Transpose / Broadcast
                |
            Matrix Engine
                |
       PE Accumulator / Accumulator SRAM
```

数据重排没有消失，只是由寄存器重排转移到 DMA、SRAM 地址映射、operand routing 与调度。

### 6.2 4×4 计算阵列示例

假设：
- 16 个 PE，PE(m,n) 保存 C[m,n] 的累加值（output stationary）。
- A、B 各有独立 4 bank SRAM，每 bank 每周期能读一个 FP32；若共用一块只有 4 个单读端口的 SRAM，则无法同时提供 8 个元素，必须增加端口、分区或预取。
- 每次 K 迭代需要 A 的一列和 B 的一行。

```text
              b00     b01     b02     b03
               |       |       |       |
a00 --------> PE00    PE01    PE02    PE03
a10 --------> PE10    PE11    PE12    PE13
a20 --------> PE20    PE21    PE22    PE23
a30 --------> PE30    PE31    PE32    PE33
```

上图是 k=0 的逻辑广播，不是严格的 systolic 时序。每个 PE 执行 acc[m,n] += A[m,k]*B[k,n]。

| k | A 的读取 | B 的读取 |
|---|---|---|
| 0 | a00 a10 a20 a30 | b00 b01 b02 b03 |
| 1 | a01 a11 a21 a31 | b10 b11 b12 b13 |
| 2 | a02 a12 a22 a32 | b20 b21 b22 b23 |
| 3 | a03 a13 a23 a33 | b30 b31 b32 b33 |

每周期理想输入为 8 FP32，即 32B；16 次 MAC，即 32 FLOP（以乘加为两个 FLOP）。若 A/B 元素各只从 SRAM 读取一次并广播，则此局部接口算术强度为 1 FLOP/B；不计输出和其他流量。广播是数据复用的关键。

### 6.3 SRAM Layout 的三种选择

A 的逻辑元素 A[m,k]：

| Layout | 元素地址 | bank | 同时读取固定 k 的四个 m |
|---|---|---|---|
| Row-major | 4*m+k | k | 4-way conflict |
| Column-major | 4*k+m | m | 无冲突 |
| XOR Swizzle | 4*m+(k^m) | k^m | 无冲突 |

Row-major 读一列：

```text
k=0: a00(bank0), a10(bank0), a20(bank0), a30(bank0)
```

Column-major 的物理 SRAM：

```text
         bank0 bank1 bank2 bank3
row 0    a00   a10   a20   a30
row 1    a01   a11   a21   a31
row 2    a02   a12   a22   a32
row 3    a03   a13   a23   a33
```

固定 k 只需读取 SRAM 的一行，各 bank 输出直接对应 m，路由简单。但 DMA 从 row-major HBM 写入时需要转置或 scatter。

XOR swizzle 的优势是逻辑行和列都分布在不同 bank。代价是 bank 到 PE 的连接随 k 变化，需要可编程路由或固定结构的置换网络。

例如 k=1：
- bank0 提供 a11 → PE row1
- bank1 提供 a01 → PE row0
- bank2 提供 a31 → PE row3
- bank3 提供 a21 → PE row2

对这种规则映射，路由可实现为 m = bank XOR k，不必使用任意全交叉开关。B 本例直接采用 row-major 即可，每轮读取 B[k,:]。

### 6.4 方案 A：DMA 支持 Layout 转换

DMA 从 HBM 以连续 burst 读入 tile，然后通过转置缓冲、目标地址生成和 bank routing 写入 SRAM。

```cpp
// 示意 API，并非实际 ISA
dma_copy_2d(src, dst,
            rows=4, cols=4,
            src_layout=ROW_MAJOR,
            dst_layout=COL_MAJOR);
```

优势：计算单元不承担重排，无显式 VGPR 中转。
代价：DMA 内部缓冲、bank 写端口、地址生成及路由成本。单纯支持 2D stride 不一定等价于支持高吞吐转置。

### 6.5 方案 B：DMA 写入 Swizzled SRAM

```cpp
src_offset = m * 4 + k;
dst_offset = m * 4 + (k ^ m);
```

连续读取一行时目标分布到四个 bank；计算阶段读一列同样分散到四个 bank。DMA 写路由和 compute read 路由需要知道 swizzle 规则。可通过 descriptor 配置 tile shape、stride、element size、swizzle mode。对大 tile 需考虑分组、padding 与宽 bank 访问。

### 6.6 方案 C：在矩阵单元入口提供转置/重排硬件

```text
SRAM -> Wide Read -> Operand Buffer / Transposer
                  -> Permute / Broadcast -> Matrix Engine
```

保持普通 row-major SRAM，预取多行到内部 buffer，再以列方向输出。Crossbar 只能改变已读取数据的目的端口，不能让一个单端口 bank 在同周期读出四个不同地址。因此需要多周期预取、增加 bank/端口或使用转置 buffer 来解决供给瓶颈。

### 6.7 方案 D：离线 Weight Packing

LLM 的静态权重可以在模型加载阶段按目标 tile 格式预先打包：

```cpp
B_packed[n_block][k_block][k_inner][n_inner]
```

实际轴顺序、INT4/FP8 packing、scale 位置、padding 由矩阵单元和 DMA 接口决定。优点是运行时直接搬运，减少转换；缺点是与硬件绑定、可能增加存储、需要处理不同 kernel 的 layout 兼容性。动态 activation、KV cache 等不能简单依靠离线 packing，需要在生产者写回或 DMA 阶段处理。

### 6.8 编译器抽象如何变化

| 抽象 | 传统 GPU | 无通用 VGPR |
|---|---|---|
| Global Layout | tensor → HBM 地址 | 同左 |
| Blocked Layout | tensor → warp/lane/register | DMA tile/burst 映射（不必沿用 Blocked 名称） |
| Shared Layout | tensor → LDS offset | tensor → SRAM bank/row/byte |
| Dot Operand Layout | tensor → lane/register fragment | tensor → PE/port/cycle |
| Accumulator Layout | tensor → VGPR/AGPR | tensor → PE accumulator 或 SRAM 地址 |
| Conversion | shuffle / LDS | DMA / SRAM copy / transpose / routing |

建议将存储布局和时间调度分别表示，在 lowering 时联合求解，而不是硬把所有 schedule 都塞进一个 layout attribute。

教学映射（广播阵列）：

```cpp
A_bank_row(m,k) = (m, k); // column-major
A_port(m,k) = m;
A_cycle(m,k) = k;
B_bank_row(k,n) = (n, k); // row-major
B_port(k,n) = n;
B_cycle(k,n) = k;
C_pe(m,n) = (m,n);
```

对于相邻 PE 每周期转发的理想 systolic array，可使用 skew：A 注入周期 k+m，B 注入周期 k+n，二者在 PE(m,n) 于 k+m+n 汇合（忽略额外流水延迟）。

### 6.9 示例 ISA 与编译器 lowering

```text
# 以下均为概念 ISA
DMA_ASYNC  A_global, A_sram, A_descriptor
DMA_ASYNC  B_global, B_sram, B_descriptor
WAIT_DMA   A_token, B_token
MATMUL     C_acc, A_sram, B_sram, M, N, K, layout_desc
WAIT_MMA   C_token
VECTOR_OP  C_sram, C_acc, epilogue_desc
DMA_STORE  C_global, C_sram, C_descriptor
```

编译器应描述 SRAM memref、tile/stride/swizzle descriptor、异步 token、buffer lifetime、矩阵指令约束、bank 并发与端口限制。可以使用 MLIR 风格的显式 buffer 和异步操作；传统 Triton 的 register/lane linear layout 并不能直接完整描述这类硬件，需要新增 encoding 或专门 lowering。

### 6.10 带宽与流水线

对于 M×N 阵列每周期推进一个 K，若每个 A 元素广播到 N 个 PE、每个 B 元素广播到 M 个 PE：
- 每周期 MAC 数 = M*N。
- 理想输入字节数 = M*sA + N*sB（s 为每元素字节数）。
- 实际吞吐受 DMA、SRAM bank/port、routing、计算和输出约束。
- 若 SRAM 读写共用端口，double buffering 不能自动消除带宽争用。

```text
时间片      0           1           2
DMA         tile0       tile1       tile2
Compute     -           tile0       tile1
```

理想稳态时间接近 max(T_DMA,T_compute)，前提是有独立资源、充足 buffer、正确同步，且 SRAM/routing 不形成额外瓶颈。

优化目标：全局访存合并、DMA burst、SRAM 读写冲突、路由代价、数据复用、容量、同步与流水线整体最优，而不是单独最大化某一级 load 宽度。

### 6.11 去掉 VGPR 的利弊

优点：减少通用 register file 面积、端口功耗和显式搬运指令；规则 GEMM 数据流更容易专用化。
风险：不规则 gather/scatter、elementwise fusion、softmax、reduction、量化与动态控制可能更难。若所有临时值均写回共享 SRAM，可能造成大量额外读写。因此更合理的设计往往是没有大型通用 per-lane VGPR，但保留 PE 局部累加器、operand buffer、向量计算局部存储及可编程 DMA。

## 7. 现实架构参考

- NVIDIA Hopper WGMMA：支持 shared-memory descriptor 作为矩阵 operand，部分形式 A 可以来自寄存器；仍有通用寄存器和寄存器 accumulator。说明矩阵输入可以绕过显式 VGPR fragment 搬运，不意味着整个 GPU 没有寄存器。
- Berkeley Gemmini：DMA、banked scratchpad、transposer、systolic array 和 accumulator SRAM，是研究 scratchpad-centric 加速器的重要参考。
- AMD CDNA4：专用 LDS transpose read 与宽 direct-to-LDS 路径，体现搬运、布局变换逐步硬件化的趋势。具体 ISA 需核对文档。

参考入口（本文未对特定芯片执行实验验证）：
- https://github.com/triton-lang/triton
- https://github.com/ucb-bar/gemmini
- https://docs.nvidia.com/cuda/parallel-thread-execution/
- https://gpuopen.com/amd-isa-documentation/

## 8. 总结

传统 GPU：使数据高效到达正确的 lane 和 register。
无 VGPR 加速器：使数据在正确周期，从正确的 SRAM bank，经正确的端口与路由，到达正确的 PE。

真正需要联合设计的是 HBM layout、DMA layout transform、SRAM banking、operand delivery schedule、accumulator 和 epilogue。去掉 VGPR 不会消除 Layout Conversion；只有让存储布局与硬件数据流天然匹配，才能消除不必要的转换。
