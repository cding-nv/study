# GPU / AI 加速器 Layout：从 Global Memory 到矩阵计算单元

本文整理并扩充此前关于 Blocked Layout、Shared Layout、Dot Operand Layout、MMA Accumulator Layout、Global-to-LDS、LDS-to-VGPR 的讨论，包括 Lane/VGPR 关系和 Direct-to-LDS 微架构支持，重点分析没有通用 VGPR、以 LDS/SRAM 为主要可寻址存储的硬件如何解决 Layout 问题。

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

### 1.1 Lane、Wavefront 与 VGPR 的关系

Lane 是逻辑并行执行通道，VGPR 是存储资源，两者不是物理上的必然从属关系。AMD 的一个 Wave64 有 64 个逻辑 lane；一个 ISA 可见的 VGPR 编号包含各 lane 独立的 32-bit 值。可将逻辑存储表示为 VGPR[wave_id][register_id][lane_id]。

| Lane | v0 | v1 | v2 = v0+v1 |
|---|---:|---:|---:|
| 0 | 10 | 100 | 110 |
| 1 | 20 | 200 | 220 |
| 2 | 30 | 300 | 330 |
| 3 | 40 | 400 | 440 |

```asm
v_add_f32 v2, v0, v1
```

所有活跃 lane 执行相同指令、使用相同寄存器编号，但数据独立。Wave64 一个 VGPR 编号的逻辑容量为 64×4B=256B；四个编号为 1024B。不同 wave 的 v0 也是不同的逻辑数据。物理实现可能采用 banked register file、多个 SIMD 执行周期和动态资源分配，并不意味着有 64 个完全独立的物理寄存器文件或 64 个同时工作的 ALU。

SGPR 则通常在 wave 内共享一个 32-bit 值，用于 uniform 地址、循环变量等。向量指令可以广播标量 operand；普通 VALU 默认读取本 lane 的 VGPR。跨 lane 交换可使用 ds_bpermute_b32（gather）、ds_permute_b32（scatter）、v_readlane_b32（选定 lane 到 SGPR）、v_writelane_b32、DPP 或 LDS 读写；具体支持范围、EXEC mask 行为及代价依 ISA 而定。

```text
             v0       v1       v2       v3
Lane 0       a00      a01      a02      a03
Lane 1       a10      a11      a12      a13
Lane 2       a20      a21      a22      a23
Lane 3       a30      a31      a32      a33
```

对 Blocked Layout，a02 对应 lane0 的逻辑 register slot 2；转换成按列的 Dot Operand Layout 后，对应 lane2 的 slot 0。Triton LinearLayout 的 register 维度是逻辑槽位，不是最终分配的物理 VGPR 编号。

没有 VGPR 仍可以有 SIMD lane、ALU 或 PE：SRAM 经地址生成器与路由网络向各执行通道提供数据。没有 VGPR 也不意味着必须取消 lane，是否采用 wave-based ISA 或 tile-based ISA 是独立设计决策。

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

### 4.3 Direct-to-LDS 需要什么额外硬件支持？

Direct-to-LDS 不是单纯增加指令编码，而是增加或复用一条能够绕过 VGPR 的数据返回路径。可以扩展已有 VMEM Load Unit，而不必增加独立 DMA。

```text
HBM / Cache -> VMEM request/response unit
                        |
                destination selector
                  /             \\
         VGPR writeback      LDS return FIFO
                  |             |
             DS write       address / bank routing
                  \\             /
                  LDS arbitration -> SRAM banks
```

| 功能 | 设计要求 |
|---|---|
| ISA Decode | 识别 LDS 目的地、宽度、地址模式 |
| Destination Address Generator | 保存发射时的 LDS base、wave/workgroup 上下文、lane 与字节偏移 |
| Response Routing | 根据请求 tag 将数据送至 VGPR 或 LDS，正确处理分片、合并请求和乱序返回 |
| Return Buffer / FIFO | 缓冲尚不能写入 LDS 的数据，提供 credit/backpressure，避免响应通路阻塞 |
| Bank Routing / Arbitration | 与普通 DS read/write、其他 wave、矩阵读取协调端口与 bank 冲突 |
| Completion Tracking | scoreboard / wait counter / token 跟踪数据真正写入 LDS 并可见的时刻 |
| Lifetime / Protection | 确保 workgroup 的 LDS allocation 在 outstanding 请求结束前不被回收；处理越界、mask 和异常 |

概念性的请求元数据可以包含 global address、request ID、wave/workgroup ID、active mask、destination type、VGPR ID 或 LDS base、load width、lane/beat mapping。真实实现可以把这些字段存于 outstanding request table，而非全部随每个响应传输。M0 等源寄存器若后续被修改，必须仍能恢复发射时的目的地址语义。

**地址生成的简化设计：**

```cpp
global_addr = global_base + voffset[lane];
lds_addr = lds_base + lane * bytes_per_lane;
```

上式仅是固定连续目的地址模式的概念模型；真实 ISA 可能另有 offset、边界与 lane 分组规则。32-bit 模式每 lane 4B，128-bit 模式每 lane 16B。Wave64 下分别为 256B、1024B。传统 CDNA2/CDNA3 常见 direct-to-LDS 路径为 dword，CDNA4 增加更宽形式；具体 opcode 及地址规则请以目标 ISA 为准。

**宽度不等于物理总线宽度。** 假设 32 个 bank，每 bank 每周期可写 4B，则理想总写带宽 128B/cycle：

| 每 lane load | Wave64 数据量 | 最少 LDS 写周期 |
|---|---:|---:|
| 32 bit | 256B | 2 |
| 64 bit | 512B | 4 |
| 128 bit | 1024B | 8 |

若 64 bank、每 bank 同样 4B/cycle，128-bit wave 最少 4 cycles。均不计仲裁、冲突、cache/HBM 延迟与其他访问；不是实测吞吐。宽指令可以由多个内部 beat 完成，不必把硬件通路扩大四倍。实际面积成本取决于已有数据通路、FIFO 深度、端口与时序约束。

### 4.4 Direct-to-LDS 与可编程 Swizzle

固定 destination mapping 限制了 Global Load 连续性与 Shared Layout 的独立选择。若支持可编程目的地址，假设 Wave64、每 lane 16B、8×8 个向量块：

```cpp
row = lane / 8;
col = lane % 8;
phase = (row / perPhase) % maxPhase;
lds_addr = base + (row * 8 + (col ^ phase)) * 16;
```

需要约束 phase 范围以保证地址合法。XOR 地址逻辑本身不一定昂贵，但数据 bank routing、冲突与端口竞争可能昂贵。固定 stride、规则 XOR、完整 transpose、任意 scatter 的灵活性依次增加，硬件代价通常也增加；不能假定 swizzle 自动保证宽读写无冲突。

### 4.5 与 NVIDIA TMA 对比

| 特性 | 传统 per-lane Direct-to-LDS | Tensor Memory Accelerator |
|---|---|---|
| 粒度 | lane/wave | tensor tile |
| 源地址 | lane 提供偏移 | tensor descriptor / coordinates |
| 目标布局 | 受 ISA 规定限制 | 支持规定的多维布局与 swizzle |
| 数据中转 VGPR | 不需要 | 不需要 |
| 完成同步 | ISA 定义的 wait/同步 | 异步 barrier 等机制 |

可将设计能力分为三层（概念分类）：VGPR bypass → programmable layout copy → tile-based tensor DMA。NVIDIA Hopper TMA 是第三类的实例，支持多维 tensor 搬运、规定的 shared-memory swizzle 和异步完成机制。对于没有通用 VGPR 的新设计，如果主要工作负载是规则 tensor tile，优先考虑 tile DMA；若保留 lane-based SIMD 和不规则 gather，则仍可能需要 per-lane 搬运模式。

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

### 6.12 Systolic Array 的 skew：为什么必须错开注入时间？

前面的广播阵列模型假设每轮 K 的所有 PE 同时收到对应操作数。真实的二维 nearest-neighbor output-stationary systolic array 则令 A 从左向右逐 PE 传递，B 从上向下逐 PE 传递，每跳一周期。若所有行列在同一周期注入相同 k，PE(m,n) 的 A 到达时间为 k+n，B 为 k+m，除 m=n 外通常无法对齐。

因此边界需要 skew：
- A[m,k] 在左侧第 m 行的注入时间 t_A=k+m。
- B[k,n] 在顶部第 n 列的注入时间 t_B=k+n。
- 二者在 PE(m,n) 的共同到达时间为 k+m+n。

4×4、K=4 的边界注入时序（- 表示无有效数据）：

| Cycle | A row0 | A row1 | A row2 | A row3 | B col0 | B col1 | B col2 | B col3 |
|---:|---|---|---|---|---|---|---|---|
| 0 | a00 | - | - | - | b00 | - | - | - |
| 1 | a01 | a10 | - | - | b10 | b01 | - | - |
| 2 | a02 | a11 | a20 | - | b20 | b11 | b02 | - |
| 3 | a03 | a12 | a21 | a30 | b30 | b21 | b12 | b03 |
| 4 | - | a13 | a22 | a31 | - | b31 | b22 | b13 |
| 5 | - | - | a23 | a32 | - | - | b32 | b23 |
| 6 | - | - | - | a33 | - | - | - | b33 |

例如 PE(1,2) 计算 k=0：a10 在 cycle1 注入，向右两跳；b02 在 cycle2 注入，向下一跳；二者都在 cycle3 到达。PE(3,3) 的最后一项 k=3 在 cycle9 到达。忽略额外流水延迟，从 cycle0 到 cycle9 共 10 个计算时隙，即 K+M+N-2；输出 drain、累加器延迟与下一 tile 调度需另计。

关键细节：skew 是时间调度，不等同于 SRAM transpose。可从 SRAM 同步读取每个 k 的完整向量，再经边界 FIFO 实现每行/列的延迟；也可让地址生成器直接按 skew 读取。后者会在同一周期请求不同 k，因此此前针对固定 k 的 bank-conflict 分析必须重新验证。Column-major A 的 bank=m 与 Row-major B 的 bank=n 在本例中仍可支持每行/列一条请求；XOR swizzle 在混合 k 时不保证无冲突，例如 t=1 的 a01 和 a10 均落在 bank1。应当联合设计 layout、prefetch FIFO 与 schedule。

### 6.13 推荐的无 VGPR 硬件与编译器接口

```text
HBM / Global Memory
    |
Programmable Tile DMA (shape/stride/burst/outstanding requests)
    |
Return FIFO -> Layout Transform (transpose/swizzle/padding)
    |
Banked SRAM <-> Arbitration / Address Generation
    |
Operand Routing (gather/permute/broadcast/skew FIFO)
    +-------------------+
Matrix Engine       Vector Engine (softmax/norm/reduce)
    +-------------------+
Local Accumulator / Intermediate Buffer -> SRAM -> DMA Store
```

概念 ISA tensor_load_async(global_base, lds_base, tensor_shape, tile_shape, global_stride, lds_layout, swizzle_mode) 可以让编译器显式描述 tile，而不必管理每个 lane 的中转寄存器。优先保证宽搬运、二维地址生成、异步请求与细粒度 completion、规则 swizzle、矩阵直接读 SRAM 和 double buffering。编译器应区分空间 layout、时间 schedule、buffer lifetime 和依赖；用 microbenchmark 检验 DMA 与 MMAC 并行时的实际 SRAM 带宽，而不是只测孤立峰值。

## 7. 现实架构参考

### 7.1 NVIDIA Hopper：WGMMA

Hopper 的 wgmma.mma_async 是 warpgroup 级异步矩阵乘加指令，一个 warpgroup 包含四个 warp（128 threads）。它支持 A/B 均来自 shared memory 的形式，也支持某些 A 来自寄存器、B 来自 shared memory 的形式。输出 accumulator 仍然是线程寄存器 fragment。它没有取消整个 GPU 的寄存器文件，但取消了 shared-memory operand 路径中显式的 per-thread A/B fragment load。

```text
传统 MMA: HBM -> Shared -> Registers -> MMA -> Registers
WGMMA SS: HBM -> Shared (A/B descriptors) -> WGMMA -> Registers
Hopper TMA + WGMMA: HBM -> TMA -> Swizzled Shared -> WGMMA
```

Shared memory matrix descriptor 包含编码后的起始地址、leading dimension byte offset、stride dimension byte offset 以及 swizzle/layout 相关字段；具体对齐、位域和支持模式请查 PTX ISA。矩阵 shape、类型及其他控制参数由具体指令形式规定，并非全由 descriptor 给出。硬件根据 descriptor 获取 operand 并完成内部供给。编译器仍需遵守 shared layout 与指令的匹配约束，并维护生产者/消费者同步。

典型逻辑流程：
1. TMA 或其他搬运指令把 A/B tile 写入 shared memory。
2. 等待搬运完成，并满足相关 memory proxy ordering 要求。
3. 构造 A/B shared descriptors，按 PTX 规则执行 wgmma.fence（与寄存器访问排序有关）。
4. 发射 wgmma.mma_async，使用 wgmma.commit_group 和 wgmma.wait_group 管理异步计算。
5. 等待相关计算完成后使用 accumulator 或复用对应 shared buffer。

这是机制说明，不是可直接运行的完整 PTX 同步序列。TMA 完成同步、proxy fence 和 WGMMA group 同步分别解决不同依赖，不能互相替代。启示是将 operand layout 约束从 per-lane register fragment 转向 descriptor 可表达的 SRAM tile，并在硬件中完成 operand delivery。

### 7.2 Berkeley Gemmini

Gemmini 是开源的 RISC-V RoCC 矩阵加速器生成器，采用 scratchpad-centric 设计，典型组件包括 DMA、banked scratchpad SRAM、独立 accumulator SRAM、systolic array 和 transposer。支持可配置的 output-stationary / weight-stationary dataflow（取决于实例配置）。

```text
Host / RISC-V command
         |
Main Memory <-> DMA <-> Banked Scratchpad
                             |
                        Transposer / Input buffers
                             |
                        Systolic Array
                             |
                        Accumulator SRAM
                             |
                         DMA / Store
```

Gemmini 的典型软件指令接口包括 mvin（主存到本地存储）、mvout（本地存储到主存）、preload 和 compute 类指令，以及配置 load/store/execute 的指令。具体接口与 dataflow、生成器版本有关。

Scratchpad 通常保存较低精度输入，accumulator SRAM 保存较宽的累加结果（例如常见 int8 输入、int32 accumulator 配置）。其 SRAM 行宽、bank 数量、容量、矩阵阵列尺寸均可配置。Transposer 用于满足阵列入口数据组织要求；输入缓冲与延迟结构用于适配 systolic 注入时序。它不依赖 GPU 式 per-lane VGPR，但并非没有任何内部寄存器。

研究时建议沿源码追踪 DMA / load controller、scratchpad/accumulator、execute controller、mesh 与 transposer，以及软件 tiling API。重点验证 SRAM 每周期可供给的行宽、读写端口、DMA 与 compute 是否能并行，以及不同 dataflow 的数据复用和转置需求。

### 7.3 AMD CDNA4

宽 direct-to-LDS 和专用 LDS transpose read 体现搬运及布局变换逐渐硬件化的趋势。但具体 opcode、bank 规则、地址映射、同步与硬件峰值必须根据相应 ISA 和架构文档核实，不直接套用到其他目标。

参考入口（本文未对特定芯片执行实验验证）：
- https://github.com/triton-lang/triton
- https://github.com/ucb-bar/gemmini
- https://docs.nvidia.com/cuda/parallel-thread-execution/
- https://gpuopen.com/amd-isa-documentation/

## 8. 总结

传统 GPU：使数据高效到达正确的 lane 和 register。
无 VGPR 加速器：使数据在正确周期，从正确的 SRAM bank，经正确的端口与路由，到达正确的 PE。

真正需要联合设计的是 HBM layout、DMA layout transform、SRAM banking、operand delivery schedule、accumulator 和 epilogue。去掉 VGPR 不会消除 Layout Conversion；只有让存储布局与硬件数据流天然匹配，才能消除不必要的转换。
