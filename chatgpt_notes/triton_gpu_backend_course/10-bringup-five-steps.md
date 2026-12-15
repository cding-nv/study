# 第一阶段：让 Triton 在自己的 GPU 上跑起来

本阶段严格五步。目标是得到可验证的端到端闭环，不是只修改一个 GPU 名字。

## 1. Target 识别与运行时接入

入口：

- `Triton/python/triton/runtime/driver.py`
- `Triton/third_party/amd/backend/driver.py`
- `Triton/third_party/amd/backend/driver.c`
- `Triton/third_party/amd/backend/compiler.py`

需要一致的信息：backend 类型、架构、wave size、target features、可用指令与资源限制。

例如设备报告 `gfx936:sramecc+:xnack-`：架构识别代码可能取冒号前的 processor，但这不代表后面的 feature 可以在整条编译链中被随意丢弃。编译、链接、加载时必须保持目标配置一致。

运行链：

```text
Python kernel launch
 → launcher 参数/stream/grid/block/shared memory
 → runtime 加载 code object 并取 function
 → HIP launch
 → GPU 执行
```

`driver.c` 中的 `hipModuleLoadDataEx` / `hipModuleGetFunction` 负责加载模块和定位函数，不是负责把 tl.dot 编译成矩阵指令。

验收：最小 copy/add 正确，能确认模块、函数、device、stream 和 launch dimensions；错误能够定位到编译、加载或执行阶段。

## 2. Elementwise 打通完整编译链

```text
Triton Python
 → TTIR：逻辑操作
 → TTGIR：GPU layout 与并行映射
 → LLVM dialect / LLVM IR：地址空间、intrinsic、低层操作
 → AMDGCN ISA：目标指令
 → HSACO / code object
 → runtime load + launch
```

在本地 `compiler.py` 中追踪 `make_ttir`、`make_ttgir`、`make_llir`、`make_amdgcn`、`make_hsaco` 和 `add_stages`；实际函数名以该版本为准。

从 Vector Add 核对：

- program id、索引和 mask；
- global 地址空间与 load/store；
- kernel 参数类型、顺序与位宽；
- grid 与 block 大小；
- 生成二进制的实际工具路径。

验收：长度 1、块边界前后、多个 block；能指出一个 Python 操作在各层的表示。

## 3. 规约：从语义到通信指令

### 语义与布局

`tl.sum` 的 Python helper / semantic 层生成带加法 combine region 的 `tt.reduce`；TTGIR layout 决定数据分布，而非 Python 直接指定 `ds_read`。

重点入口：

- `Triton/python/triton/language/standard.py`
- `Triton/python/triton/language/semantic.py`
- `Triton/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp`
- `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp`

`ReduceOpToLLVM.cpp` 的关键分工：`reduceWithinThreads`、`reduceWithinWarps`，以及需要时的 shared-memory 部分和通信。warp-synchronous 路径可提前完成，不必走跨 wave LDS 路径。

### 为什么本地 gfx936 使用这类实现？

`TargetUtils.cpp` 把 gfx936 纳入该 fork 的 CDNA3 软件家族。满足 wave 大小、combine 操作、dtype 等条件时，`TargetInfo.cpp` 的 `warpReduce` 使用专用 DPP 归约；其它情况可能用 shuffle fallback。

这只是软件路径分类，不代表 BW150 与 AMD 某型号硬件完全相同。

### 常见指令分别做什么？

| 指令 / IR | 作用 | 不应误解成 |
| --- | --- | --- |
| DPP + arithmetic | wave 内移动邻 lane 值并组合 | 跨 CTA 通信 |
| `v_readlane_b32` | 从指定 lane 的 VGPR 读取到 SGPR | 单条指令完成 sum |
| addrspace(3) load/store | 表达 LDS 访问 | global 显存访问 |
| `ds_write_b32` | 写 LDS 中间结果 | 写最终显存输出 |
| `s_barrier` | 同一 workgroup 内同步 | 同步所有 CTA |
| `ds_read_b32` | 读 LDS 部分和或重排数据 | 必然是 reduction |
| `s_waitcnt` | 等待相应未完成操作 | 代替 CTA barrier |

专用 64-lane DPP 路径会分阶段合并行内、行间部分和；lane 63 等选定 lane 持有最终值，readlane 把它取出来。不是看到 readlane 就能判定具体归约算法。

### LLVM 的职责

- DPP/readlane intrinsic → 合法化、指令选择及可能的 folding；
- LDS 地址空间 load/store → 合适宽度的 DS 指令；
- barrier intrinsic → 对应同步指令，并处理目标相关依赖；
- processor/features → 选择合法的实现与编码。

源码索引见[附录](90-source-map.md)。最终 ISA 可能因优化、宽度、layout 和编译器版本改变，不能要求每次都有固定条数的 ds_read/barrier。

验收：负数、尾部 mask、不同 BLOCK_SIZE / num_warps；能区分线程内、wave 内和 wave 间通信。

## 4. 矩阵指令与 operand layout 接入

`tl.dot` 不是简单字符串替换：

```text
识别 dot、dtype、shape 和架构能力
 → 选择矩阵指令形状与 warpsPerTile
 → 建立 MMA / dot operand encoding
 → 准备 A/B/C 的逐 lane 寄存器片段
 → 发出 ROCDL / LLVM intrinsic
 → LLVM 选择与编码机器指令
```

本地关键入口：

- `AccelerateAMDMatmul.cpp`：决定如何加速 dot、建立编码；
- `MfmaGroup.cpp`：指令候选和形状映射；
- `DotOpToLLVM/MFMA.cpp`：分解布局、取 fragment、产生低层操作；
- LLVM 的 `ROCDLOps.td`、`IntrinsicsHCU.td`：定义后续接口。

gfx936 在本地走 legacy MMAC layout；对应示例有 `rocdl.mmac.f32.16x16x16.f16`。A/B 各 lane 的向量类型和 accumulator 个数必须符合该指令约定，不能只检查总元素数。

验收：不只看是否出现 `v_mmac`，还需非对称输入、非整除 M/N/K、不同 stride、多个候选 tile 的数值验证。

## 5. Bring-up 验收矩阵

| 层级 | 测试内容 | 证明什么 |
| --- | --- | --- |
| pass | 小型 MLIR 输入 + FileCheck | 指定转换发生 / 不该发生的转换被拒绝 |
| lowering | LLVM IR / intrinsic / ISA 检查 | 操作落到预期目标路径 |
| 数值 | 随机、边界、dtype、stride、shape | 测试范围内语义正确 |
| runtime | load/launch、参数、stream、shared memory | 二进制和执行接口匹配 |
| 性能与回归 | 固定基线、重复计时、资源记录 | 有收益且没有明显退化 |

进入下一阶段的标准：能独立定位“是前端语义、layout、LLVM、工具链还是 runtime 出问题”，并给出可复现的最小用例。

到此完成入门闭环，不代表已经支持所有语言操作、所有 dtype 或所有框架工作负载。

