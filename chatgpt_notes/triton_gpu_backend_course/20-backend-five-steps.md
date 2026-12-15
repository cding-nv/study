# 第二阶段：让后端可开发、可交付

本阶段严格五步。重点是芯片团队的工程接口、正确性证据与可维护性。

## 1. 建立芯片能力模型

主要阅读：

- `Triton/third_party/amd/include/TritonAMDGPUToLLVM/TargetUtils.h`
- `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/TargetUtils.cpp`
- `Triton/third_party/amd/backend/compiler.py`
- LLVM `AMDGPU.td`、`GCNProcessors.td`

能力模型应回答：wave size、LDS/寄存器限制、矩阵指令、数据类型、原子操作、同步和特殊内存路径是否可用。

三个区别：

1. 软件 family 分类 ≠ 芯片物理架构完全相同。
2. 枚举值表示“没有额外 feature” ≠ 没有基本矩阵能力。
3. 软件模拟 FP8 ≠ 硬件原生 FP8 指令支持。

修改一个 target 名字不够；每条新能力必须对应实现、约束和测试。无法确认的硬件能力应标为待验证，不能从函数命名反推硬件规格。

交付物：一张 supported / fallback / unsupported 能力表，并注明版本。

## 2. 接入一条矩阵指令：接口不等于实现

以本地 F16→F32 MMAC 路径为例：

```text
Triton dot + encodings
 → MFMA.cpp 分解 fragments / 循环
 → rocdl.mmac.f32.16x16x16.f16
 → LLVM HCU intrinsic
 → legalize / select
 → machine instruction / encoding
```

对于该 16×16×16、wave64 示例：

- 每 lane 的 A/B 参数可见 `<4 x half>`；
- accumulator 为 `<4 x float>`；
- 64 lanes × 4 outputs = 256 个输出元素；
- 还需匹配 layout 标志及数据分布，类型和总数正确只是必要条件。

`kWidth` 表示 dot operand 编码中的每线程片段宽度信息，不能一概当作“一条 MMAC 的 K”。本地 lowering 还结合 `kBase`、kPack、numRepK 等分解实际发出的操作。

修改链上至少检查：

- MLIR op 的参数/result 类型、验证与 LLVM 翻译；
- intrinsic 的签名、convergent / memory 等属性；
- LLVM 的 target predicate、合法化、选择、汇编与编码；
- 不支持 dtype/形状时明确诊断或 fallback。

仅向 `IntrinsicsHCU.td` 增加名字，不会自动实现机器指令。`Cannot select` 是失败线索：先核对编译器版本、target feature、类型和 intrinsic 是否一致，再判定是否缺少 selector。不能凭某次源码搜索没有结果，直接断言工具链一定未实现该指令。

交付物：最小 IR、预期 ISA 检查和数值用例，三者使用同一工具链。

## 3. 验证 Layout：让错误“有形状”

先固定单一配置，暂时移除 autotune 干扰，再逐步扩大测试。

| 输入 | 适合暴露的问题 |
| --- | --- |
| 行列编码的非对称数据 | 行列置换、stride 错误 |
| 单点 / one-hot | 某个输入位置映射到哪个输出 |
| 非单位对角矩阵 | 特定行/列缩放关系 |
| 两个不对易矩阵 A/B | A/B 交换 |
| 随机输入 + 不整除尺寸 | 普遍数值与 mask 问题 |
| transpose / step slicing | stride 与地址映射错误 |

例如：

```text
A = [[1,2],[3,4]], B = [[5,6],[7,8]]
AB = [[19,22],[43,50]]
BA = [[23,34],[31,46]]
```

真实矩阵指令要求更大 tile 时可将该结构嵌入合法尺寸，并清楚定义其它元素。

**单位矩阵测试 A·I=A 不能排除 A/B 交换**，因为 I·A 也等于 A。它只验证选中配置下的这组特殊输入。

追踪方式：TTGIR encoding → LLVM aggregate / vector 抽取顺序 → ISA operand fragment → 输出偏移。不要只比对最终 shape。

交付物：能复现错误、区分候选原因的小测试；对每个候选配置单独验算。

## 4. 资源、调度与性能优化

固定同一个 kernel specialization，记录：

```text
shape / stride / dtype / fusion
tile / num_warps / num_stages
compiler / target / cache
latency / correctness
VGPR / SGPR / LDS / scratch / ISA
```

再一次只改变一个因素，例如 BM/BN、layout conversion 或 pipeline。

几条判断规则：

- 更多 VGPR 可能降低 occupancy，但换来复用后仍可能更快。
- spill 增加 private-memory 访问；spill 也可能降低寄存器分配，不能笼统说它一定降低 occupancy。
- ISA 中出现 waitcnt 不能证明 GPU 正在严重 stall。
- `ds_read` 数量减少是结构变化证据，不是性能提升的充分证据。
- 同一静态循环体在更大 K/N 上执行更多次，静态计数不体现这一点。
- 不能拿 16×16 测试的 dump 来解释 2048×2048×64 的性能。

小 K 下 epilogue 占比可能更大，因此优化布局转换更容易看到收益。仍需测量；这本身不足以判定是 HBM 带宽瓶颈。

交付物：correctness、同条件前后对比、误差/波动说明以及未覆盖的工作负载。

## 5. Runtime ABI、metadata 与产品化

### 加载与 launch 必须一致

`driver.c` 负责加载 code object、取 function 和读取属性；`driver.py` 生成 launcher 并处理参数与 launch 维度。

通常 block threads = wave size × num_warps；但存在 warp specialization / 独立 load+compute wave 等机制时，应以 backend 的**总 wave 数 metadata**为准，不能总用用户传入的 num_warps。

编译端的 workgroup size 属性、同步预期与运行时实际 block size 必须一致。少启动 wave 可能导致缺失工作、错误结果或挂起，具体表现取决于代码，不能只归结为一种固定故障。

### 资源属性的含义

- `HIP_FUNC_ATTRIBUTE_NUM_REGS`：runtime 报告的寄存器使用信息，单位和含义需核对目标接口。
- local/private bytes 不能直接等同于“spill 指令条数”。
- 某版本将 local bytes / 4 暴露为 `n_spills`，应理解为粗略代理指标，而不是精确发生多少次 spill。
- fixed shared memory 为 0，不代表没有动态 LDS；还要看 launch 的 dynamic shared bytes、metadata 与 addrspace(3) 代码。

### 可以交付的后端还需要什么？

- 对齐编译器、设备库、runtime、driver 和 code-object 格式的版本矩阵；
- 把架构/features、编译器版本和关键编译选项纳入正确的缓存身份；
- 覆盖功能、数值、ISA、性能、并发和错误诊断的回归；
- 把 workaround、fallback 和暂不支持的能力写清楚；
- 框架侧验证设备/stream、张量布局与生命周期约定。

依赖厂商定制 clang 本身并不意味着后端不完整；只要工具链可获取、版本化、受支持并有回归，它可以是正式方案。关闭某优化也可以是明确支持范围内的配置，但不能隐瞒其性能或功能代价。

完成标准：你能解释并验证“编译出来的程序”和“运行时实际启动的程序”是同一份约定。

