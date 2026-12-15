# 基础 2. Matmul、Layout 与性能

代码：[matmul.py](examples/matmul.py)。重点不是背一组最优参数，而是形成“数据布局 → 指令 → 资源 → 性能”的分析能力。

## 1. 分块矩阵乘法

`A[M,K] @ B[K,N] → C[M,N]`。一个 program 计算 `BLOCK_M × BLOCK_N` 输出块：

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
for k_start in range(0, K, BLOCK_K):
    a = tl.load(a_ptrs, mask=valid_a, other=0)
    b = tl.load(b_ptrs, mask=valid_b, other=0)
    acc = tl.dot(a, b, acc)
    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
```

- `ceil(M/BM) × ceil(N/BN)` 个 program。
- K 分块只决定一个 program 内累积多少轮，不额外增加输出块数。
- M/N/K 的尾块都要处理；K padding 必须为 0。
- FP16 输入、FP32 累加、最后写 FP16，是本例的数值路径。
- 参数是编译期常量，并不意味着所有循环一定完全展开；查看 IR 和 ISA。

## 2. Grouped ordering 的准确实现

记 `MT=ceil(M/BM)`、`NT=ceil(N/BN)`、`G=GROUP_SIZE_M`：

```python
num_tiles_in_group = G * NT
group_id = pid // num_tiles_in_group
first_m = group_id * G
actual_G = min(MT - first_m, G)
p = pid % num_tiles_in_group
pid_m = first_m + p % actual_G
pid_n = p // actual_G
```

例：MT=4、NT=4、G=2：

```text
pid 0..7  : (0,0),(1,0),(0,1),(1,1),(0,2),(1,2),(0,3),(1,3)
pid 8..15 : (2,0),(3,0),(2,1),(3,1),(2,2),(3,2),(2,3),(3,3)
```

目的：让相近 program 有机会复用 B 等数据的缓存。最后一组使用实际行块数 `actual_G`，避免映射出错。

它仅改变 PID 与输出块的映射，**不保证 GPU 按 PID 严格执行，也不建立 CTA 间同步**。

## 3. Layout 是数据归属规则

| Layout | 关键问题 |
| --- | --- |
| Blocked | 哪个线程、哪个寄存器持有哪些逻辑元素？ |
| Shared | 哪些 LDS 地址保存这些元素，是否 swizzle？ |
| Dot operand | A/B 片段怎样分给矩阵指令要求的 lane 与寄存器？ |
| MMA accumulator | 矩阵指令的输出元素归哪个 lane/寄存器？ |

`convert_layout` 不一定复制到显存；可能是寄存器重排、wave shuffle、LDS 通信，或被优化掉。

常见数据路径：

```text
Global → VGPR → LDS → dot operand VGPR → MMAC → accumulator → store
```

部分硬件支持特定 direct-to-LDS 路径，必须按该目标的真实能力和限制选择，不能把其它架构的机制直接套过来。

## 4. 合并访存、向量化与 LDS swizzle

- 合并访存：同一 wave 多个 lane 的地址能否合成高效事务。
- 向量化：单 lane 的 load/store 是否一次处理多个元素。
- 两者相关但不等价；还依赖 alignment、连续性、mask 和 compiler analysis。

理解 swizzle 的简化公式：

```text
phase = (row // perPhase) % maxPhase
new_col = ((col // vec) XOR phase) * vec + col % vec
```

它改变 LDS 地址分布，减少某些访问模式的 bank 冲突。`bank≈(byte_address/4)%32` 只是特定 32-bank/4-byte 模型的入门近似；真实冲突还受指令宽度、事务拆分和硬件广播规则影响。

连续 B、转置 B、步长为 2 的 B 数学上可完成同一类乘法，但 global 访问和 layout conversion 的代价可能很不同。

## 5. Software pipeline 与资源

Pipeline 尝试将后一轮加载与当前轮计算重叠。

增大 `num_stages` 可能隐藏访存延迟，也可能增加 VGPR/LDS、降低可驻留 block 数，甚至触发 spill。不能机械地“越大越好”。

主要资源：

- VGPR：每线程的数据片段、accumulator、地址临时值。
- SGPR：wave 共享的标量状态。
- LDS：staging、layout conversion、跨 wave 临时数据。
- Scratch/private memory：可能包含 spill，也可能是其它 private 数据。
- Occupancy：受寄存器、LDS、wave/CTA 上限及分配粒度共同限制。

大的 tile 可能有更高复用与计算密度，却有更低 occupancy；它仍可能更快。最大 LDS/block 也不能直接当作每 CU 的可用 LDS 容量来计算驻留数。

## 6. Autotune 与 epilogue fusion

本例按 M/N/K 选择配置。grid 必须依赖实际选中的 BM/BN：

```python
grid = lambda meta: (
    triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
)
```

调优 key 要覆盖影响选择的因素。stride/layout、融合模式等也可能需要纳入；不能认为一组 shape key 自动区分所有工作负载。缓存与额外专门化行为依版本检查。

融合 bias/ReLU：

```text
FP32 accumulator → + bias → ReLU → FP16 store
```

Torch eager 参考可能先把 matmul 输出舍入成 FP16，再加 bias，因此两者的数值路径不完全相同。验证时记录 tolerance，必要时增加 FP32 参考。

每个候选配置都应验证正确性；仅验证 autotune 最终选中的结果，不能证明未选配置没有问题。

## 7. 看到大量 ds_read 怎么办？

先回答：这些 LDS 访问在 K 主循环里，还是最终 epilogue？

1. 对齐同一个 specialization 的 TTGIR、LLIR、ISA。
2. 区分输入 staging、dot operand 转换、accumulator 输出转换。
3. 结合循环次数、访存宽度、资源统计与计时。
4. 有 profiler 时进一步确认 bank conflict、stall 或带宽。

静态指令条数既不是动态执行次数，也不是耗时。优化 epilogue 后小 K 更容易看到收益，原因通常是其开销占比更大；不能仅凭“小 K”断言 DRAM bandwidth-bound。

