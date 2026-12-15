# 基础 1. 执行模型、融合、规约与 Softmax

示例：[Vector Add](examples/vector-add.py)、[融合 Add/ReLU](examples/fused-add-relu.py)、[二维 stride](examples/strided-add-2d.py)、[Row Reduction](examples/row-reduction.py)、[Softmax](examples/softmax.py)。

## 1. program、wave、lane 和元素不是同一个概念

普通 `num_ctas=1` 的本课 kernel 中，一个 Triton program 对应一个 GPU thread block / CTA。

```python
pid = tl.program_id(0)
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
```

- program 数：`ceil(N / BLOCK_SIZE)`。
- BW150 课程环境每个 wavefront 为 64 个 lane。
- `num_warps=4`：每个 program 通常 4 个 wave，即 256 个线程。
- `BLOCK_SIZE=1024`：该 program 处理 1024 个逻辑元素，不是启动 1024 个线程。
- 在均匀分配的简单 layout 下，每线程约处理 `1024/256=4` 个元素；精确映射看 TTGIR layout。

例：`N=4097, BLOCK_SIZE=256`，需要 17 个 program；最后一个覆盖逻辑索引 4096–4351，其中 1 个有效、255 个被 mask。

改变 `num_warps` 不改变上述 grid。更多 wave 可能增加并行，也可能增加规约通信与资源开销，不能保证加速。

## 2. mask 与 stride

`mask` 保护 load/store 的越界地址，但不意味着被 mask 的元素在整个 kernel 中完全不执行任何指令。

二维地址：

```python
ptr + row * stride_row + col * stride_col
```

stride 通常以元素为单位，不是字节。转置张量改变 stride，并不自动复制成连续内存。只使用线性 offsets 的入门 Add 示例要求连续布局；二维示例演示显式 stride。

## 3. 融合为什么可能更快？

`relu(x+y)`：

| 实现 | 理想逻辑流量 | launch |
| --- | --- | --- |
| 分开 Add 与 ReLU | 读 x/y、写 tmp、读写 tmp：5N 个元素 | 2 次 |
| 融合 | 读 x/y、写结果：3N 个元素 | 1 次 |

收益来自减少中间张量往返和 launch，不是改变加法本身。实际 DRAM 流量还受缓存、事务等影响。

公平 benchmark：预分配输出、先编译预热、同步后计时、重复采样；不要把一边的分配/编译时间混进 kernel 比较。

## 4. Reduction 的填充值

| 操作 | 被 mask 元素填充值 | 原因 |
| --- | --- | --- |
| sum | 0 | 加法单位元 |
| max | -∞ | 不会压过任何有限有效值 |
| min | +∞ | 不会小于任何有限有效值 |

最大值不能随手填 0：有效元素全为负数时会出错。

Row sum 一行一个 program：`row=tl.program_id(0)`，列方向 padding 到 2 的幂，load 后 `tl.sum(values, axis=0)`。

浮点加法结合顺序不同，结果可能与 Torch 有小误差。精度验收应明确 dtype、累加 dtype、rtol/atol，而非要求所有归约逐位相同。

## 5. Stable Softmax

对于有限、非空的一行：

```python
x = tl.load(ptrs, mask=cols < n_cols, other=-float("inf"))
x = x.to(tl.float32)
m = tl.max(x, 0)
p = tl.exp(x - m)
y = p / tl.sum(p, 0)
tl.store(out_ptrs, y, mask=cols < n_cols)
```

- 减 max：抑制指数上溢，不改变数学结果。
- padding 为 -∞，指数变为 0，不影响分母。
- `n_cols=513` 时，`BLOCK_SIZE=1024`，无效位置 **511** 个。
- `n_rows=257` 时，grid 为 257 个 program，不是 257 个线程。

边界：全 masked、全 -∞ 或包含 +∞ 的行需要额外定义与处理；以上公式不能自动保证没有 NaN。

## 6. sum 怎样跨线程完成？

典型多 wave 路径：

```text
每个线程寄存器内局部求和
  → wave 内 DPP / shuffle 归约
  → 各 wave 写部分和到 LDS
  → CTA 内同步
  → 归约 wave 间部分和
  → 结果交给后续使用者
```

它不是“跨 CTA 通信”。单 wave 的归约可能完全不需要 LDS 和 CTA barrier，但不要据此推断整个 kernel 没有其它 LDS 用途。

本地实现和 `v_readlane_b32 / ds_write / s_barrier / ds_read` 的职责，见[第一阶段第 3 步](10-bringup-five-steps.md#3-规约从语义到通信指令)。

### 自检

能清楚区分：grid 大小、program 数、wave 数、lane 数、每线程持有的元素数，以及有效元素数。

