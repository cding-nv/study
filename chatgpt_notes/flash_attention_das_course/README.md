# FlashAttention-DAS 源码与 DCU 优化学习

从分块 attention 的数学原理出发，追踪实际调用链，理解 Hygon kernel 的计算、访存与调度优化。

源码基线：[HYGON-AI/flash-attention-das，ab39767](https://github.com/HYGON-AI/flash-attention-das/tree/ab3976747404444a6facb2b74c354a9ffbe04475)。学习平台为 BW150 / gfx936；源码结论与性能实测分开记录。课程开始时，已安装包的构建提交为 `7b35622`，与阅读源码不同，后续设备实验前需要对齐。以下示例只验证数学，不依赖该二进制包。

| 顺序 | 主题 | 预期成果 | 进度 |
| --- | --- | --- | --- |
| 01 | 分块 attention、online softmax | 推导 m/l/u，运行参考实现，对照源码 | [讲义](01-online-softmax.md) |
| 02 | BF16 D128 前向调用链 | Python → C++ → dispatch → kernel | [讲义](02-bf16-d128-forward-path.md) |
| 03 | Tile、wave、寄存器与 LDS | 手算线程分工和片上资源用量 | 待学习 |
| 04 | DCU 矩阵指令与数据布局 | 理解 lane 映射、padding、swizzle | 待学习 |
| 05 | 访存与流水线 | 画出 QK/PV 预取、双缓冲和等待时间线 | 待学习 |
| 06 | Prefill 设备级调度 | 理解 causal 配对与 varlen 紧凑 grid | 待学习 |
| 07 | Decode、Paged KV、Split-KV | 理解分页寻址、并行拆分及归并 | 待学习 |
| 08 | FP8、稀疏 attention、数值稳定性 | 分清存储/计算/累加精度，分析端到端成本 | 待学习 |
| 09 | 框架接入与性能实验 | 完成假设、修改、正确性和测量闭环 | 待学习 |
| 10 | 反向传播专题 | 理解重计算、dQ/dK/dV 分拆及归约 | 选修 |

建议每次学习围绕一个输入形状和少量文件展开。读懂通用公式后，再看实际形状对应的特化，最后用 profiler 确认执行路径。

第一课示例只需要 Python 3 标准库，在本目录运行：

```bash
python3 examples/online_attention.py
```

示例输出手算案例的中间状态，并验证分块大小、遍历顺序、causal mask、全 mask 行和极端 logits。它是教学参考实现，不是 GPU kernel，也不用于性能比较。

源码地图：

| 路径（相对 FlashAttention-DAS 根目录） | 作用 |
| --- | --- |
| `flash_attn/flash_attn_interface.py` | Python API、部分后端分派 |
| `csrc/flash_attn_cutlass/flash_api.cpp` | C++ 参数检查与后端分派 |
| `csrc/flash_attn_cutlass/src/softmax.h` | softmax 状态、重缩放、最终归一化 |
| `csrc/flash_attn_cutlass/src/kernel_traits.h` | Tile、wave、矩阵指令、LDS 布局 |
| `csrc/flash_attn_cutlass/src/flash_fwd_kernel.h` | 模板前向实现 |
| `csrc/flash_attn_hipc/src/` | Hygon HIP kernel 与 launch |
| `csrc/flash_attn_hipc/include/fwd/` | QK/PV 计算与交错预取 |
| `csrc/flash_attn_hipc/include/intrinsic.h` | 底层指令封装 |

后续学习完成一个主题后，将讲义、必要实验及结果更新到此目录。
