# 附录 C. 复习题与答案

建议先只读问题，能用两三句话解释后再看答案。重点是因果关系，不是背文件名。

## 算子与执行模型

1. **N=4097、BLOCK_SIZE=256，需要几个 program？尾块多少有效元素？**  
   17 个；最后一个覆盖 4096–4351，1 个有效、255 个无效。

2. **BW150 wave64，num_warps=4、BLOCK_SIZE=1024，启动 1024 个线程吗？**  
   不是。普通路径是 256 个线程，均匀布局下每线程约 4 个逻辑元素；精确归属看 layout。

3. **增加 num_warps 会改变 program 数吗？**  
   在相同 grid / BLOCK_SIZE 的本例中不会。它改变 program 内并行映射及资源/通信成本。

4. **max reduction 的 masked load 为什么填 -∞，不是 0？**  
   全负数输入时 0 会成为错误的最大值。

5. **513 列 softmax 需要多少 padding？**  
   next_power_of_2=1024，padding=511；不是 512+64-513。

6. **Softmax 减 max 是做什么？padding 的概率是多少？**  
   稳定指数计算；有限有效行的 padding 指数为 0。全 -∞ 行需要另行处理。

7. **融合 Add/ReLU 的主要收益是什么？**  
   理想流量由 5N 降到 3N 个元素，且少一次 launch；不是加法指令本身变快。

## Matmul、memory 与 layout

8. **Grouped ordering 保证相邻 CTA 顺序执行吗？**  
   不保证。它改变 PID→tile 映射，争取缓存局部性，不创建 CTA 间同步。

9. **为什么 group 尾部需要 actual_G？**  
   最后一组 M tile 数可能少于 GROUP_SIZE_M，必须用真实行数做组内商余映射。

10. **convert_layout 一定经过 LDS 吗？**  
    不一定。可为寄存器重排、shuffle、LDS 通信或被优化消除，取决于布局和目标。

11. **看到大量 ds_read，能直接宣布 LDS 瓶颈吗？**  
    不能。先区分输入 staging、dot operand 转换和 epilogue，再结合动态次数和性能证据。

12. **大 tile 的 occupancy 低，是否一定慢？**  
    不是。更好的复用和矩阵计算效率可能抵消较低并发。

13. **小 K 为何可能更受益于 epilogue 优化？**  
    主循环工作减少后，输出转换占比可能增大；不能据此直接断言 DRAM bandwidth-bound。

14. **融合 matmul+bias+ReLU 为何可能与 eager 有误差？**  
    融合在 FP32 accumulator 上做 epilogue，eager 可能已把 matmul 结果舍入成 FP16。

## 规约与矩阵 lowering

15. **v_readlane_b32 自己完成 sum 吗？**  
    不会。它从一个指定 lane 读取值到 SGPR；求和由此前的算术与 lane 数据交换完成。

16. **s_barrier 同步不同 CTA 吗？s_waitcnt 能代替它吗？**  
    都不能。barrier 在同一 workgroup 内同步；waitcnt 等待相关未完成操作，不是 CTA 间同步。

17. **tl.sum 为什么会产生 LDS？**  
    layout 将参与规约的值分布在多个 wave 时，lowering 可能用 LDS 交换部分和；不是语法直接指定 LDS。

18. **tl.dot 到 MMAC 是在哪一层决定的？**  
    多层协作：Triton 选择布局/指令形状并产生 fragments，ROCDL/LLVM 表达低层操作，LLVM 选择与编码 ISA。

19. **新增 LLVM intrinsic 定义就能运行新指令了吗？**  
    不能。还需翻译、合法化、selector、目标 feature、编码和正确的数据分布。

20. **gfx936 被归到 CDNA3，说明两家芯片完全一样吗？**  
    不说明。那是这个软件 fork 的家族分类与复用选择。

21. **A×I 测试正确能排除 A/B 交换吗？**  
    不能，因为 I×A 也等于 A。用不对易、非对称输入检测交换。

## 编译器工程与运行时

22. **OptimizeEpilogue 为什么关注单一使用者？**  
    其它使用者可能仍需原 encoding，不能直接改共享值破坏它们。

23. **为什么不能把 atan2 当一元 op 沿链改写？**  
    它有两个输入，另一个输入的类型/layout 也必须一致；单 operand 追踪不足以证明合法性。

24. **C++ pass 改好了，Python 运行一定用新代码吗？**  
    不一定。要重编扩展，核查 import 路径和缓存，确认实际使用更新版本。

25. **driver.c 的 loadBinary 会做 dot lowering 吗？**  
    不会。它加载已编译 code object 并获取 function；编译转换在此前完成。

26. **fixed LDS=0 表示 kernel 不用 LDS 吗？**  
    不表示。还要检查 dynamic shared bytes、metadata、launch 和 addrspace(3) 代码。

27. **n_spills 是精确的 spill 次数吗？**  
    本课相关实现可能只是 local-memory bytes/4 的代理值，不是动态或静态 spill 指令次数。

28. **总 wave 数和 launch block 不一致会怎样？**  
    可能丢工作、结果错误或挂起；要对齐编译 metadata、workgroup 属性与 launcher。

29. **厂商定制 clang 能作为正式方案吗？**  
    可以，前提是版本化、可部署、目标支持明确、有维护和回归，不应因“定制”二字就否定。

30. **怎样才算完成一次后端优化？**  
    最小复现、合法性证明/测试、正确生成代码、数值验证、同条件性能和回归都闭环；单看 ISA 变短不够。

## 学习成果如何表述？

完成阅读后可以说“理解 Triton 编译链路及 GPU backend 基本职责”；实际完成源码修改与测试后，再写对应项目经验。

简历表述应附可验证产出，例如：

> 在 BW150/gfx936 环境完成 Triton 算子与后端学习实验，追踪 reduction / MMAC lowering；分析 layout conversion、LDS 和资源开销；完成一个 epilogue pass 的匹配条件修复及正负例、数值与性能验证。

只有自己真正做过、能复现并讲清限制的部分才写。不要把课程提供的历史数字写成自己的新实测或生产优化成果。

