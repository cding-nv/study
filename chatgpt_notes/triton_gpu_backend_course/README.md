# Triton GPU 后端开发：系统课程复习笔记

目标：不仅能写 Triton 算子，更能解释**芯片公司如何让 Triton 正确、高效、可维护地运行在自己的 GPU 上**。

本课程整理自此前围绕 BW150 / gfx936 的教学、源码阅读和实验。保留关键公式、源码入口、实验方法与结论边界，不逐条复制聊天记录。整理日期：2026-12-15。

## 阅读路线

| 顺序 | 章节 | 要解决的问题 |
| --- | --- | --- |
| 0 | [环境与复现](00-environment.md) | 实际运行的是哪个 Triton、哪个 LLVM、哪个 GPU？ |
| 基础 1 | [执行模型、融合、规约与 Softmax](01-kernel-foundations.md) | 逻辑元素怎样分配给 program、wave 和 lane？ |
| 基础 2 | [Matmul、Layout 与性能](02-matmul-layout-performance.md) | 为什么有矩阵指令还不一定快？ |
| 基础 3 | [RMSNorm、Online Softmax 与 Attention](03-normalization-attention.md) | 如何把算子融合变成减少显存流量的算法？ |
| 第一阶段 | [让 Triton 跑起来：五步](10-bringup-five-steps.md) | 从目标识别到运行时、规约、矩阵与验收 |
| 第二阶段 | [让后端可开发、可交付：五步](20-backend-five-steps.md) | 能力描述、指令接入、布局验证、优化和 ABI |
| 专题 | [OptimizeEpilogue 编译器修改闭环](21-epilogue-pass-case.md) | 一个 pass 改动怎样证明既正确又有收益？ |
| 附录 | [源码索引](90-source-map.md) | 本地 Triton / LLVM 的准确相对路径 |
| 附录 | [实验记录与证据边界](91-experiments.md) | 哪些是实测，哪些仍只是解释或假设？ |
| 附录 | [复习题与答案](92-review-answers.md) | 面试与复习时快速自检 |
| 代码 | [教学示例](examples/README.md) | 从 Vector Add 到 Attention |

第一阶段和第二阶段均严格保留五步。以前课程中“ISA 与资源分析”“Memory 与 Layout”等阶段名称，现合并进上述路线；内容保留，不代表又增加了新的五步阶段。

## 芯片公司 Triton team 的工作地图

| 层次 | 典型工作 | 交付物 |
| --- | --- | --- |
| 运行时 | 发现设备、加载二进制、参数打包、stream、launch | 能稳定执行的 backend / launcher |
| 编译流水线 | 注册 target、组织 passes、处理类型与 layout | 正确的 TTGIR / LLVM IR |
| 硬件 lowering | reduction、LDS、同步、矩阵、原子操作 | 与硬件语义一致的 IR / ISA |
| LLVM 与工具链 | intrinsic、合法化、指令选择、编码、链接 | 支持目标芯片的编译器工具链 |
| 性能 | layout、访存、pipeline、资源与调优 | 有数据支持的优化 |
| 产品化 | dtype/shape/功能矩阵、测试、版本、缓存、框架集成 | 可复现、可回归的软件栈 |

各公司的组织边界不同：LLVM、驱动、算子团队可能独立，Triton team 需要定义并验证跨团队接口，而非必然包办所有层。

## 每次实验的闭环

```text
固定环境与输入
  → correctness
  → 查看 TTGIR / LLIR / ISA / metadata
  → 提出一个可检验的瓶颈假设
  → 只改变一个因素
  → correctness + 同条件计时 + 回归
```

不要把以下事项混为一谈：

- “出现了矩阵指令”不等于“布局正确”。
- “一个 shape 正确”不等于“整个 backend 正确”。
- “静态 ds_read 很多”不等于“LDS 是性能瓶颈”。
- “寄存器减少 / occupancy 提高”不等于“性能必然提升”。
- “本地 AMD fork 源码”不等于“容器里预装的 HCU backend”。

## 文件与版本约定

本目录是独立复习资料，不包含完整 Triton / LLVM 仓库或二进制产物。

文中的源码路径均相对于原学习工作区根目录 `triton__/`，例如：

```text
triton__/
├── Triton/
├── llvm-project-shallow/
└── matmul.py
```

这些路径以代码文本列出，**不是相对于本 Markdown 的链接**。Markdown 内部的课程与示例链接则可以直接在 GitHub 点击。

快照、已知限制及历史工具链版本见[环境章节](00-environment.md)。本次整理进行了文档链接、源码路径和 Python 语法检查；没有把历史实验冒充成此次重新测得的数据。

