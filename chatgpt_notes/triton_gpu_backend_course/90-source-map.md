# 附录 A. 本地源码索引

路径相对于原工作区 `triton__/`，不是本 GitHub 目录。整理时核对路径存在；函数名和行为以指定版本及本地修改为准。避免用易漂移的行号作为主要定位依据。

本地基线：

- Triton：`3c56604213ab97029f760439d732c1fadf417806`
- LLVM：`08f5e20a243c049f96a9d9500a25fb4572329715`

## Python 语义、编译和运行时

| 相对路径 | 读什么 |
| --- | --- |
| `Triton/python/triton/language/standard.py` | sum 等组合操作与 combine |
| `Triton/python/triton/language/core.py` | Triton language API |
| `Triton/python/triton/language/semantic.py` | 操作语义、类型处理、create_reduce |
| `Triton/python/triton/compiler/compiler.py` | 编译 stage、metadata、缓存、CompiledKernel |
| `Triton/python/triton/runtime/driver.py` | active backend / driver 选择 |
| `Triton/third_party/amd/backend/compiler.py` | AMD stages、passes、LLVM/汇编工具调用 |
| `Triton/third_party/amd/backend/driver.py` | launcher 生成、参数和 launch 维度 |
| `Triton/third_party/amd/backend/driver.c` | 模块加载、函数查询、设备/资源属性 |
| `Triton/python/setup.py` | 本地 LLVM 依赖与构建路径 |
| `Triton/cmake/llvm-hash.txt` | 期望 LLVM 基线 |

## Triton GPU lowering 与优化

| 相对路径 | 读什么 |
| --- | --- |
| `Triton/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp` | 线程内 / wave 内 / LDS 规约 |
| `Triton/include/triton/Conversion/TritonGPUToLLVM/Utility.h` | GPU→LLVM 公共辅助接口 |
| `Triton/third_party/amd/include/TritonAMDGPUToLLVM/TargetUtils.h` | family / feature 等声明 |
| `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/TargetUtils.cpp` | gfx936 家族与能力分类 |
| `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp` | DPP、shuffle、LDS、barrier 等目标接口 |
| `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/TritonGPUToLLVM.cpp` | conversion pattern 注册 |
| `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM.cpp` | dot 转换路由 |
| `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp` | fragment 打包、重复次数、generateMFMAOp |
| `Triton/third_party/amd/lib/TritonAMDGPUToLLVM/ConvertLayoutOpToLLVM/SharedToDotOperandHelper.cpp` | shared→dot operand |
| `Triton/third_party/amd/lib/TritonAMDGPUTransforms/AccelerateAMDMatmul.cpp` | dot 加速、MMA encoding |
| `Triton/third_party/amd/lib/TritonAMDGPUTransforms/MfmaGroup.cpp` | 指令组与形状选择 |
| `Triton/third_party/amd/lib/TritonAMDGPUTransforms/OptimizeEpilogue.cpp` | 输出布局优化与匹配条件 |

## MLIR / LLVM / ISA

| 相对路径 | 读什么 |
| --- | --- |
| `llvm-project-shallow/mlir/include/mlir/Dialect/LLVMIR/ROCDLOps.td` | ROCDL operation 与 LLVM 翻译接口 |
| `llvm-project-shallow/llvm/include/llvm/IR/IntrinsicsHCU.td` | HCU/MMAC intrinsic 签名和属性 |
| `llvm-project-shallow/llvm/include/llvm/IR/IntrinsicsAMDGPU.td` | AMDGPU readlane、DPP、barrier 等 intrinsic |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/AMDGPU.td` | FeatureGFX936 等 feature |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/GCNProcessors.td` | gfx936 processor 定义 |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/SIISelLowering.cpp` | SelectionDAG lowering |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/AMDGPULegalizerInfo.cpp` | GlobalISel 合法化路径 |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/VOP2Instructions.td` | readlane 等指令及 pattern |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/VOP1Instructions.td` | 向量指令定义，结合 DPP 路径阅读 |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/SIInstructions.td` | 通用 SI pattern |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/DSInstructions.td` | LDS/DS 指令与匹配 |
| `llvm-project-shallow/llvm/lib/Target/AMDGPU/SOPInstructions.td` | barrier 等标量控制指令 |

此表是定位入口，不代表每条指令都经过上述所有文件。SelectionDAG 和 GlobalISel 是不同路径；具体以编译配置和目标为准。

## 测试入口

- `Triton/test/TritonGPU/amd/amd-optimize-epilogue.mlir`
- `Triton/test/TritonGPU/amd/accelerate-amd-matmul-mfma.mlir`
- `Triton/test/Conversion/amd/`

先读测试里的 RUN 行，使用当前 build 的工具与对应 pass 参数，不要混入另一个安装版本的 `triton-opt`。

## 快速查找

在原学习工作区执行：

```bash
rg -n 'reduceWithinThreads|reduceWithinWarps|warpReduce' Triton/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp Triton/third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp
rg -n 'gfx936|CDNA3|MmacLayout' Triton/third_party/amd
rg -n 'generateMFMAOp|kWidth|kBase|kPack' Triton/third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp
rg -n 'BypassEpilogueSMEM|isOneOperandElementwiseOp|Atan2' Triton/third_party/amd/lib/TritonAMDGPUTransforms/OptimizeEpilogue.cpp
rg -n 'binary_atan2_not_bypassed' Triton/test/TritonGPU/amd/amd-optimize-epilogue.mlir
rg -n 'HIP_FUNC_ATTRIBUTE|hipModuleLoadDataEx|hipModuleGetFunction' Triton/third_party/amd/backend/driver.c
```

预装 HCU backend 的实现应从其 `triton.__file__` 所在目录查找，不能把本表 AMD 源码视为该已安装版本的逐行对应实现。

