# 0. 环境、构建与复现

## 先区分两套环境

| 项目 | 自编译学习环境 | 后续默认容器环境 |
| --- | --- | --- |
| 来源 | 本地 Triton + LLVM fork | `feng_sglang_dlflash` 预安装软件 |
| Triton 源码基线 | `3c56604213ab97029f760439d732c1fadf417806` | 历史检查显示 Triton 3.6.0 |
| LLVM 源码基线 | `08f5e20a243c049f96a9d9500a25fb4572329715` | PATH 中为 DTK 定制 LLVM 17.0.0git |
| Python backend | 本地 `third_party/amd` | 历史检查显示 `triton.backends.hcu.driver.HCUDriver` |
| 学习用途 | 修改 C++ pass、追踪本地 lowering | 先做运行、dump、布局和资源实验 |

以上本地 commit 是基线，不代表工作树无修改：课程曾修改 `compiler.py`、`OptimizeEpilogue.cpp` 及测试。复现修改实验应同时记录 `git diff`。

默认容器历史记录：Python 3.10.12、Torch 2.11.0 / HIP 6.3.26113、BW150 / gfx936、wavefront 64。这些是环境快照，不是所有 BW150 软件栈的固定版本。

## 实验前的最小检查

在你要运行实验的容器内执行：

```bash
python -c 'import sys, torch, triton; print(sys.executable); print(triton.__version__, triton.__file__); print(torch.__version__, torch.version.hip); print(torch.cuda.get_device_name(0))'
python -c 'from triton.runtime import driver; print(type(driver.active)); print(driver.active.get_current_target())'
command -v clang
clang --version
command -v llc
```

`get_current_target()` 等内部接口随版本变化；不支持时读该环境的 driver 实现。PATH 中的 clang 也未必就是 Triton 真正调用的 clang，最终以 backend 的路径选择及报错中的完整命令为准。

### 需要 export PYTHONPATH 吗？

- 使用容器预装 Triton：通常不需要，不要用旧源码路径意外遮蔽它。
- 使用自编译 Triton：确保 Python 包、`libtriton` 扩展和 backend 属于同一次构建。
- 更稳妥的方法是在隔离 Python 环境安装对应 wheel，再核查 `triton.__file__`。
- 只设置 `PYTHONPATH` 不会编译 C++，也不会自动切换 LLVM；混用旧扩展可能导致 import 错误或难以解释的行为。

## 预编译 LLVM 下载失效怎么办？

思路是让这个 Triton fork 使用**兼容的本地 LLVM 安装**，而不是任意一个系统 LLVM。

首先读该 fork 的 `setup.py`、构建配置与 `cmake/llvm-hash.txt`，确认它实际识别哪些变量、如何判断本地依赖是否完整。不同 fork 不保证完全相同。

示例构建流程：

```bash
cmake -S llvm-project-shallow/llvm -B llvm-project-shallow/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_INSTALL_UTILS=ON \
  -DLLVM_ENABLE_PROJECTS="mlir;clang" \
  -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" \
  -DCMAKE_INSTALL_PREFIX="$PWD/llvm-project-shallow/install"

cmake --build llvm-project-shallow/build -j 20
cmake --install llvm-project-shallow/build

export LLVM_BUILD_DIR="$PWD/llvm-project-shallow/install"
cd Triton/python
LLVM_INCLUDE_DIRS="$LLVM_BUILD_DIR/include" \
LLVM_LIBRARY_DIR="$LLVM_BUILD_DIR/lib" \
LLVM_SYSPATH="$LLVM_BUILD_DIR" \
MAX_JOBS=20 python setup.py bdist_wheel
```

这是一份构建模板，不是对当前机器重新构建的记录。`llvm` 是顶层工程；只有启用 `clang` 才能据此新构建 clang。链接 HSACO 若依赖 `ld.lld`，还需启用可用的 `lld` 子项目或使用明确指定的兼容链接器。并行数按内存容量调整。

本地 `setup.py` 位于 `Triton/python/`；若使用不同 fork，先确认目录。设置变量后仍下载，检查实际执行的 setup 文件、变量继承、缓存判断以及是否缺少要求的 include/lib 文件。

## 两类早期错误的定位

### invalid target ID 'gfx936:xnack-'

通常要检查实际调用的 clang 是否支持目标架构及目标 feature 组合。可用独立最小 IR / 编译命令复现，再检查：

1. 是否意外调用上游或旧版 clang？
2. 编译器是否识别 gfx936？
3. processor 与 `xnack` 等 feature 的解析是否匹配本 fork？

不要把 gfx936 改成另一型号来“消除错误”；那可能生成不适用的指令。

### cannot find ROCm device library

检查设备库安装目录以及实际 clang 参数：

- `--rocm-path` 指向工具链根目录；
- `--rocm-device-lib-path` 指向对应 bitcode 库目录；
- 编译器与设备库版本要匹配。

`-nogpulib` 仅适合已确认无需这些库或所需 bitcode 已正确链接的路径，不能作为通用修复。目标识别失败也可能伴随设备库报错，应分别验证。

## 编译器修改是否真的生效？

修改 Python pipeline 后，确认 import 到的是该文件；修改 C++ pass 后，需重编并加载更新后的 `libtriton`。更换 target / 编译选项 / 编译器后应避免误用旧缓存。

不要直接清空所有用户缓存。为单次实验使用单独目录：

```bash
export TRITON_CACHE_DIR="$(mktemp -d /tmp/triton-course-cache.XXXXXX)"
```

IR dump 的环境变量和 dump API 以实际 backend 为准。只有确认某次 dump 对应本次输入、配置和编译版本，才用它解释性能。

