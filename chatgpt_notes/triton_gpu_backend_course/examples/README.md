# 教学示例

这些 Python 文件是本次整理时原学习工作区的源码快照，保留教学实现；不是生产算子库，也没有随本次文档整理重新跑全套 GPU benchmark。

| 建议顺序 | 文件 | 重点 |
| --- | --- | --- |
| 1 | [vector-add.py](vector-add.py) | program、mask、num_warps、带宽 |
| 2 | [fused-add-relu.py](fused-add-relu.py) | elementwise fusion |
| 3 | [strided-add-2d.py](strided-add-2d.py) | 二维索引、stride、非连续输入 |
| 4 | [row-reduction.py](row-reduction.py) | sum、padding、跨 wave 规约 |
| 5 | [softmax.py](softmax.py) | stable softmax、max/sum |
| 6 | [matmul.py](matmul.py) | tile、grouped ordering、autotune、融合 |
| 7 | [rmsnorm.py](rmsnorm.py) | 统计量归约与归一化 |
| 8 | [online-softmax.py](online-softmax.py) | 分块校准 m/l |
| 9 | [attention.py](attention.py) | online attention、两次 dot |

## 运行

先按[环境检查](../00-environment.md)确认当前 Python、Triton backend 和 GPU。进入本目录：

```bash
python vector-add.py
python row-reduction.py
python matmul.py
```

其它文件同理。部分脚本主入口会执行 benchmark，并不只是单个小测试；没有 GPU/Torch/Triton 的环境只能做语法检查，无法完成运行验证。

## 已知范围与注意事项

- 默认用 `device="cuda"`；Torch HIP 环境也沿用该设备接口。
- 代码内 wave64 假设来自 BW150 教学环境，不能直接当作所有 GPU 的 wave size。
- Vector Add / Add-ReLU 使用线性地址，调用者应提供连续、同设备且类型兼容的张量；现有 assert 不覆盖全部前置条件。
- Row reduction 显式接收 stride；其它算子是否支持任意 stride，以各自 wrapper/kernel 为准。
- RMSNorm、Online Softmax、Attention 的教学用例面向特定连续布局；不要随意传入转置视图。
- 这些示例未完整定义空张量、全 masked、NaN/Inf 等语义。
- Matmul 为 FP16 输入/输出、FP32 累加；bias 融合的舍入顺序与 eager 不同。
- Attention 是单 head、二维连续 FP16、D=64 的教学实现，非完整 FlashAttention 产品。
- autotune 选中结果正确，不等于每个候选都已验证；后端诊断时应固定配置逐一测试。
- 脚本中的有效带宽/TFLOPS 是算法估算，不能代替 profiler。

导入带连字符的文件做单独实验时可使用 `importlib.util.spec_from_file_location`，或复制为符合模块命名规则的实验文件；不要为了运行而同时混用两套 Triton Python 包/扩展。

