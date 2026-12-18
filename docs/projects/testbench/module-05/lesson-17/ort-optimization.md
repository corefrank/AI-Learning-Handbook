---
title: 模块五 · 第17课：ONNX Runtime Profiling、计算图优化与 INT8 量化
label: ONNX Runtime Profiling、计算图优化与 INT8 量化
order: 1
---
# 模块五 · 第17课：ONNX Runtime Profiling、计算图优化与 INT8 量化

本节课已重新读取 GitHub 中的 [optimize_ort.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/optimize_ort.py?utm_source=chatgpt.com)、推理后端源码、原始 Profiling JSON 文件及 EXP10 实验结果，并参考 ONNX Runtime 官方文档。

这是你学习模型部署、推理优化及 AI Infra 方向的核心课程。

| 优先级 | 学习内容                                        |
| --- | ------------------------------------------- |
| P0  | 计算图优化、ORT Profiling、INT8 量化原理、静态量化源码、量化实验分析 |
| P1  | 算子融合、Per-channel 量化、QDQ、线程优化                |
| P2  | SIMD 指令、底层 Kernel 开发、量化感知训练、TensorRT 实际部署   |

前置知识：第4～5课 ONNX 导出与推理后端，第11～12课 Benchmark 与模型质量门禁。

## 一、什么是计算图优化？

### 1. Graph、Node、Operator、Tensor

回顾你的 EON Autoencoder：

```python
self.encoder = nn.Sequential(
    nn.Conv1d(1, 8, 5, padding=2),
    nn.ReLU(),
    nn.AvgPool1d(2),
    nn.Conv1d(8, 4, 5, padding=2),
    nn.ReLU(),
    nn.AvgPool1d(2),
    nn.Flatten(),
    nn.Linear(n * 4, 12),
    nn.Tanh(),
)
```

当这个 PyTorch 模型导出为 ONNX 后，它会被表示成一张计算图（Computational Graph）。

| 术语          | 中文    | 含义                |
| ----------- | ----- | ----------------- |
| Graph       | 计算图   | 整个模型的计算关系         |
| Node        | 节点    | 某一次具体计算           |
| Operator    | 算子    | 计算类型，例如 Conv、ReLU |
| Tensor      | 张量    | 节点之间传递的数据         |
| Initializer | 初始化张量 | 模型权重、常量等          |

例如，模型中有两个卷积层，它们可以是两个不同的 Node，但使用同一种 Operator：`Conv`。

### 2. Operator Fusion（算子融合）

假设原模型需要执行：

```text
输入 → Conv → ReLU → 输出
```

传统执行方式需要卷积算子产生中间结果，再交给 ReLU 算子处理。

如果运行时能将两者融合，则有可能减少中间张量的读写和算子调度开销。

```mermaid
flowchart LR
  subgraph 融合前
    A[Conv] --> B[中间张量] --> C[ReLU] --> D[输出]
  end
  subgraph 融合后
    E["FusedConv (Conv + ReLU)"] --> F[输出]
  end
```

除此之外，计算图优化还可能涉及：

- Constant Folding（常量折叠）：提前计算不依赖输入的表达式。
- Redundant Node Elimination（冗余节点消除）：删除不必要的计算。
- Layout Optimization（数据布局优化）：改变内存中的张量排列方式。
- Operator Fusion（算子融合）：合并可以联合执行的计算。

这些优化原则上应保持模型的计算语义，并通过数值一致性测试验证。

### 3. Graph Optimization Level

ONNX Runtime 提供四个计算图优化级别。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime

| 优化级别                  | 含义           |
| --------------------- | ------------ |
| `ORT_DISABLE_ALL`     | 禁用计算图优化      |
| `ORT_ENABLE_BASIC`    | 基础图优化        |
| `ORT_ENABLE_EXTENDED` | 基础及扩展优化      |
| `ORT_ENABLE_ALL`      | 启用所有可用的图优化级别 |

你的项目真实代码：

```python
class Variant(ONNXRuntimeBackend):
    def __init__(self, registry, threads, graph=True, profile=None):
        super().__init__(registry, threads)
        self.graph = graph
        self.profile = profile
    def options(self):
        opts = super().options()
        opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.graph
            else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        if self.profile:
            opts.enable_profiling = True
            opts.profile_file_prefix = str(self.profile)
        return opts
```

这利用了面向对象编程中的 Inheritance（继承）和 Method Overriding（方法重写）。

`Variant` 继承原有 ORT Backend，只修改计算图优化与 Profiling 选项，模型加载、输入输出校验、推理及资源管理全部复用。

## 二、ONNX Runtime Profiling：如何找到性能瓶颈？

此前第11课的 Benchmark 可以告诉我们：

> 整个模型推理耗时是多少？

现在 Profiling 可以进一步回答：

> 模型内部到底是哪个算子耗时最多？

| 工具               | 分析粒度                    |
| ---------------- | ----------------------- |
| Benchmark        | 整个系统、预处理、核心推理、后处理       |
| Profiling        | Conv、Gemm、Slice 等模型内部算子 |
| 更底层的硬件 Profiling | CPU/GPU 指令、内存带宽、缓存等     |

### 1. 真实 Profiling 源码

```python
def profile(reg: Registry, folder: Path, tag: str, x: dict) -> dict:
    with Variant(reg, 1, profile=folder / tag) as s:
        s.warmup(x, 25)
        path = Path(s.session.end_profiling())
    totals = Counter()
    for event in read(path):
        if event["cat"] == "Node":
            totals[event["args"]["op_name"]] += event["dur"]
    return dict(totals.most_common())
```

执行过程：

1. 创建开启 Profiling 的 ORT Session。
2. 使用同一个输入执行25次推理。
3. `end_profiling()` 停止记录并返回 JSON 文件路径。
4. 读取每个执行事件。
5. 按照算子类型累加耗时。
6. 按总耗时从高到低排序。

`Counter` 是 Python 标准库 `collections` 中的计数器，也可以用于累加数值。

例如：

```python
totals = Counter()
totals["Conv"] += 100
totals["Conv"] += 200
totals["Relu"] += 50
totals.most_common()
# [('Conv', 300), ('Relu', 50)]
```

### 2. Profiling 原始 JSON 长什么样？

我读取了仓库中真实的 [FP32 Profiling 文件](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/ort/fp32_2026-12-15_16-10-18.json?utm_source=chatgpt.com)。

其中一个真实事件，保留关键字段后如下：

```python
{
    "cat": "Node",
    "dur": 210,
    "name": "/encoder/encoder.0/Conv_kernel_time",
    "args": {
        "provider": "CPUExecutionProvider",
        "op_name": "FusedConv",
        "input_type_shape": [
            {"float": [1, 1, 96]},
            {"float": [8, 1, 5]},
            {"float": [8]}
        ],
        "output_type_shape": [{"float": [1, 8, 96]}]
    }}
```

其中：

- `cat`：事件类型，是模型节点还是 Session 相关事件。
- `dur`：该事件持续时间，单位微秒（μs）。
- `name`：具体节点名称。
- `op_name`：实际执行的算子类型。
- `provider`：负责执行该算子的 Execution Provider。
- `input_type_shape`：输入张量的数据类型与形状。

这里三个输入分别是：

```python
x.shape       # [1,1,96]  输入数据
weight.shape  # [8,1,5]   卷积权重
bias.shape    # [8]       偏置
```

输出 `[1,8,96]` 与之前学习的 Conv1d 完全一致。

尤其值得注意的是：

```python
"op_name": "FusedConv"
```

这说明实际执行的计算图已经出现了融合算子，而不仅仅是原始 ONNX 模型中的独立 `Conv`。

### 3. 项目真实算子耗时分析

从 [metadata.json](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/ort/metadata.json?utm_source=chatgpt.com) 中读取 FP32 模型的累计算子耗时：

**FP32 — 25次带 Profiling 的推理累计耗时**

| 算子 | 累计耗时 |
|---|---|
| Slice | 4,690 μs |
| FusedConv | 3,708 μs |
| Mul | 2,325 μs |
| AveragePool | 1,916 μs |
| ConvTranspose | 1,513 μs |
| Concat | 1,463 μs |
| FusedGemm | 449 μs |

一个非常值得关注的结果是：**Slice 的累计耗时甚至高于 FusedConv。**

这告诉我们，不能仅凭直觉认为卷积一定是整个模型最大的性能瓶颈。

对于这种非常小的1D-CNN，张量切片、数据移动、算子调度也可能占据相当大的比例。

不过，这里记录的是带 Profiling 开销的累计节点事件时间，不能直接将它当成正常推理延迟，也不能通过这些数据直接断定 Slice 是唯一值得优化的算子。

## 三、INT8 量化的基本原理

### 1. 为什么要量化？

模型中的权重与中间激活值通常采用 FP32（32位浮点数）表示。

| 数据类型 | 存储位数   | 单个数值占用  |
| ---- | ------ | ------- |
| FP32 | 32 bit | 4 bytes |
| FP16 | 16 bit | 2 bytes |
| INT8 | 8 bit  | 1 byte  |

例如，一个包含100万个参数的模型，仅考虑权重本身：

**理论权重存储大小**

| 数据类型 | 权重大小 |
|---|---|
| FP32 | 4 MB |
| FP16 | 2 MB |
| INT8 | 1 MB |

不含计算图、量化参数及其他元数据。

量化的潜在收益包括：

- 减少模型权重存储。
- 减少内存带宽需求。
- 利用硬件支持的整数计算加速。
- 降低推理资源消耗。

但 INT8 不一定比 FP32 快，也不保证最终模型文件一定更小。

### 2. Scale 与 Zero Point

INT8 只能表示从-128到127的整数，而模型权重需要表示各种小数。

因此必须建立浮点数与整数之间的映射。

ONNX Runtime 采用线性量化表示。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime

量化公式：

$$
q=\operatorname{clip} \left(\operatorname{round}\left(\frac{x}{s}\right)+z\right)
$$

反量化公式：

$$
\hat{x}=s(q-z)
$$

其中：

- $x$：原始浮点数。
- $q$：量化后的整数。
- $s$：Scale（缩放因子）。
- $z$：Zero Point（零点）。
- $\hat{x}$：反量化后恢复的近似值。

假设：

```python
x = 0.374
scale = 0.02
zero_point = 0
```

量化过程：

```python
q = round(0.374 / 0.02)  # 19
```

反量化：

```python
x_hat = 0.02 * 19  # 0.38
```

原来的0.374变成了0.38，因此产生了0.006的量化误差。

每个权重发生微小的误差，经过多层卷积、线性层和激活函数后，误差可能不断累积。

这就是量化需要进行完整模型质量验证的原因。

### 3. Per-tensor 与 Per-channel

假设一个卷积层的两个输出通道的权重范围差异很大：

```python
channel_0 = [-0.1, 0.02, 0.1]
channel_1 = [-10, 3, 10]
```

Per-tensor Quantization（逐张量量化）使用同一个 Scale，那么小权重通道可能难以得到精确表示。

Per-channel Quantization（逐通道量化）允许不同权重通道使用不同的量化参数。

| 方式          | Scale 数量 | 特点               |
| ----------- | -------- | ---------------- |
| Per-tensor  | 1个       | 简单、元数据较少         |
| Per-channel | 每个指定通道1个 | 更细粒度，通常有利于保留权重精度 |

你的项目针对支持相应方式的权重算子开启了 `per_channel=True`。

## 四、静态量化与 QDQ 的真实源码

核心源码：[scripts/optimize_ort.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/optimize_ort.py?utm_source=chatgpt.com)。

### 1. 静态量化与动态量化

两者的核心区别是激活张量的量化参数何时计算。

|                     | Dynamic Quantization 动态量化 | Static Quantization 静态量化 |
| ------------------- | ------------------------- | ------------------------ |
| 激活量化参数              | 推理时计算                     | 提前校准并固定                  |
| Calibration Dataset | 通常不需要                     | 需要                       |
| 推理时开销               | 额外计算量化参数                  | 可减少这部分计算                 |
| 当前项目                | 未采用                       | 已实际实现                    |

静态量化通常需要将一批具有代表性的输入送入模型，统计各层激活值分布，再确定量化参数。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime

这个过程称为 Calibration（校准）。

### 2. 为什么使用1921个训练集正常窗口？

项目中的真实源码：

```python
parts = task.load_dataset()
train = task.preprocess(
    parts[0][task.k].to_numpy())["kpi"]
```

通过重新读取 [eon.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/eon.py?utm_source=chatgpt.com)，可以确认：

```python
parts[0] = df.iloc[:2016]  # 训练分区
```

训练分区共有2016个正常时间点，滑动窗口长度为96。

$$
2016-96+1=1921
$$

因此：

```python
train.shape  # (1921, 1, 96)
```

使用训练数据进行量化校准，可以避免使用测试集确定模型内部参数而产生数据泄漏。

这里还要区分项目中的两种 Calibration：

- 异常检测阈值校准：确定什么重构误差应被判定为异常。
- INT8 量化校准：确定中间激活张量的 Scale 与 Zero Point。

虽然都叫校准，但是目的完全不同。

### 3. `CalibrationDataReader` 如何工作？

真实源码：

```python
class Calibration(CalibrationDataReader):
    def __init__(self, windows: np.ndarray):
        self.windows = windows
        self.rewind()
    def rewind(self):
        self.data = iter(
            {"kpi": self.windows[i:i+32]}
            for i in range(0, len(self.windows), 32)
        )
    def get_next(self):
        return next(self.data, None)
```

`CalibrationDataReader` 是 ONNX Runtime 量化模块提供的数据读取接口。

它并不关心数据来自什么数据集，只要求不断提供满足模型输入契约的数据。

每次执行：

```python
reader.get_next()
```

返回：

```python
{"kpi": ndarray(...)}  # [32,1,96]
```

1921个窗口按照每批32个进行读取：

```text
第1批：窗口0～31
第2批：窗口32～63
...
第60批：窗口1888～1919
第61批：窗口1920
随后：None
```

`None` 表示没有更多校准数据。

`rewind()` 的作用是重新创建迭代器，使校准过程可以从第一批数据重新开始。

### 4. 执行静态 INT8 量化

项目真正调用的 API：

```python
quantize_static(
    reg.path("ort"),
    path,
    Calibration(train),
    quant_format=QuantFormat.QDQ,
    op_types_to_quantize=["Conv", "Gemm"],
    per_channel=True,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
)
```

| 参数                     | 实际作用                 |
| ---------------------- | -------------------- |
| `reg.path("ort")`      | 原始 FP32 ONNX 模型路径    |
| `path`                 | 量化模型输出路径             |
| `Calibration(train)`   | 校准数据读取器              |
| `quant_format`         | 使用 QDQ 表达量化计算图       |
| `op_types_to_quantize` | 指定 Conv 和 Gemm 为量化目标 |
| `per_channel=True`     | 对适用权重使用逐通道量化         |
| `activation_type`      | 请求有符号8位激活量化          |
| `weight_type`          | 请求有符号8位权重量化          |

Gemm（General Matrix Multiplication，通用矩阵乘法）通常对应线性层等矩阵计算。

特别注意，原 EON 模型中还有 `ConvTranspose`、`AveragePool` 等其他计算。

因此此次实验并不是完整的全整数 INT8 模型，而是选定算子量化与 FP32 计算共存的混合模型。

### 5. 什么是 QDQ？

QDQ 即 Quantize-Dequantize（量化-反量化）。

- `QuantizeLinear`：浮点数转换成量化整数。
- `DequantizeLinear`：量化整数转换成近似浮点数。

QDQ 模型通过这些节点表达量化边界，运行时可以识别可优化的模式并使用相应的量化算子。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime

```text
原始 FP32 图：

FP32 输入 → Conv → FP32 输出

QDQ 图（简化表示）：

FP32 输入
    ↓ QuantizeLinear
INT8 张量
    ↓ DequantizeLinear
近似 FP32 张量
    ↓ Conv
    ↓ 后续量化边界
```

实际执行时，如果 Execution Provider 支持相应的融合模式，就有机会执行 `QLinearConv` 等整数计算算子，而不是机械地将每一步都恢复成 FP32 后再运行。

你的实验代码专门验证了这一点：

```python
if not any("QLinear" in k or "QGemm" in k for k in profiles["qdq"]):
    raise RuntimeError("no quantized operator observed")
```

这项检查的意义是：不能仅仅因为生成了一个量化 ONNX 文件，就认为整数算子已经真正执行。

## 五、四组推理优化实验如何设计

真实实验矩阵：

```python
variants = [
    ("fp32-off", reg, 1, False),
    ("fp32", reg, 1, True),
    ("fp32-2t", reg, 2, True),
    ("qdq", q, 1, True),
]
```

| 实验组        | 模型      | 线程数 | 图优化 |
| ---------- | ------- | --- | --- |
| `fp32-off` | FP32    | 1   | 关闭  |
| `fp32`     | FP32    | 1   | 开启  |
| `fp32-2t`  | FP32    | 2   | 开启  |
| `qdq`      | 混合 INT8 | 1   | 开启  |

这是典型的控制变量实验：

- `fp32-off` vs `fp32`：研究计算图优化。
- `fp32` vs `fp32-2t`：研究线程数。
- `fp32` vs `qdq`：研究量化。

每组实验执行3次重复测量，每次包含20次 Warmup 和150次正式迭代。

### 如何避免实验顺序影响结果？

真实源码：

```python
for i in range(cfg["benchmark"]["repeats"]):
    for label, model, threads, graph in variants[
        :(-1 if i % 2 else 1)
    ]:
        ...
```

其含义是根据轮次改变实验顺序：

```text
第1轮：A → B → C → D
第2轮：D → C → B → A
第3轮：A → B → C → D
```

这样可以部分减轻温度、缓存及系统运行状态变化导致的固定顺序偏差，但无法彻底消除所有性能噪声。

### 量化模型为什么不会覆盖原模型？

```python
with tempfile.TemporaryDirectory() as tmp:
    q = Registry(cfg, Path(tmp))
```

量化模型被保存在独立的临时目录中，原始 FP32 制品始终保留。

这是优化工程中的重要习惯：候选模型和参考模型必须相互隔离，不能直接覆盖已经验证通过的模型。

## 六、为什么你的 INT8 量化实验没有成功？

这是本节课最值得掌握的内容，也是非常好的技术面试素材。

### 1. 原始实验结果

重新核实 [results.csv](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/ort/results.csv?utm_source=chatgpt.com)，以下为3轮实验的中位数：

| 指标            | FP32关闭图优化 | FP32    | FP32双线程 | INT8 QDQ |
| ------------- | --------- | ------- | ------- | -------- |
| P95 延迟(ms)    | 0.5241    | 0.6694  | 0.5396  | 0.6488   |
| 吞吐量(窗口/秒)     | 3708      | 2878    | 3064    | 3231     |
| 模型文件大小(bytes) | 16636     | 16636   | 16636   | 19728    |
| F1            | 0.42735   | 0.42735 | 0.42735 | 0.42735  |
| AP            | 0.48203   | 0.48203 | 0.48203 | 0.47906  |
| 判决一致率         | 100%      | 100%    | 100%    | 99.8564% |
| 最大输出误差        | 0         | 0       | 0       | 0.129096 |

这里的绝对延迟属于本次独立 EXP10 实验，不应与之前不同实验条件下的0.06491 ms直接比较。

### 2. 为什么模型文件反而变大？

**模型制品实际大小**

| 模型 | 制品大小 |
|---|---|
| FP32 | 16,636 B |
| INT8 QDQ | 19,728 B |

实际文件大小增加约18.59%。

因为 ONNX 模型文件并不只是由权重组成，还包括：

```text
ONNX 文件
    = 模型权重
    + 计算图结构
    + 算子属性
    + Shape 信息
    + Scale / Zero Point
    + QDQ 节点等额外信息
```

你的原始模型只有约16.6 KB，本身就非常小，而且只量化了部分算子。

因此节省下来的权重空间可能被新增量化参数及图结构开销抵消。

这是根据模型特点和 Profiling 记录得出的合理原因分析；当前实验没有逐项统计 ONNX 文件中每部分的字节数。

### 3. 为什么量化没有稳定提速？

读取真实 Profiling 文件后，可以确认：

| Profiling 指标 | FP32     | QDQ      |
| ------------ | -------- | -------- |
| 推理次数         | 25       | 25       |
| Node 执行事件数   | 400      | 950      |
| 累计 Node 事件时间 | 17362 μs | 10865 μs |

QDQ 表现出的部分算子累计时间有所降低，但执行事件数量明显增加。

量化版本还执行了以下真实算子：

| 算子                 | 累计耗时    |
| ------------------ | ------- |
| `DequantizeLinear` | 2279 μs |
| `QLinearConv`      | 1720 μs |
| `QuantizeLinear`   | 1660 μs |
| `ConvTranspose`    | 934 μs  |
| `Transpose`        | 741 μs  |
| `QGemm`            | 463 μs  |

这证明当前运行时确实执行了量化卷积和量化矩阵乘法，但同时也存在量化、反量化以及张量布局转换等额外操作。

对于小模型、Batch 1、CPU 推理，这些额外开销可能抵消整数算子的计算收益。

此外，正常 Benchmark 三轮结果波动明显：

| 轮次 | FP32 P95(ms) | QDQ P95(ms) |
| -- | ------------ | ----------- |
| 1  | 0.4732       | 0.6488      |
| 2  | 0.9884       | 0.6121      |
| 3  | 0.6694       | 0.8736      |

因此不能根据一次测量，甚至不能仅凭三轮中位数的小幅差异，就宣称量化获得稳定提速。

### 4. 为什么 F1 不变，量化仍然不合格？

这是本次实验最重要的质量问题。

真实量化结果：

```python
agreement = 0.9985637342908438
max_abs = 0.1290959119796753
allclose = False
```

2785个窗口中，有4个异常判决发生变化：

$$
2785\times(1-0.9985637)\approx4
$$

虽然最终 F1、Precision、Recall 和 FPR 不变，但这些指标只反映汇总统计结果，不代表每个时间点的异常判决保持一致。

例如，假设模型原来在时间点 A 误报，现在取消了 A 的误报，却在时间点 B 产生新的误报。

F1 可能完全不变，但是业务行为已经发生变化。

对比原始项目的 FP32 等价性要求：

| 门禁指标       | 要求       | QDQ实际结果  | 判断  |
| ---------- | -------- | -------- | --- |
| 最大绝对误差     | ≤0.00001 | 0.129096 | 不满足 |
| 判决一致率      | ≥99.9%   | 99.8564% | 不满足 |
| `allclose` | True     | False    | 不满足 |

所以应继续保留原始 FP32 模型。

需要明确的是，EXP10 脚本执行了对比评估并记录结果，但没有在最后针对上述全部指标编写自动拒绝的 `assert`。这里的“不满足门禁”是将实验结果与已有 FP32 等价性标准进行比较后得出的结论。

**一个好的推理优化工程师，并不是一定要让 INT8 模型成功上线，而是能够客观判断一个优化方案是否值得上线。**

### 5. 如果继续优化，应该怎么做？

针对当前实验，我建议按以下顺序：

1. 执行 ONNX 量化预处理和 Shape Inference（形状推断）。
2. 比较 FP32 与量化模型的逐层激活值，定位误差最大的算子。
3. 尝试只量化部分 Conv 或 Gemm，保留量化敏感层为 FP32。
4. 比较不同校准方法。
5. 在稳定的机器环境下增加重复实验次数。
6. 对更大模型和不同 Batch Size 验证量化收益。

仓库的 [run.log](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/ort/run.log?utm_source=chatgpt.com) 确实包含建议先进行量化预处理的警告，因此第1项是有实际依据的改进方向。

## 七、技术迁移与面试准备

### 1. ONNX Runtime、TensorRT、RKNN 有什么关系？

| 工具           | 主要应用               | 本课程可迁移的知识           |
| ------------ | ------------------ | ------------------- |
| ONNX Runtime | CPU、GPU 等不同环境的模型推理 | 已实际学习               |
| TensorRT     | NVIDIA GPU 推理与优化   | 计算图优化、算子融合、量化、性能评估  |
| RKNN         | 瑞芯微 NPU 模型转换与推理部署  | 量化校准、模型转换、算子支持、端侧验证 |

这些工具的实现机制和硬件支持不同，但是有一套共通的工程流程：

```text
训练好的模型
    ↓
模型导出
    ↓
计算图转换与优化
    ↓
选择精度 FP32 / FP16 / INT8
    ↓
目标硬件推理
    ↓
数值一致性与业务准确率验证
    ↓
延迟、吞吐量、内存评估
    ↓
质量门禁
    ↓
部署或拒绝候选模型
```

你现在学习的不是只能用于 ONNX Runtime 的知识，而是模型推理优化的一套通用工程方法。至于底层 GPU Kernel、TensorRT Engine 构建和实际 NPU 部署，还需要额外学习。

### 2. 核心面试题

**Q1：为什么 INT8 模型不一定比 FP32 模型快？**

量化收益取决于模型规模、硬件支持、算子实现、数据布局及量化转换成本。对于较小的模型，整数计算节省的时间可能被量化、反量化和额外算子调度开销抵消。因此需要通过 Profiling 和公平的 Benchmark 实验验证。

**Q2：静态量化与动态量化的区别是什么？**

静态量化通过代表性校准数据提前计算激活张量的量化参数，而动态量化在推理过程中计算激活量化参数。静态量化可以避免部分运行时参数计算开销，但需要保证校准数据具有合理代表性。

**Q3：你是如何进行模型量化实验的？**

我基于 ONNX Runtime 实现了静态 QDQ 量化，使用1921个训练集正常时间窗口进行校准，对 Conv、Gemm 算子实施量化，并启用 Per-channel 权重量化。随后通过算子级 Profiling、跨模型数值一致性、异常判决一致率及端到端 Benchmark 对优化结果进行了验证。

**Q4：为什么最终没有采用量化模型？**

虽然部分整数算子已经成功执行，但混合量化模型文件反而增大约18.59%，并且没有观察到稳定的端到端提速。同时，量化造成4个窗口的异常判决发生变化，未满足原有 FP32 等价性要求，因此最终保留 FP32 模型，并将量化作为后续优化方向。

本节课必须掌握的核心源码：

| 优先级 | 函数或类                | 掌握要求                     |
| --- | ------------------- | ------------------------ |
| P0  | `Variant.options()` | 理解 ORT 图优化与 Profiling 设置 |
| P0  | `profile()`         | 能够独立编写算子耗时分析             |
| P0  | `Calibration`       | 能够为新模型实现校准数据读取器          |
| P0  | `quantize_static()` | 理解主要量化参数及作用              |
| P0  | `main()` 实验循环       | 能设计公平的量化与推理优化实验          |
| P1  | `Registry.record()` | 理解候选制品隔离与记录              |

本次课程基于当前 GitHub 源码和真实实验记录，未重新运行量化实验，也未修改仓库。

**下一课：第18课《C++ ONNX Runtime 部署与端侧推理基础》。** 这是整个项目源码学习的最后一节课，将从 Python 推理转向 C++ 推理、CMake、内存缓冲区、动态链接库及未来边缘设备部署。
