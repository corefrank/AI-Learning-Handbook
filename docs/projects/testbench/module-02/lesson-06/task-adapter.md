---
title: 模块二 · 第6课：Task Adapter 与完整推理链路
label: Task Adapter 与完整推理链路
order: 1
tags:
  - Task Adapter
  - Resources
  - 推理链路
  - Pytest
---
# 模块二 · 第6课：Task Adapter 与完整推理链路

**模块二：模型部署与多后端推理架构｜建议学习时间：75分钟**

这是模块二的最后一节课，也是前六节课的综合串联。

前面我们分别学习了数据处理、AI 模型、模型制品管理、ONNX 转换和 Backend 抽象层。但是这些知识目前还是分散的。

今天我们要彻底搞明白：当测试平台执行下面这一行代码时，整个系统到底发生了什么？

```python
metrics, out, predictions = bench.evaluate("ort")
```

从原始通信 KPI 数据，到模型推理、异常判断、准确性评价，再到测试结果，全部串联起来。

我已经重新读取本节要求的全部六个核心源码文件，并补充核对了 `conftest.py`、`cache.py`、`quality.py`、架构文档及实际实验结果。

## 0. 本节学习安排

| 优先级 | 学习内容                             | 时间   |
| --- | -------------------------------- | ---- |
| P0  | Task Adapter、三层解耦架构              | 10分钟 |
| P0  | AnomalyDetectionTask 全部方法        | 15分钟 |
| P0  | Resources、懒加载、ExitStack          | 20分钟 |
| P0  | 完整追踪 `Resources.evaluate("ort")` | 15分钟 |
| P0  | compare 与跨后端一致性测试                | 5分钟  |
| P0  | 独立编码、面试与主动回忆                     | 10分钟 |
| P1  | 模型状态检查、资源隔离                      | 穿插学习 |
| P2  | 通用任务插件系统                         | 暂时跳过 |

本节最重要的是理解**数据预处理、模型加载、推理执行、结果分析如何实现自动化，以及这些模块如何协同工作**。这几乎直接对应了招聘 JD 的核心职责。

## 1. 什么是 Task Adapter（任务适配器）？

### 1.1 Backend 已经实现了推理，为什么还需要 Task？

回忆上一节：

```python
with backend("ort", reg) as s:
    out = s.infer(x)
```

假设输入：

```python
x = {"kpi": np.zeros((32, 1, 96), dtype=np.float32)}
```

Backend 返回：

```python
out = {"reconstruction": reconstruction_array}
```

此时，我们已经获得32个重构窗口。

但是，有几个问题还没有解决：

- 原始 CSV 文件中的 KPI 数据，如何转换成模型输入？
- 如何进行标准化和滑动窗口处理？
- 如何根据重构结果判断当前时间点是否异常？
- 如何计算 Precision、Recall、F1？
- 如何保证预测结果与真实标签一一对应？

这些都不是 Backend 应该负责的事情，而是**任务本身的业务逻辑**。

对于异常检测模型，输出需要转换成异常分数；对于目标检测模型，输出可能需要转换成边界框、类别和置信度。

因此，需要一个独立模块负责这些与具体 AI 任务有关的操作，这就是 Task Adapter。

### 1.2 三层解耦到底是什么？

| 层级 | 职责 | 位置 |
|---|---|---|
| **Test Engine：测试执行层** | 决定测试什么、使用哪个后端、如何判断通过或失败。 | conftest.py · tests/ · Resources |
| **Task Adapter：任务适配层** | 理解业务数据、预处理、后处理、评价指标。 | tasks.py · eon.py |
| **Backend：推理执行层** | 加载模型、执行计算、验证输入输出契约。 | backends.py · PyTorch / ONNX Runtime |

统一数据接口：TensorDict

Resources 负责协调 Task 和 Backend；Task 并不直接调用 Backend。

三层分别解决不同的问题：

| 层           | 解决的问题         | 不应该关心的事情          |
| ----------- | ------------- | ----------------- |
| Task        | 如何处理具体 AI 任务？ | 使用 PyTorch 还是 ORT |
| Backend     | 如何执行模型？       | 什么是通信 KPI 异常      |
| Test Engine | 如何组织测试及判断结果？  | 底层卷积如何计算          |

例如，同样是 ONNX Runtime：

| 操作   | EON 异常检测     | YOLOX 目标检测       |
| ---- | ------------ | ---------------- |
| 原始数据 | 时间序列         | 图片               |
| 预处理  | 标准化、建窗       | Resize、Padding 等 |
| 模型推理 | ORT          | ORT              |
| 后处理  | 重构误差、阈值      | 边界框解码、NMS        |
| 评价指标 | F1、Recall、AP | mAP 等            |

虽然两个任务的业务逻辑完全不同，但底层推理接口可以复用。

**Task 解决业务差异，Backend 解决运行框架差异，Test Engine 解决测试组织问题。**

这句话是本节最重要的架构知识。

## 2. Task Protocol：定义任务的统一接口（P0）

文件：[tasks.py](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/src/ai_model_testbench/tasks.py?utm_source=chatgpt.com)

真实源码：

```python
from typing import Protocol
import numpy as np
from .backends import TensorDict
from . import eon
class Task(Protocol):
    def preprocess(self, raw: np.ndarray) -> TensorDict: ...
    def postprocess(self, x: TensorDict, out: TensorDict) -> tuple: ...
    def evaluate(self, y: np.ndarray, result: tuple) -> dict: ...
```

上一节已经介绍过 Protocol，这里进一步理解它为什么出现在 Task 中。

项目希望不同 AI 任务都具备三项基本能力：

| 方法              | 输入        | 输出              |
| --------------- | --------- | --------------- |
| `preprocess()`  | 原始业务数据    | 模型输入 TensorDict |
| `postprocess()` | 模型输入及输出   | 业务预测结果          |
| `evaluate()`    | 真实标签及预测结果 | 评价指标字典          |

这三个方法构成了一个任务的通用接口。

可以用下面的伪代码理解：

```python
x = task.preprocess(raw)
out = backend.infer(x)
result = task.postprocess(x, out)
metrics = task.evaluate(labels, result)
```

其中，真正负责执行神经网络的是 Backend。

### 2.1 为什么 AnomalyDetectionTask 没有继承 Task？

真实代码是：

```python
class AnomalyDetectionTask:
    ...
```

而不是：

```python
class AnomalyDetectionTask(Task):
    ...
```

因为 Protocol 采用结构化类型思想。只要对象实现了符合要求的方法，就可以被静态类型检查工具视为满足该协议。

不过当前仓库中的 `Resources` 实际上直接实例化了 `AnomalyDetectionTask`，并没有建立一个完全通用的 Task Factory。

因此应准确理解：当前 Task Protocol 提供了接口设计基础，但项目尚未实现任意任务自动注册、动态加载的完整插件机制。

## 3. AnomalyDetectionTask 全部源码走读（P0）

这个类共有六个方法，加上构造函数，分别负责异常检测任务的不同阶段。

### 3.1 `__init__()`：初始化任务

```python
class AnomalyDetectionTask:
    def __init__(self, meta: dict):
        self.meta = meta
        self.k = meta["training"]["kpi"]
        self.w = meta["training"]["window"]
```

这里的 `meta` 就是第4课学习的 Manifest 字典，由 Registry 读取。

根据项目实际实验记录，可以提取出以下关键数据：

```python
meta = {
    "training": {"kpi": "A", "window": 96, ...},
    "mean": 3399.156746031746,
    "std": 2176.6187894068485,
    "threshold": 1.428100347518921,
    ...
}
```

以上省略了其他 Manifest 字段。

构造函数执行后：

| 属性          | 类型   | 实际内容    |
| ----------- | ---- | ------- |
| `self.meta` | dict | 模型完整元数据 |
| `self.k`    | str  | `"A"`   |
| `self.w`    | int  | `96`    |

为什么 Task 需要模型元数据？

因为预处理和后处理都必须使用训练时确定的业务参数。

如果训练时使用一套均值、标准差，推理时却使用另一套，那么即使模型权重完全正确，也可能产生错误预测。

### 3.2 `load_dataset()`：加载并划分数据

```python
def load_dataset(self) -> tuple:
    return eon.split(eon.load())
```

这里的 `eon` 是项目自己的 Python 模块 `eon.py`，不是第三方库。

对应真实代码：

```python
def load() -> pd.DataFrame:
    verify(DATA, SHA)
    frame = pd.read_csv(DATA, parse_dates=["Timestamp"])
    validate(frame)
    return frame
def split(df: pd.DataFrame) -> tuple:
    parts = (df.iloc[:2016], df.iloc[2016:2688], df.iloc[5664:])
    check_split(*parts)
    return parts
```

完整调用关系：

```text
Task.load_dataset()
    └── eon.load()
        ├── verify()：SHA256 校验
        ├── pd.read_csv()：读取 CSV
        └── validate()：数据质量检查
    └── eon.split()
        └── check_split()：检查时间划分
```

最终返回的 `parts` 是一个包含三个 Pandas DataFrame 的元组。

| 元素         | 数据集         | Shape       | 用途         |
| ---------- | ----------- | ----------- | ---------- |
| `parts[0]` | Fit         | `(2016,21)` | 训练及标准化参数拟合 |
| `parts[1]` | Calibration | `(672,21)`  | 异常阈值校准     |
| `parts[2]` | Test        | `(2880,21)` | 最终模型评价     |

为什么有21列？

因为数据包含一个 Timestamp、10个 KPI 数值列和10个异常标签列。

这些知识在模块一已经讲解，本节只需要记住返回对象的结构。

### 3.3 `validate_dataset()`：为什么还要再次校验？

真实源码：

```python
def validate_dataset(self, parts: tuple) -> None:
    eon.check_split(*parts)
    for key, value in eon.scaler(parts[0], self.k).items():
        if value != self.meta[key]:
            raise ValueError("scaler mismatch")
    if not np.isfinite(self.meta["threshold"]) or self.meta["threshold"] <= 0:
        raise ValueError("invalid threshold")
```

这里有一个值得注意的工程设计：模型文件正确，并不代表整个推理流程正确。

该方法验证三件事。

**① 数据划分是否符合时间约束。**

```python
eon.check_split(*parts)
```

`*parts` 是位置参数解包，相当于：

```python
eon.check_split(parts[0], parts[1], parts[2])
```

**② 标准化参数是否与训练数据匹配。**

`eon.scaler()` 的真实实现：

```python
def scaler(fit: pd.DataFrame, k: str) -> dict:
    return dict(mean=float(fit[k].mean()), std=float(fit[k].std(ddof=0)))
```

因此：

```python
eon.scaler(parts[0], "A")
```

返回类似：

```python
{
    "mean": 3399.156746031746,
    "std": 2176.6187894068485
}
```

然后将重新计算的数值与 Manifest 中的数值逐一比较。

如果有人错误修改了 Manifest 的 `mean`，即使 ONNX 文件没有任何损坏，也会触发：

```python
ValueError("scaler mismatch")
```

项目采用严格浮点相等检查。在固定数据和依赖环境中有利于发现变化，但跨版本、跨平台计算时可能过于严格，这是一个潜在的改进点。

**③ 异常检测阈值是否合法。**

```python
not np.isfinite(self.meta["threshold"])
```

检查阈值是否为 NaN 或无穷大。

```python
self.meta["threshold"] <= 0
```

拒绝非正数阈值。

这也是测试平台区别于普通推理脚本的地方：它不仅执行模型，还验证模型运行所依赖的条件是否可靠。

### 3.4 `generate_test_inputs()`：构造测试数据与真实标签

真实源码：

```python
def generate_test_inputs(self, parts: tuple) -> tuple:
    self.validate_dataset(parts)
    test = parts[2]
    return (
        test[self.k].to_numpy(copy=True),
        (test["Anomaly_" + self.k].to_numpy()[self.w - 1 :] != 0).astype(int),
        test.Timestamp.to_numpy()[self.w - 1 :],
    )
```

这是本节非常重要的一个函数。

返回三个对象：

```python
raw, y, ts = task.generate_test_inputs(parts)
```

| 变量    | Shape     | 内容               |
| ----- | --------- | ---------------- |
| `raw` | `(2880,)` | 原始 KPI A 时间序列    |
| `y`   | `(2785,)` | 对齐后的真实异常标签，整数0或1 |
| `ts`  | `(2785,)` | 对齐后的时间戳          |

逐行理解。

```python
test[self.k].to_numpy(copy=True)
```

相当于：

```python
test["A"].to_numpy(copy=True)
```

将 Pandas Series 转为 NumPy 数组，并请求创建独立副本。

接下来：

```python
test["Anomaly_" + self.k].to_numpy()
```

相当于：

```python
test["Anomaly_A"].to_numpy()
```

原始标签可能是：

```python
[0, 0, -1, 0, 1, ...]
```

执行：

```python
labels != 0
```

得到：

```python
[False, False, True, False, True, ...]
```

再执行：

```python
.astype(int)
```

得到：

```python
[0, 0, 1, 0, 1, ...]
```

因此，无论是向上异常还是向下异常，都统一视为异常正类。

### 3.5 为什么标签从第95个索引开始？

因为一个输入窗口包含96个时间点，而模型预测针对窗口最后一个时间点。

索引从0开始，图中省略了中间大量时间点。

因此：

$$
2880-96+1=2785
$$

第一个窗口对应原始索引95，最后一个窗口对应原始索引2879。

所以代码执行：

```python
labels[95:]
timestamps[95:]
```

但原始 KPI 数据仍然保留完整2880点。

如果将原始数据也先截掉95点，就会损失构建最初窗口所需要的历史数据。

## 4. preprocess、postprocess、evaluate：任务适配器的核心（P0）

### 4.1 preprocess()：从原始序列变成模型输入

真实源码：

```python
def preprocess(self, raw: np.ndarray) -> TensorDict:
    return {"kpi": eon.windows(raw, self.meta)}
```

真正的计算逻辑位于 `eon.py`：

```python
def windows(series: np.ndarray, meta: dict) -> np.ndarray:
    w = meta["training"]["window"]
    if series.ndim != 1 or len(series) < w or not np.isfinite(series).all():
        raise ValueError("invalid series")
    a = ((series - meta["mean"]) / meta["std"]).astype("float32")
    return np.lib.stride_tricks.sliding_window_view(a, w)[:, None, :].copy()
```

数据转换过程：

| 操作 | 形状或类型 | 说明 |
|---|---|---|
| 原始序列 raw | (2880,) | KPI A 原始数值 |
| 标准化 a | (2880,) | 减训练均值、除训练标准差，转换 float32 |
| sliding_window_view(a, 96) | (2785, 96) | 生成滑动窗口视图 |
| [:, None, :] | (2785, 1, 96) | 增加 Channel 维度 |
| .copy() | (2785, 1, 96) | 复制为独立数组 |
| {"kpi": array} | TensorDict | 包装为 Backend 统一输入 |

上一模块虽然讲过滑动窗口，这里再补充一个工程知识：**View 和 Copy 的区别。**

`sliding_window_view()` 返回共享底层数据的视图。相邻窗口大量重叠，因此不需要一开始就为每个窗口复制96个数据。

而最后的 `.copy()` 将这些窗口物化为独立数组，避免滑动窗口之间继续共享重叠的底层存储，也便于后续推理使用。

代价是额外内存占用。

对于当前项目，最终输入数组本身的数据大小为：

$$
2785\times1\times96\times4=1,069,440\text{ bytes}
$$

约1.02 MiB，不包含其他对象及运行时开销。

对于当前数据规模，这种处理方式是合理的；对于非常大的数据集，则可能需要考虑按批次生成窗口。

### 4.2 postprocess()：从重构张量变成异常预测

真实源码：

```python
def postprocess(self, x: TensorDict, out: TensorDict) -> tuple:
    score = eon.scores(x["kpi"], out["reconstruction"])
    return score, score > self.meta["threshold"]
```

其中 `eon.scores()`：

```python
def scores(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    return np.square(x[:, 0, -1] - out[:, 0, -1])
```

输入和输出张量的 Shape 都是：

```python
(2785, 1, 96)
```

执行：

```python
x[:, 0, -1]
```

表示：

| 索引   | 含义          |
| ---- | ----------- |
| `:`  | 选择全部2785个窗口 |
| `0`  | 选择第一个通道     |
| `-1` | 选择窗口最后一个时间点 |

所以：

```python
x[:, 0, -1].shape    # (2785,)
out[:, 0, -1].shape  # (2785,)
```

然后进行逐元素相减并平方。

$$
s_i=(x_{i,0,95}-\hat{x}_{i,0,95})^2
$$

这里不是整个窗口的 MSE，而是最后一个时间点的平方重构误差。

**异常检测计算模拟器**

<InferenceLab mode="score">

使用仓库真实阈值，输入和重构数值为可调教学示例。

标准化真实值

**2.00**

模型重构值

**0.50**

$$
s=(2.00-(0.50))^2=2.2500
$$

预测为异常：True

2.2500 > 1.4281

</InferenceLab>

最终：

```python
return score, score > self.meta["threshold"]
```

返回一个包含两个 NumPy 数组的元组：

```python
(
    array([0.03, 2.25, 0.18, ...]),       # 异常分数
    array([False, True, False, ...])     # 异常预测
)
```

这里的具体数值仅为示例。

| 对象            | Shape     | Dtype   |
| ------------- | --------- | ------- |
| `score`       | `(2785,)` | float32 |
| `predictions` | `(2785,)` | bool    |

### 4.3 evaluate()：计算模型准确性指标

真实源码：

```python
def evaluate(self, y: np.ndarray, result: tuple) -> dict:
    return eon.metrics(y, result[0], self.meta["threshold"])
```

注意，这里传递的是：

```python
result[0]
```

也就是连续的异常分数，而不是已经二值化的预测结果。

为什么？

因为 F1、Precision、Recall 可以由二分类预测计算，而 AP 需要使用连续分数来评价模型在不同阈值下的排序能力。

`eon.metrics()` 真实源码：

```python
def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    p = score > threshold
    return dict(
        n=len(y),
        positives=int(y.sum()),
        precision=float(precision_score(y, p, zero_division=0)),
        recall=float(recall_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        ap=float(average_precision_score(y, score)),
        fpr=float(p[y == 0].mean()),
    )
```

其中 `precision_score`、`recall_score`、`f1_score` 和 `average_precision_score` 都来自 `sklearn.metrics`。

重点解释最后一行：

```python
p[y == 0].mean()
```

这是 NumPy 布尔索引。

- `y == 0`：选出所有真实正常的样本。
- `p[y == 0]`：取得这些样本的模型预测。
- `.mean()`：计算其中预测为 True 的比例。

因此：

$$
FPR=\frac{FP}{FP+TN}
$$

这就是正常样本被错误报警的比例。

### 4.4 项目真实评价结果

我核对了仓库中的 [accuracy.csv](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/experiments/p0/summaries/accuracy.csv?utm_source=chatgpt.com)。

| 指标        | PyTorch | ONNX Runtime |
| --------- | ------- | ------------ |
| 测试窗口数     | 2785    | 2785         |
| 真实异常数     | 33      | 33           |
| Precision | 29.76%  | 29.76%       |
| Recall    | 75.76%  | 75.76%       |
| F1        | 0.42735 | 0.42735      |
| AP        | 0.48203 | 0.48203      |
| FPR       | 2.14%   | 2.14%        |

进一步根据这些已记录的指标，可以反推出混淆矩阵：

**Confusion Matrix（混淆矩阵）**

由仓库记录的样本数及 Precision、Recall 推导，非本次重新执行模型得到。

33个真实异常中，模型成功发现25个，漏掉8个，同时产生59个误报。

因此，面试中不能说模型的准确性非常高。更准确的表达是：

**当前模型在固定合成通信数据上获得一定异常检测能力，主要用于验证测试平台的功能；转换为 ONNX 后，没有观察到该测试集上的任务准确性下降。**

项目的主要价值是测试工程和推理平台，而不是异常检测算法达到领先水平。

## 5. Resources：为什么项目还需要一个资源管理器？（P0）

目前我们已经有了三个独立模块：

```text
Registry
AnomalyDetectionTask
Backend
```

它们各自拥有不同职责。

如果没有 `Resources`，那么每次测试都可能需要手动编写以下代码：

```python
reg = Registry(cfg)
task = AnomalyDetectionTask(reg.metadata())
parts = task.load_dataset()
raw, y, ts = task.generate_test_inputs(parts)
x = task.preprocess(raw)
with backend("ort", reg) as s:
    out = s.infer(x)
    result = task.postprocess(x, out)
    metrics = task.evaluate(y, result)
```

这段代码是根据项目真实接口组织的教学示例。

对于一次推理没有问题，但是对于142项自动化测试，就可能出现大量重复的数据加载、模型加载、预处理及资源管理代码。

因此项目设计了 `Resources` 类。

### 5.1 Resources 的职责

Resources 可以理解为一个**推理资源管理与流程协调对象**。

它负责：

| 功能       | 对应实现                 |
| -------- | -------------------- |
| 管理模型版本   | Registry             |
| 管理业务任务   | AnomalyDetectionTask |
| 准备数据     | 加载、验证、预处理            |
| 管理推理后端   | sessions 字典          |
| 协调推理过程   | evaluate()           |
| 管理资源生命周期 | ExitStack            |
| 收集资源使用统计 | Counter              |

它本身不实现卷积计算，也不实现异常检测算法，而是将现有模块组织起来。

这是软件工程中的 Composition（组合）思想。

### 5.2 组合与继承有什么区别？

上一节的 Backend 使用了继承：

```python
class PyTorchBackend(Backend):
    ...
```

本节的 Resources 使用了组合：

```python
class Resources:
    def __init__(self, cfg, counts):
        self.reg = Registry(cfg)
        self.task = AnomalyDetectionTask(self.reg.metadata())
```

| 关系 | 英文    | 含义                               |
| -- | ----- | -------------------------------- |
| 继承 | Is-a  | PyTorchBackend 是一种 Backend       |
| 组合 | Has-a | Resources 拥有一个 Registry 和一个 Task |

Resources 并不是一种 Registry，也不是一种 Backend，所以不应该继承它们。

它只是使用这些对象完成更复杂的任务。

## 6. Resources.init()：完整的数据准备阶段

文件：[resources.py](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/src/ai_model_testbench/resources.py?utm_source=chatgpt.com)

真实源码：

```python
from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from .backends import backend
from .registry import Registry
from .tasks import AnomalyDetectionTask
class Resources:
    def __init__(self, cfg: dict, counts: Counter):
        start = perf_counter()
        self.cfg = cfg
        self.counts = counts
        self.reg = Registry(cfg)
        self.task = AnomalyDetectionTask(self.reg.metadata())
        self.parts = self.task.load_dataset()
        counts["data_loads"] += 1
        self.raw, self.y, self.ts = self.task.generate_test_inputs(self.parts)
        self.x = self.task.preprocess(self.raw)
        counts["preprocess"] += 1
        self.stack = ExitStack()
        self.sessions = {}
        self.initial_state = {}
        counts["prepare_s"] += perf_counter() - start
```

省略了类的说明字符串，其余保持原样。

### 6.1 Counter 是什么？

```python
from collections import Counter
```

`Counter` 来自 Python 标准库，可以理解为一个特别适合统计次数的字典。

与普通字典相比，它有一个便利之处：访问不存在的 Key 时，返回0。

```python
from collections import Counter
counts = Counter()
counts["model_loads"] += 1
counts["model_loads"] += 1
print(counts)
# Counter({'model_loads': 2})
```

如果使用普通空字典：

```python
counts = {}
counts["model_loads"] += 1
```

由于这个 Key 尚不存在，会产生 `KeyError`。

项目使用 Counter 统计模型加载、数据读取、预处理次数以及准备耗时等。

虽然 Counter 常用于整数计数，但当前项目也使用它累加浮点时间。

### 6.2 perf_counter() 是什么？

```python
from time import perf_counter
start = perf_counter()
# 执行某些操作
elapsed = perf_counter() - start
```

这是 Python 标准库提供的高精度性能计时函数，适合测量一段代码执行了多少秒。

它不是用于显示当前日期时间的函数。真正有意义的是两次调用之间的差值。

项目执行：

```python
counts["prepare_s"] += perf_counter() - start
```

将本次资源准备耗时累加到统计字典中。

第11课会深入学习延迟测量、P50、P95、P99 和 Benchmark。

### 6.3 初始化后的 Resources 对象是什么样？

假设执行：

```python
counts = Counter()
r = Resources(cfg, counts)
```

那么 `r` 包含以下属性：

| 属性                | 类型                   | 内容                 |
| ----------------- | -------------------- | ------------------ |
| `r.cfg`           | dict                 | 完整配置               |
| `r.counts`        | Counter              | 资源统计               |
| `r.reg`           | Registry             | 模型制品管理器            |
| `r.task`          | AnomalyDetectionTask | 异常检测任务             |
| `r.parts`         | tuple                | 三个 DataFrame       |
| `r.raw`           | ndarray              | `(2880,)`          |
| `r.y`             | ndarray              | `(2785,)`          |
| `r.ts`            | ndarray              | `(2785,)`          |
| `r.x`             | TensorDict           | `kpi: (2785,1,96)` |
| `r.stack`         | ExitStack            | 上下文资源管理器           |
| `r.sessions`      | dict                 | 初始为空               |
| `r.initial_state` | dict                 | 初始为空               |

此时非常重要的一点是：

**数据已经加载并完成预处理，但 PyTorch 和 ONNX Runtime 模型都还没有被加载。**

为什么？

因为测试平台不知道接下来会使用哪个推理后端。如果一开始把所有模型都加载到内存，就可能浪费时间和资源。

这就涉及懒加载。

## 7. 懒加载（Lazy Loading）与资源复用

### 7.1 什么是懒加载？

懒加载就是在资源真正被使用时，才执行加载操作。

对比两种方式：

```python
# 立即加载：设计反例
self.sessions = {
    "torch": load_torch_model(),
    "ort": load_ort_model()}
```

只要创建 Resources，就加载两个模型，无论之后是否使用。

而懒加载：

```python
self.sessions = {}
```

只有第一次执行：

```python
r.session("ort")
```

才加载 ORT 模型。

之后再次执行相同操作，直接返回已有模型。

懒加载负责避免不必要的首次加载；资源复用负责避免后续的重复加载。这是两个相关但不完全相同的概念。

### 7.2 session() 完整真实源码

```python
def session(self, name: str):
    if name not in self.sessions:
        start = perf_counter()
        self.sessions[name] = self.stack.enter_context(backend(name, self.reg))
        if name == "torch":
            self.initial_state[name] = self.model_state()
        self.counts["model_loads"] += 1
        self.counts["prepare_s"] += perf_counter() - start
    return self.sessions[name]
```

重点理解：

```python
if name not in self.sessions:
```

如果对应模型已经存在，则不会再次调用 `backend()`，也不会再次执行模型加载。

**Resources 懒加载模拟器**

<InferenceLab mode="sessions">

模拟一次新建 Resources 后的会话请求过程。

session("torch")

session("ort")

会话请求次数

**0**

实际模型加载次数

**0**

self.sessions

{}

重新开始模拟

这是根据源码构建的教学模拟，不是实际性能实验。

</InferenceLab>

### 7.3 最复杂的一行代码

```python
self.sessions[name] = self.stack.enter_context(backend(name, self.reg))
```

假设 `name = "ort"`，可以展开为：

```python
obj = backend("ort", self.reg)
loaded_obj = self.stack.enter_context(obj)
self.sessions["ort"] = loaded_obj
```

第一个对象：

```python
obj = backend("ort", self.reg)
```

通过上一节学习的工厂函数，创建一个 `ONNXRuntimeBackend` 实例。

但此时只是创建对象，模型尚未加载。

第二步：

```python
loaded_obj = self.stack.enter_context(obj)
```

调用 Backend 的 `__enter__()`，从而加载模型。

第三步：

```python
self.sessions["ort"] = loaded_obj
```

将已经加载模型的 Backend 实例放入字典中。

这里容易混淆两个层次的 session：

| 表达式                           | 实际对象                    |
| ----------------------------- | ----------------------- |
| `r.sessions`                  | 管理多个 Backend 的字典        |
| `r.sessions["ort"]`           | ONNXRuntimeBackend 对象   |
| `r.sessions["ort"].session`   | ORT InferenceSession 对象 |
| `r.sessions["torch"]`         | PyTorchBackend 对象       |
| `r.sessions["torch"].session` | Autoencoder 模型对象        |

理解这几个对象的区别，后面阅读源码就不会混乱。

## 8. ExitStack：动态管理多个上下文资源（P0）

### 8.1 为什么普通 with 不够方便？

上一节学习了：

```python
with backend("torch", reg) as s:
    out = s.infer(x)
```

假设同时使用两个后端，可以写：

```python
with backend("torch", reg) as a:
    with backend("ort", reg) as b:
        out_a = a.infer(x)
        out_b = b.infer(x)
```

但是 Resources 的情况比较特殊。

它可能在第一次测试中加载 PyTorch，在第三次测试中加载 ORT，在第十次测试中继续使用 PyTorch。

也就是说，资源在什么时候创建、创建几个，取决于后续测试的实际需求。

普通的嵌套 `with` 不适合这种动态加载场景。

### 8.2 ExitStack 是什么？

```python
from contextlib import ExitStack
```

ExitStack 是 Python 标准库提供的上下文管理工具。

可以将多个上下文管理器动态登记到同一个 Stack 中，然后统一退出。

下面是基于项目真实 Backend 的教学示例：

```python
stack = ExitStack()
a = stack.enter_context(backend("torch", reg))
b = stack.enter_context(backend("ort", reg))
# 此时两个后端都已经完成模型加载
out_a = a.infer(x)
out_b = b.infer(x)
stack.close()
```

`enter_context()` 会调用对象的 `__enter__()`，并登记后续需要执行的 `__exit__()`。

`close()` 则按照后进先出的顺序执行已经登记的退出操作。

假设先加载 PyTorch，再加载 ORT，关闭时按相反顺序退出。

这里的 Stack 可以理解为栈，即后进先出（LIFO，Last In First Out）的数据结构。

### 8.3 Resources.close()

真实源码：

```python
def close(self) -> None:
    self.stack.close()
```

之后 ExitStack 依次执行各 Backend 的：

```python
def __exit__(self, *args) -> None:
    self.close()
```

进而执行：

```python
def close(self) -> None:
    self.session = None
```

完整调用链：

```text
Resources.close()
    → ExitStack.close()
        → Backend.__exit__()
            → Backend.close()
                → self.session = None
```

这里要注意两个局限：

第一，`Resources.close()` 并没有清空 `self.sessions` 字典，只是关闭了里面的 Backend。因此不应该关闭后继续直接复用同一个 Resources 对象。

第二，ExitStack 并不是在对象创建后就自动保证资源释放。仍然需要通过上层生命周期管理正确调用 `close()`。

项目中的 Pool 和 Pytest Fixture 承担这项职责，第9课会详细介绍。

## 9. model_state()：怎样发现模型被测试代码意外修改？（P1）

Resources 中还有一个比较有意思的方法。

真实源码：

```python
def model_state(self) -> tuple:
    net = self.sessions["torch"].session
    if net is None:
        return ()
    return (
        tuple(m.training for m in net.modules()),
        tuple((id(p), p._version) for p in [*net.parameters(), *net.buffers()]),
    )
```

为什么要检查模型状态？

假设多个测试共享同一个 PyTorch 模型，其中一个测试不小心执行：

```python
net.train()
```

或者原地修改模型权重，那么后续测试就可能在被污染的模型上运行。

### 9.1 第一部分：检查模型的运行模式

```python
tuple(m.training for m in net.modules())
```

`net.modules()` 遍历模型及内部子模块。

`m.training` 是一个布尔值，表示该模块当前是否处于训练模式。

项目在模型加载之后记录这个状态。

如果后续测试改变了模型或某个子模块的训练模式，就可能被发现。

### 9.2 第二部分：检查参数及 Buffer

```python
tuple((id(p), p._version) for p in [*net.parameters(), *net.buffers()])
```

它对每个参数和 Buffer 记录：

| 属性           | 作用                  |
| ------------ | ------------------- |
| `id(p)`      | Python 对象身份标识       |
| `p._version` | PyTorch 张量内部的版本计数信息 |

普通原地修改操作通常会改变张量的版本计数。

项目在首次加载模型时执行：

```python
self.initial_state[name] = self.model_state()
```

之后 Pool 可以将当前状态与初始状态比较。

如果发现模型状态发生变化，就销毁共享资源，避免继续使用可能被污染的模型。

**局限：** 这不是对所有参数内容进行哈希校验，`_version` 也属于内部属性，无法保证发现所有绕过正常机制的修改。因此它是一种低成本的状态污染检查，而不是完整的安全机制。

第9课会将它与缓存失效、测试隔离一起详细讲解。

## 10. 完整追踪 Resources.evaluate("ort")（P0，必学）

这是本节课最重要的部分。

现在，前面学习的所有对象都已经准备好了。我们正式执行：

```python
metrics, out, predictions = r.evaluate("ort")
```

### 10.1 evaluate() 完整真实源码

```python
def evaluate(self, name: str, raw=None) -> tuple:
    if raw is not None:
        self.counts["perturbed_or_prefix_preprocess"] += 1
    x = self.x if raw is None else self.task.preprocess(raw)
    out = self.session(name).infer(x)
    scores = self.task.postprocess(x, out)
    n = len(scores[0])
    self.counts["windows"] += n
    return self.task.evaluate(self.y[:n], scores), out, scores[1]
```

虽然只有几行代码，但它就是整个项目模型评价 Pipeline 的核心协调函数。

我们逐行分析。

### 10.2 第一步：取得模型输入

```python
x = self.x if raw is None else self.task.preprocess(raw)
```

这是 Python 三元条件表达式，等价于：

```python
if raw is None:
    x = self.x
else:
    x = self.task.preprocess(raw)
```

由于调用的是：

```python
r.evaluate("ort")
```

没有传入 `raw`，因此直接复用初始化时已经处理好的 `self.x`。

```python
x = {"kpi": array(...)}
```

Shape 为 `(2785,1,96)`，Dtype 为 float32。

这里没有重新解析 CSV，也没有重新进行标准化和滑动窗口处理。

### 10.3 第二步：加载后端并执行推理

```python
out = self.session(name).infer(x)
```

将其拆开：

```python
s = self.session("ort")
out = s.infer(x)
```

假设这是第一次使用 ORT。

内部实际发生：

```text
Resources.session("ort")
    → backend("ort", self.reg)
        → ONNXRuntimeBackend.__init__()（继承自 Backend）
    → ExitStack.enter_context()
        → Backend.__enter__()
            → ONNXRuntimeBackend.load()
                → Registry.path("ort")
                → SHA256 校验
                → ort.InferenceSession()
                → Provider 检查
                → 图元数据检查
```

接下来：

```text
Backend.infer(x)
    → check(x, self.inputs, dims)
    → ONNXRuntimeBackend.run(x)
        → session.run(["reconstruction"], x)
    → check(out, self.outputs, dims)
    → return out
```

最终获得：

```python
out = {
    "reconstruction": array(...)
}
```

Shape 为 `(2785,1,96)`。

特别注意：这里是一次性将2785个窗口传给模型，而不是按照配置中的 Batch 32 分成许多次推理。

当前 `Resources.evaluate()` 用于完整数据集评价；性能测试中的分批推理是另外一套流程，后续会讲解。

### 10.4 第三步：计算异常分数及预测

```python
scores = self.task.postprocess(x, out)
```

调用：

```python
score = np.square(
    x["kpi"][:, 0, -1] -
    out["reconstruction"][:, 0, -1]
)
```

然后使用阈值：

```python
predictions = score > 1.428100347518921
```

注意，`scores` 在 `Resources.evaluate()` 里面实际上是一个元组，而不是单独的异常分数数组。

```python
scores = (score, predictions)
```

因此：

```python
scores[0]  # 连续异常分数，Shape=(2785,)
scores[1]  # 布尔异常预测，Shape=(2785,)
```

### 10.5 第四步：对齐标签并统计窗口数量

```python
n = len(scores[0])
self.counts["windows"] += n
```

当前情况下：

```python
n = 2785
```

然后：

```python
self.y[:n]
```

取得对应的真实异常标签。

为什么不直接传入全部 `self.y`？

因为项目还需要进行长度扰动测试，例如只保留原始数据的一部分。

假设只使用最初1440个时间点，则：

$$
1440-96+1=1345
$$

因此模型只会产生1345个预测，需要使用前1345个已经对齐的标签。

**输入长度与标签对齐模拟**

<InferenceLab mode="windows">

原始序列长度

**2,880**

窗口长度

**96**

有效窗口数 n

**2785**

raw\.shape = (2880,)

x["kpi"].shape = (2785, 1, 96)

predictions.shape = (2785,)

y[:2785].shape = (2785,)

</InferenceLab>

此逻辑要求缩短后的序列是原始序列的前缀，且时间顺序保持一致。

如果传入的是任意位置截取的数据，或者数据经过重新排序，直接使用 `self.y[:n]` 就不一定正确。

这是当前实现的适用边界。

### 10.6 第五步：返回完整评价结果

```python
return self.task.evaluate(self.y[:n], scores), out, scores[1]
```

返回一个包含三个元素的元组。

| 返回值           | 类型         | 内容                           |
| ------------- | ---------- | ---------------------------- |
| `metrics`     | dict       | F1、Recall、Precision、AP、FPR 等 |
| `out`         | TensorDict | 原始模型重构结果                     |
| `predictions` | ndarray    | 布尔异常预测                       |

为什么不只返回 metrics？

因为测试平台需要三个不同层次的结果。

| 结果          | 用途          |
| ----------- | ----------- |
| metrics     | 验证业务准确性     |
| out         | 验证跨后端数值一致性  |
| predictions | 验证最终分类结果一致性 |

只比较 F1 是不够的。两个模型即使具有相同的 F1，也可能在不同样本上作出错误预测。

这就是为什么模型测试平台需要保留多个层次的输出。

## 11. 完整 Pipeline 总图

这是整个模块二最值得反复复习的一张图。

**阶段一：Resources 初始化**

```mermaid
flowchart TD
  A["Registry(cfg).metadata()<br/>读取模型版本、标准化参数、阈值及输入输出规格"]
  B["Task.load_dataset()<br/>EON CSV → Fit / Calibration / Test"]
  C["Task.generate_test_inputs()<br/>raw: (2880,)；y、ts: (2785,)"]
  D["Task.preprocess(raw)<br/>x = {kpi: ndarray (2785,1,96)}"]
  A --> B --> C --> D
```

**阶段二：Resources.evaluate("ort")**

```mermaid
flowchart TD
  A["Resources.session(#quot;ort#quot;)<br/>懒加载并复用 ONNXRuntimeBackend"]
  B["Backend.infer(x)<br/>输入检查 → ORT 推理 → 输出检查"]
  A --> B
```

> [!note]+ 粘贴稿说明
> 原图中 `out =` 右侧内容未随原文复制。

```mermaid
flowchart TD
  A["Task.postprocess(x, out)<br/>异常分数及布尔预测：(2785,)"]
  B["Task.evaluate(y, scores)<br/>sklearn.metrics → 评价指标字典"]
  C["metrics<br/>评价指标"]
  D["out<br/>重构张量"]
  E["predictions<br/>异常预测"]
  F["Pytest Test Engine<br/>准确性判断、一致性比较、质量门禁、记录结果"]
  A --> B --> C
  A --> E
  C & D & E --> F
```

如果面试官让你现场在白板上介绍项目架构，建议你从这条 Pipeline 开始讲解。

不要一上来就罗列 Python、Pytest、ONNX Runtime、Docker 等技术名词，而是说明每个技术解决了什么问题，以及数据在不同模块之间如何传递。

## 12. raw 参数为什么存在？鲁棒性测试的基础

回到：

```python
def evaluate(self, name: str, raw=None) -> tuple:
    if raw is not None:
        self.counts["perturbed_or_prefix_preprocess"] += 1
    x = self.x if raw is None else self.task.preprocess(raw)
```

它允许两种使用方式。

```python
# 正常数据评价
r.evaluate("ort")
# 使用修改后的原始数据进行评价
r.evaluate("ort", modified_raw)
```

例如我们希望测试 KPI 数据受到噪声干扰时，模型准确性如何变化。

基于项目真实接口的教学示例：

```python
rng = np.random.default_rng(42)
noisy_raw = r.raw + rng.normal(0, 100, size=r.raw.shape)
clean_metrics, _, _ = r.evaluate("ort")
noisy_metrics, _, _ = r.evaluate("ort", noisy_raw)
drop = clean_metrics["f1"] - noisy_metrics["f1"]
```

这里不会重新加载 ORT 模型，只会对改变后的原始数据重新执行预处理、推理及评价。

仓库真实鲁棒性测试则使用：

```python
raw = perturb(bench.raw, kind, level, bench.task.meta)
base, _, _ = bench.evaluate(
    engine, bench.raw[:len(raw)] if kind == "length" else None)
result, _, _ = bench.evaluate(engine, raw)
```

它使用项目自己的 `perturb()` 函数构造不同扰动场景。

如果是长度扰动，基准结果也必须在相同长度的数据上计算，避免因为比较对象的样本数量不同而产生不公平的评价。

完整扰动方法将在第10课学习。

## 13. compare()：如何比较两种推理后端？（P0）

文件：[compare.py](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/src/ai_model_testbench/compare.py?utm_source=chatgpt.com)

现在我们已经可以执行：

```python
torch_metrics, torch_out, torch_pred = r.evaluate("torch")
ort_metrics, ort_out, ort_pred = r.evaluate("ort")
```

两者共享完全相同的数据预处理、后处理及评价逻辑。

接下来需要回答：如何证明 PyTorch 和 ORT 的输出足够一致？

### 13.1 完整真实源码

```python
import numpy as np
from .backends import TensorDict
def compare(ref: TensorDict, candidate: TensorDict, policy: dict) -> dict:
    if ref.keys() != candidate.keys() or any(ref[k].shape != candidate[k].shape for k in ref):
        raise ValueError("incompatible outputs")
    a, b = [np.concatenate([out[k].ravel() for k in ref]) for out in (ref, candidate)]
    d = np.abs(a - b)
    return dict(
        max_abs=float(d.max()),
        mean_abs=float(d.mean()),
        max_relative=float((d / np.maximum(np.abs(a), policy["atol"])).max()),
        allclose=bool(np.allclose(b, a, rtol=policy["rtol"], atol=policy["atol"])),
    )
```

### 13.2 ref、candidate、policy 分别是什么？

| 参数          | 含义      | 项目示例       |
| ----------- | ------- | ---------- |
| `ref`       | 参考模型输出  | PyTorch 输出 |
| `candidate` | 待比较模型输出 | ORT 输出     |
| `policy`    | 比较规则配置  | 误差容忍度      |

参考结果不一定是真实正确答案。这里的 PyTorch 输出被当作模型转换一致性测试的参考，并不是 EON 的真实标签。

### 13.3 为什么要 ravel() 和 concatenate()？

下面这一行比较难读：

```python
a, b = [np.concatenate([out[k].ravel() for k in ref]) for out in (ref, candidate)]
```

等价展开：

```python
a_list = []
b_list = []
for k in ref:
    a_list.append(ref[k].ravel())
    b_list.append(candidate[k].ravel())
a = np.concatenate(a_list)
b = np.concatenate(b_list)
```

`ravel()` 将多维数组展平为一维数组。

当前项目：

```python
ref["reconstruction"].shape  # (2785, 1, 96)
ref["reconstruction"].ravel().shape  # (267360,)
```

`np.concatenate()` 将多个一维数组拼接起来。

虽然当前 Autoencoder 只有一个输出，但这样设计可以支持具有多个输出张量的模型进行统一比较。

### 13.4 四个数值指标

```python
d = np.abs(a - b)
```

`d` 保存每个元素的绝对误差。

| 指标             | 计算方式             | 含义            |
| -------------- | ---------------- | ------------- |
| `max_abs`      | `d.max()`        | 最坏的单元素绝对误差    |
| `mean_abs`     | `d.mean()`       | 所有元素平均绝对误差    |
| `max_relative` | 误差除以参考值绝对值，分母设下限 | 最大相对误差        |
| `allclose`     | `np.allclose()`  | 所有元素是否满足误差容忍度 |

相对误差部分：

```python
d / np.maximum(np.abs(a), policy["atol"])
```

为什么使用 `np.maximum()`？

假设参考值非常接近0，那么直接除以参考值会产生巨大的相对误差，甚至除零。

因此项目将分母最小值限制为 `atol`。

对于 `allclose`：

$$
|b_i-a_i|\leq \mathrm{atol}+\mathrm{rtol}|a_i|
$$

项目实际配置：

```yaml
max_abs: 0.00001
atol: 0.00001
rtol: 0.0001
min_agreement: 0.999
```

这些属于模型一致性判断的具体质量标准。

第12课会详细讲解如何设置质量门禁及误差容忍度，本节先理解比较函数的数据流。

## 14. 与真正的 Pytest 测试连接起来

到这里，我们终于可以阅读岗位最相关的一段实际测试代码了。

文件：`tests/model/test_validation.py`

### 14.1 准确性测试

```python
@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])
```

这段代码实际上只做三件事。

| 代码                       | 职责                  |
| ------------------------ | ------------------- |
| `bench.evaluate(engine)` | 自动完成完整模型评价 Pipeline |
| `record(**m)`            | 记录实际评价指标            |
| `quality.accuracy()`     | 判断是否达到准确性要求         |

其中：

```python
m, _, _ = bench.evaluate(engine)
```

表示只使用三个返回值中的第一个，也就是 metrics。

真实的准确性门禁：

```python
def accuracy(result: dict, p: dict) -> None:
    for k in ("f1", "recall"):
        limit(k, result[k], p["min_" + k], True)
```

这会依据配置检查 F1 和 Recall 是否达到最低要求。

### 14.2 跨后端一致性测试

真实源码：

```python
@pytest.mark.parity
def test_parity(bench, pair, record):
    a, x, p = bench.evaluate(pair[0])
    b, y, q = bench.evaluate(pair[1])
    policy = bench.cfg["policy"]
    result = compare(x, y, policy) | dict(
        agreement=float((p == q).mean()),
        n=len(p),
        f1_delta=b["f1"] - a["f1"],
        recall_delta=b["recall"] - a["recall"],
    )
    record(**result)
    quality.parity(result, policy)
```

这里的 `pair` 由 `conftest.py` 配置为：

```python
("torch", "ort")
```

因此：

```python
a, x, p = bench.evaluate("torch")
b, y, q = bench.evaluate("ort")
```

各变量的含义：

| PyTorch | ORT | 内容     |
| ------- | --- | ------ |
| `a`     | `b` | 评价指标字典 |
| `x`     | `y` | 重构张量字典 |
| `p`     | `q` | 异常预测数组 |

注意这里局部变量 `x` 和 `y` 都是模型输出，不再代表通常意义上的输入与标签。

然后：

```python
compare(x, y, policy)
```

比较两个模型的数值输出。

```python
(p == q).mean()
```

计算两个模型最终异常预测的相同率。

```python
b["f1"] - a["f1"]
```

计算转换前后的 F1 差异。

最后的 `quality.parity()` 检查最大绝对误差、预测一致率以及 allclose 是否满足要求。

### 14.3 仓库中的真实实验结果

比较的重构元素数量

**267,360**

2785 × 96

预测一致率

**100%**

2785个异常预测

最大绝对误差

**1.19 × 10⁻⁶**

小于 10⁻⁵ 门限

F1、Recall 变化

**0**

固定测试集

至此，你应该能够理解这些简历上的实验结果究竟是怎样计算出来的，而不只是背诵数字。

## 15. Test Engine、Resources、Task、Backend 的真正关系

这里再进行一次最终的架构整理。

```mermaid
flowchart TD
  T[Test Engine] --> R[Resources]
  R --> A[Task] & B[Backend]
  A -. TensorDict .- B
  M[Registry] --> A & B
```

Task 与具体后端之间通过统一张量协议进行数据交互，实际调用由 Resources 协调。虚线表示数据层面的关联，并非 Task 直接调用 PyTorchBackend。

Registry 为 Task 和 Backend 提供模型元数据及制品管理能力。

在仓库的实际 Pytest 流程中，`bench` 由 `conftest.py` 中的 Fixture 提供：

```python
@pytest.fixture
def bench(cfg, pytestconfig, pool):
    with pool.use(cfg, not pytestconfig.getoption("--isolated")) as resource:
        yield resource
```

这里的 `resource` 是由 Pool 管理的 Resources 数据视图。

因此：

```python
bench.evaluate("ort")
```

最终执行的仍然是我们今天学习的 `Resources.evaluate()` 方法。

Fixture、yield、Pool、浅拷贝和资源隔离机制将在第9课集中讲解，不需要今天提前掌握。

### 15.1 当前解耦架构的真实局限

| 已实现的能力               | 尚存在的局限                                    |
| -------------------- | ----------------------------------------- |
| PyTorch 与 ORT 统一推理接口 | 尚未实现 GPU、TensorRT 后端                      |
| Task Protocol        | Resources 仍然硬编码 AnomalyDetectionTask      |
| 通用 TensorDict        | 部分数据准备逻辑仍然与时序任务耦合                         |
| ExitStack 资源管理       | Resources 关闭后不适合直接复用                      |
| 标签前缀对齐               | 不支持任意时间片段或乱序样本自动对齐                        |
| 跨后端一致性评价             | 当前浮点比较不能直接覆盖所有特殊数据类型                      |
| 视觉任务扩展               | 使用独立的 VisionRegistry 和测试 Fixture，并非完全自动接入 |

因此，面试时可以说这个项目采用了模块化设计，具有一定的可扩展性，但不能说添加任意模型或任意任务都完全不需要修改现有代码。

## 16. 实际代码练习（P0）

### 练习一：不使用 Pytest，直接运行完整 Pipeline

这是本节最重要的实操。

在项目根目录创建一个临时学习脚本，使用已经生成的模型制品和 EON 数据。

```python
from pathlib import Path
from collections import Counter
from ai_model_testbench.config import load_config
from ai_model_testbench.resources import Resources
from ai_model_testbench.compare import compare
cfg = load_config(Path("configs/eon.yaml"))
counts = Counter()
r = Resources(cfg, counts)
try:
    print("原始数据:", r.raw.shape)
    print("真实标签:", r.y.shape)
    print("模型输入:", r.x["kpi"].shape)
    a, x, p = r.evaluate("torch")
    b, y, q = r.evaluate("ort")
    print("PyTorch metrics:", a)
    print("ORT metrics:", b)
    print("数值误差:", compare(x, y, cfg["policy"]))
    print("预测一致率:", (p == q).mean())
    print("资源使用统计:", counts)
finally:
    r.close()
```

如果使用新的 Resources 对象，并且以上代码正常运行，可以根据源码推导出预期统计值：

| Counter 字段    | 预期值     |
| ------------- | ------- |
| `data_loads`  | 1       |
| `preprocess`  | 1       |
| `model_loads` | 2       |
| `windows`     | 5570    |
| `prepare_s`   | 取决于实际环境 |

这些是根据代码推导的预期结果，并非本次独立运行结果。

### 练习二：验证懒加载

尝试执行：

```python
r.evaluate("ort")
r.evaluate("ort")
r.evaluate("torch")
r.evaluate("ort")
```

从一个新建的 Resources 开始，回答：

- 模型加载几次？
- 数据解析几次？
- 原始数据预处理几次？
- 共处理多少窗口？

隐藏答案

| 指标    | 预期结果  |
| ----- | ----- |
| 模型加载  | 2次    |
| 数据加载  | 1次    |
| 原始预处理 | 1次    |
| 总窗口数  | 11140 |

ORT 模型首次调用时加载，后续两次调用都复用已有对象。

### 练习三：尝试独立编写简化版 evaluate()

不看源码，自己实现以下功能。

**独立编码验收**

<StudyList name="m2-6-practice" total="6">

<label><input type="checkbox"> 取得模型输入</label>

<label><input type="checkbox"> 通过 Backend 执行推理</label>

<label><input type="checkbox"> 提取最后一个时间点的重构误差</label>

<label><input type="checkbox"> 根据阈值产生异常预测</label>

<label><input type="checkbox"> 计算业务评价指标</label>

<label><input type="checkbox"> 返回指标、重构结果和预测</label>

</StudyList>

> [!note]+ 粘贴稿说明
> “查看简化参考实现”后的折叠内容未随原文复制。

### 练习四：建立真实个人贡献（选做）

可以尝试新增一个支持明确起始时间或标签偏移的评价接口，解决当前 `evaluate(raw=...)` 只能安全处理原始序列前缀及保持时间对应关系的扰动数据的问题。

例如使系统能够正确评价原始测试序列中间的一段连续数据，并设计测试验证标签与时间戳是否仍然对齐。

这是从实际架构局限出发的改进方向，不是要求你目前立即重构整个项目。完成并验证之后，才可以作为个人新增工程贡献。

## 17. 面试问题与参考回答

### Q1：请介绍你的 AI 模型测试平台的整体架构。

**P0，本模块最重要的综合面试题。**

我的项目采用模块化架构，将模型测试流程划分为任务适配层、推理后端层和测试执行层，并通过 Resources 统一协调。

任务适配层负责业务数据加载、预处理、后处理及指标计算；推理后端层封装 PyTorch 和 ONNX Runtime，提供统一的输入输出接口及契约检查；测试执行层基于 Pytest 组织不同测试场景，并进行质量判断及结果记录。

此外，Registry 负责模型版本、制品、元数据和文件完整性管理。Resources 通过懒加载和上下文管理机制控制模型会话的生命周期。

这样的设计能够减少重复逻辑，并支持不同推理后端使用相同的测试流程。

### Q2：为什么将 Task 和 Backend 分开？

因为 AI 任务的业务逻辑和模型的执行机制是两个不同的变化维度。

例如，异常检测任务需要时间序列标准化、滑动窗口和异常阈值判断，而目标检测任务需要图像预处理、边界框解码及 NMS。

与此同时，同一个任务也可以使用 PyTorch 或 ONNX Runtime 执行推理。

将两者解耦，可以避免每个后端重复实现业务逻辑，使同一套预处理、后处理及评价方法在不同后端之间复用。

### Q3：请详细介绍一次模型评价的完整过程。

首先通过 Registry 读取模型元数据，通过 Task 加载并验证 EON 数据，完成标准化和滑动窗口处理，生成统一的 TensorDict。

随后 Resources 根据后端名称按需加载模型，并通过 Backend 的 infer 方法执行输入检查、模型推理及输出检查。

获得重构结果后，Task 根据窗口最后一个时间点的平方重构误差计算异常分数，再使用校准阈值生成异常预测。

最后将预测结果与真实标签对齐，计算 Precision、Recall、F1、AP 和 FPR，并返回评价指标、原始模型输出及异常预测，供测试执行层进行准确性和一致性判断。

### Q4：如何提高自动化测试平台的执行效率？

首先将模型加载与推理分离，避免每次推理都重新加载模型。

其次，通过 Resources 实现懒加载，使用字典保存已创建的后端会话，同时复用已经完成的数据预处理结果。

在更上层，通过 Pytest Fixture 和 Pool 实现测试用例之间的资源共享及失效管理。

这里需要注意，Resources 负责单个资源对象内的复用，而跨测试用例的复用由 Pool 和 Fixture 共同完成。

### Q5：如何验证 PyTorch 转换为 ONNX 后仍然可靠？

我从三个层次进行比较。

首先比较原始模型输出张量的最大绝对误差、平均误差和 allclose；其次比较每个样本的最终异常预测；最后比较 F1 和 Recall 等业务指标。

根据项目记录，在固定2785个 EON 测试窗口上，PyTorch 与 ORT 的最大绝对误差约为1.19×10⁻⁶，异常预测一致率为100%，F1 和 Recall 没有变化。

但该结论仅针对当前 FP32 模型、合成数据集及对应实验环境，不能直接推广至所有模型或生产通信网络。

## 18. 面试官可能的连续追问

| 追问                             | 回答关键词                 |
| ------------------------------ | --------------------- |
| Adapter 是什么？                   | 连接具体业务数据和统一任务接口       |
| 为什么 Resources 不继承 Backend？     | 组合关系，不是 Is-a 关系       |
| 为什么加载数据时还读取 Manifest？          | 确保预处理与训练参数一致          |
| 为什么 raw 有2880点，y 只有2785点？      | 96点滑动窗口，标签对应窗口末尾      |
| 为什么不直接将重构结果作为异常预测？             | 需要平方误差和阈值判断           |
| 为什么评价函数需要连续分数？                 | AP 需要评价排序能力           |
| 什么是懒加载？                        | 第一次实际使用时加载资源          |
| 什么是资源复用？                       | 后续调用使用已有资源            |
| 为什么用 ExitStack？                | 动态管理多个上下文资源           |
| Counter 有什么用？                  | 统计加载、预处理、窗口数量及耗时      |
| Resources.evaluate() 是否执行质量门禁？ | 不执行，由外部测试调用 quality   |
| compare() 是否能计算预测一致率？          | 它比较张量，预测一致率在外层计算      |
| 为什么不能只比较 F1？                   | 相同 F1 不代表每个样本预测相同     |
| 换成 YOLOX 是否完全不用改代码？            | 通用后端可复用，任务及部分资源代码仍需适配 |
| 当前最明显的架构局限是什么？                 | 任务注册和资源管理仍部分硬编码       |

## 19. 主动回忆测试

**第6课自测**

<StudyList name="m2-6-recall" total="12">

> [!question]- 1. Task、Backend、Test Engine 分别解决什么问题？
> 业务任务差异、模型执行机制差异、测试组织与质量判断。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 2. Resources 为什么存在？
> 统一管理数据和模型资源，并协调预处理、推理、后处理及评价。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 3. Resources 初始化时是否加载了模型？
> 没有。数据已准备好，模型在首次请求对应 session 时加载。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 4. self.sessions['ort'] 和 self.sessions['ort'].session 有什么区别？
> 前者是 ONNXRuntimeBackend 实例，后者是 ORT InferenceSession。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 5. 为什么原始序列有2880点，而真实标签只有2785点？
> 每个窗口包含96点，首个预测对应原始索引95，共2785个有效窗口。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 6. postprocess 返回什么？
> 连续异常分数数组和布尔异常预测数组组成的元组。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 7. Resources.evaluate 返回什么？
> 指标字典、原始输出 TensorDict、布尔预测数组。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 8. ExitStack.enter_context() 做了什么？
> 调用上下文对象的 \_\_enter\_\_，并登记其后续退出操作。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 9. compare 如何比较多个模型输出张量？
> 检查名称和形状，然后展平并拼接张量，计算绝对误差、相对误差和 allclose。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 10. 为什么 PyTorch 与 ORT 可以共用相同业务逻辑？
> 因为两个后端提供相同的 TensorDict 输入输出接口，Task 不依赖具体推理框架。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 11. Resources 是否决定测试通过或失败？
> 主要负责模型评价及资源管理，质量门禁由外层测试调用。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 12. 当前 Task 是否可以实现完全无修改的任意任务接入？
> 不能，Resources 和 Registry 仍有具体任务相关的硬编码。

<label><input type="checkbox"> 我能够独立回答</label>

</StudyList>

## 20. 模块二最终总结：考前速记

你现在不需要背诵整个模块的所有代码，只需要牢牢记住下面这三段逻辑。

**第一段：模型制品管理与转换（第4课）**

```python
Registry(cfg).save(net, params)
Registry(cfg).export()
```

实现训练完成后的模型保存、元数据管理、ONNX 转换及完整性验证。

**第二段：统一后端推理（第5课）**

```python
def infer(self, x):
    dims = {}
    check(x, self.inputs, dims)
    y = self.run(x)
    check(y, self.outputs, dims)
    return y
```

父类负责统一推理流程，子类实现具体推理方式。此处为省略会话状态检查的速记版本。

**第三段：完整模型评价（第6课）**

```python
x = task.preprocess(raw)
out = session.infer(x)
scores = task.postprocess(x, out)
metrics = task.evaluate(y, scores)
```

Task 负责业务逻辑，Backend 负责模型计算，Resources 负责流程协调。

将这些逻辑结合起来，就是你的项目最重要的技术架构。

## 模块二学习完成

**模块一：业务背景、数据与 AI 模型**

3/3 节已讲解

**模块二：模型部署与多后端推理架构**

3/3 节已讲解

**模块三：AI 自动化测试平台核心**

第7—10课，岗位核心实战

**模块四：质量保障、工程难点与量化贡献**

第11—14课

**模块五：推理部署扩展与综合面试**

第15课

完整课程讲解进度

**6/15**

已讲解40%，实际掌握程度需要通过独立编码与面试自测验证。

本节全部核心实现均依据仓库提交 `148e887d` 的真实源码讲解。我核对了实验记录，但没有重新运行模型和测试；教学中的模拟数据、预期计数和推导结果均不属于新增实验成果。

**接下来的模块三，是整个项目针对岗位最重要的模块。**

前六节课实际上是在为它搭建基础。现在你已经知道如何训练、保存、加载、执行和评价一个模型，接下来要学习的是，如何将这些能力组织成一个真正的 AI 自动化测试平台。

| 课程   | 内容                       | 面试重要性 |
| ---- | ------------------------ | ----- |
| 第7课  | 软件测试理论与 Pytest 基础        | P0    |
| 第8课  | 配置驱动的 Pytest Test Engine | P0 核心 |
| 第9课  | Fixture、缓存与资源复用          | P0 核心 |
| 第10课 | AI 模型测试用例设计              | P0 核心 |

尤其是第8课和第9课，它们将直接解释你的项目是如何实现自动测试编排，以及如何将54次模型加载减少到2次、54次 CSV 解析减少到1次的。

这些内容才是你在面试中区别于普通 AI 算法候选人的重要工程能力。

<script setup>
import InferenceLab from "../InferenceLab.vue"
import StudyList from "../StudyList.vue"
</script>
