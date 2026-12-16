---
title: 模块一 · 第2课：EON 数据处理与数据质量测试
label: EON 数据处理与数据质量测试
order: 1
tags:
  - EON
  - NumPy
  - Pandas
  - Data Quality
archive: assets/eon-data.html.txt
---
# 模块一 · 第2课：EON 数据处理与数据质量测试

> [!note] 课程衔接：基础概念将在后续课程详细讲解
> 会的。第一节课主要是为了让你建立项目的全局认识，其中出现的很多技术概念，并不要求你现在就理解。
>
> 你提到的这些知识，后续都有专门课程，而且会从基础原理开始，结合你的实际源码讲解。

| 第一节课不理解的知识 | 后续讲解课程 |
|---|---|
| Task、Backend、Test Engine 解耦 | 第5、6、8课 |
| Registry、模型制品 | 第4课 |
| ONNX、ONNX Runtime | 第4、5课 |
| YAML 配置驱动 | 第8课 |
| Pytest、Hooks、自动化测试 | 第7、8课 |
| Fixture、Pool、Cache | 第9课 |
| 跨后端一致性测试 | 第10课 |
| 鲁棒性测试 | 第10课 |
| Benchmark、P95、Warmup | 第11课 |
| Baseline、Quality Gate | 第12课 |
| Fault Injection、故障复现 | 第13课 |
| CI/CD、代码覆盖率 | 第14课 |

举个最简单的例子，所谓**解耦**，就是让不同模块各司其职，避免修改一个功能时不得不修改其他大量代码。至于你的项目如何通过 Python 的类、继承、接口等机制实现解耦，我们会在后面详细学习。

从本节开始，我会更加重视基础知识，不默认你已经理解某个技术术语。涉及第三方库的 API 时，也会解释它的来源、输入、输出及实际作用。

| 项目 | 内容 |
|---|---|
| 优先级 | P0 |
| 建议时间 | 60分钟 |
| 核心源码 | `eon.py`、`tasks.py` |
| 前置知识 | Python、NumPy、Pandas 基础 |
| 服务于后续课程 | 模型训练、准确性测试、鲁棒性测试、缺陷注入 |

本节课的核心问题只有一个：

**原始通信网络数据，如何经过检查、处理，最终变成能够输入神经网络的张量？**

## 一、首先认识 EON 数据集

你的项目使用的是 [Ericsson Research EON](https://github.com/EricssonResearch/eon) 中的 `EON1-Cell-U.csv`。

它包含：

- 8544 行数据，每隔15分钟记录一次。
- 10种 KPI，分别用 A、B、C……J 表示。
- 每种 KPI 对应一列异常标签。
- 1列时间戳，总计21列。

下面是简化的数据结构示意，数值仅用于教学，不是原始 CSV 的实际记录。

| Timestamp | A | Anomaly_A | B | Anomaly_B |
|---|---:|---:|---:|---:|
| 02-01 00:00 | 3200 | 0 | 120 | 0 |
| 02-01 00:15 | 3300 | 0 | 125 | 0 |
| 02-01 00:30 | 3100 | 0 | 130 | 0 |
| … | … | … | … | … |
| 04-01 00:00 | 8500 | 1 | 128 | 0 |
| 04-01 00:15 | 500 | -1 | 126 | 0 |

其中 `Anomaly_A` 就是 KPI A 对应的真实异常标签。

![异常标签含义示意图](assets/anomaly-labels.svg)

异常标签含义示意图，并非实际 EON 曲线。

你的项目不区分异常是偏高还是偏低，只判断是否异常。因此会将原始标签转换为二分类标签：

| 原始标签 | 转换后 |
|---:|---:|
| -1 | 1 |
| 0 | 0 |
| +1 | 1 |

目前只使用 KPI A 作为被测模型的数据。

## 二、本节课的完整数据 Pipeline

```mermaid
flowchart TD
 A[原始 CSV 文件：8544 行 × 21 列] --> B[load 和 validate：读取、校验数据质量]
 B --> C[split：划分训练集、校准集、测试集]
 C --> D[scaler：计算训练集均值与标准差]
 D --> E[windows：标准化、构建滑动窗口]
 E --> F[generate_test_inputs：准备原始序列、异常标签和时间戳]
 F --> G["模型输入：预处理后得到 2785 × 1 × 96"]
```

上图是学习关系示意。实际代码中 `generate_test_inputs()` 先生成原始序列与对齐标签，再由 `preprocess()` 调用 `windows()` 创建模型输入。

现在打开实际源码：[src/ai_model_testbench/eon.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/eon.py)。

## 三、数据加载：load()

真实源码：

```python
def load() -> pd.DataFrame:
    verify(DATA, SHA)
    frame = pd.read_csv(DATA, parse_dates=["Timestamp"])
    validate(frame)
    return frame
```

这段代码只有四行，但实际上完成了三项工作。

### 3.1 SHA256 文件完整性校验

```python
verify(DATA, SHA)
```

- `DATA`：项目中定义的 EON 数据文件路径。
- `SHA`：项目预先记录的官方数据文件 SHA256 值。
- `verify()`：项目自定义的文件校验函数，来自 `io_utils.py`。

**什么是 SHA256？**

你可以把 SHA256 理解为一个文件的数字指纹。它将任意大小的数据转换成一个固定长度的哈希值，通常使用64个十六进制字符表示。

#### 理解文件哈希校验

原始文件内容：

```csv
Timestamp,A,Anomaly_A
2023-02-01,3200,0
```

原始哈希（示意）：`a81f3c...7d92`。

当前文件内容（修改后）：

```csv
Timestamp,A,Anomaly_A
2023-02-01,9000,0
```

当前哈希（示意）：`b62e8a...1f35`。校验失败；恢复原始文件后校验通过。

此处仅模拟哈希变化。实际 SHA256 由程序计算。可在本课独立 HTML 中点击「模拟修改文件」或「恢复原始文件」。

哪怕有人只修改了一个数值，文件哈希通常也会发生巨大变化。

为什么 AI 测试平台需要这个功能？

因为如果今天使用的数据和昨天使用的数据不同，那么模型准确性发生变化时，你就无法确定是模型出了问题，还是测试数据发生了变化。

所以 SHA256 服务于两个工程目标：**数据完整性和实验可复现性。**

需要注意，哈希只能验证文件是否与可信的参考哈希一致，不能单独证明文件来源可信。

### 3.2 Pandas 读取数据

```python
frame = pd.read_csv(DATA, parse_dates=["Timestamp"])
```

| 内容 | 解释 |
|---|---|
| `pd` | Pandas 库的别名 |
| `read_csv()` | 读取 CSV 文件 |
| `DATA` | 文件路径 |
| `parse_dates` | 将指定列解析为日期时间类型 |
| 返回值 | Pandas DataFrame 对象 |

DataFrame 可以理解为 Python 中的一张带有行索引和列名称的 Excel 表格。

项目读取后：

```python
frame.shape         # (8544, 21)
frame["A"]          # KPI A，Series 对象
frame["Anomaly_A"]  # KPI A 的异常标签
frame.Timestamp     # 时间戳列
```

为什么使用 `parse_dates`？

因为时间戳不仅需要展示，还需要进行排序、比较、重复检查以及按照时间范围划分数据。

## 四、数据质量检查：validate()

**这部分直接对应爱立信岗位的测试能力要求。**

假设 CSV 文件读取成功了，是否意味着数据就一定可以用于模型测试？

不是。

文件能够被读取，只能说明其基本格式可以被解析，并不代表其中的数据内容满足业务要求。

### 4.1 Schema 校验

真实源码：

```python
expected = ["Timestamp", *[s for k in "ABCDEFGHIJ"
                         for s in (k, f"Anomaly_{k}")]]

if list(df) != expected:
    raise ValueError("schema mismatch")
```

**Schema（数据模式）**，就是对数据应该具有哪些字段、怎样的结构以及类型等规则的描述。

这里的列表推导式最终生成：

```python
["Timestamp", "A", "Anomaly_A",
 "B", "Anomaly_B", ..., "J", "Anomaly_J"]
```

`list(df)` 返回 DataFrame 的列名列表。

如果实际 CSV 文件缺少 `A` 列，或者列顺序不符合要求，就会抛出：

```python
ValueError("schema mismatch")
```

这就是你的项目中的 **F01 缺陷注入场景**。

### 4.2 时间戳校验

真实源码：

```python
t = df.Timestamp

if not pd.api.types.is_datetime64_any_dtype(t) or t.isna().any():
    raise ValueError("timestamp type")

if t.duplicated().any():
    raise ValueError("duplicate timestamp")

if not t.equals(pd.Series(pd.date_range(
        "2023-02-01", periods=8544, freq="15min"))):
    raise ValueError("timestamp grid or order")
```

分别检查：

| API | 作用 | 返回值 |
|---|---|---|
| `is_datetime64_any_dtype(t)` | 是否为日期时间类型 | bool |
| `t.isna()` | 每个时间戳是否缺失 | 布尔 Series |
| `.any()` | 是否至少有一个 True | bool |
| `t.duplicated()` | 哪些时间戳重复出现 | 布尔 Series |
| `pd.date_range()` | 生成标准时间序列 | DatetimeIndex |
| `t.equals()` | 两个序列是否相等 | bool |

其中最值得理解的是时间戳网格检查。

| 正常数据 | 乱序数据 | 重复数据 | 缺失数据 |
|---|---|---|---|
| 00:00 | 00:00 | 00:00 | 00:00 |
| 00:15 | 00:30 | 00:15 | 00:15 |
| 00:30 | 00:15 | 00:15 | 00:45 |
| 00:45 | 00:45 | 00:45 | — |
| 符合15分钟间隔 | 时间先后关系错误 | 同一时间重复记录 | 缺少00:30的记录 |

为什么时间戳乱序特别危险？

因为你的模型将连续96个时间点视为一个连续的时间序列。如果顺序错了，模型仍然可能正常运行，但是输入数据的时间含义已经发生变化。

这是一种**不会必然导致程序崩溃，却可能导致业务结果错误的缺陷**。

你的 F03、F04 故障测试正是针对这一问题设计的。

### 4.3 数值与标签校验

真实源码：

```python
if not all(pd.api.types.is_numeric_dtype(d) for d in df.dtypes.iloc[1:]):
    raise ValueError("non-numeric column")

if not np.isfinite(df.iloc[:, 1:].to_numpy()).all():
    raise ValueError("nonfinite data")

if (df.A < 0).any():
    raise ValueError("KPI A outside nonnegative policy")

labels = df.iloc[:, 2::2]
if not labels.isin([-1, 0, 1]).all().all() or labels.iloc[:2688].any().any():
    raise ValueError("label range or training contamination")
```

几个需要掌握的基础知识：

| 表达式 | 含义 |
|---|---|
| `df.dtypes` | 获取每列的数据类型 |
| `df.iloc[:, 1:]` | 所有行，从第2列开始的全部列 |
| `df.iloc[:, 2::2]` | 从索引2开始，每隔一列选取一列 |
| `.to_numpy()` | 将 DataFrame 转为 NumPy 数组 |
| `np.isfinite()` | 检查数值是否既不是 NaN 也不是正负无穷 |
| `.all()` | 是否全部满足条件 |
| `.isin([-1,0,1])` | 检查标签是否属于允许范围 |

为什么 `df.iloc[:, 2::2]` 能取得所有异常标签？

| 索引 | 0 | 1 | **2** | 3 | **4** | 5 | **6** |
|---|---|---|---|---|---|---|---|
| 字段 | Timestamp | A | **Anomaly_A** | B | **Anomaly_B** | C | **Anomaly_C** |

索引2、4、6……恰好对应所有异常标签列。

最后一个条件还会检查二月份的2688条官方训练期数据是否全部为正常标签。

到这里，原始数据质量检查就完成了。

---

## 五、数据集划分与数据泄漏

### 5.1 什么是训练集、校准集和测试集？

它们在你的项目中承担三个不同的职责。

| 数据集 | 作用 |
|---|---|
| Fit 训练集 | 学习神经网络权重、计算标准化参数 |
| Calibration 校准集 | 确定异常检测阈值 |
| Test 测试集 | 评估最终模型的实际表现 |

为什么不能全部使用同一份数据？

因为如果模型已经学习过测试集中的数据，那么测试结果可能虚高，无法反映模型面对未知数据时的表现。

这就是 Data Leakage（数据泄漏）的一种典型形式。

### 5.2 项目的实际数据划分

源码：

```python
def split(df: pd.DataFrame) -> tuple:
    parts = (df.iloc[:2016],
             df.iloc[2016:2688],
             df.iloc[5664:])
    check_split(*parts)
    return parts
```

![8544条原始数据的划分方式](assets/split.svg)

| 数据范围 | 时间 | 数量 |
|---|---|---:|
| 训练集 | 2月1–21日 | 2016 |
| 校准集 | 2月22–28日 | 672 |
| 排除 | 3月 | 2976 |
| 测试集 | 4月 | 2880 |

为什么要排除三月份？

根据仓库中的 EON 源码调研记录，官方三月份验证数据和四月份测试数据在生成时存在共享子序列的问题。因此项目直接排除三月份，避免利用与测试数据存在关联的信息进行校准。

为什么不随机划分？

因为这是时间序列任务。现实中的异常检测通常使用历史数据学习规律，再检测未来出现的异常。随机划分可能使时间相邻的甚至高度重叠的窗口同时出现在训练集和测试集中。

### 5.3 如何检查数据泄漏？

源码：

```python
def check_split(fit, cal, test) -> None:
    if not (
        fit.Timestamp.max()
        < cal.Timestamp.min()
        <= cal.Timestamp.max()
        < pd.Timestamp("2023-03-01")
        and test.Timestamp.min() >= pd.Timestamp("2023-04-01")
    ):
        raise ValueError("split leakage")
```

这里省略了函数参数的类型注解，判断逻辑与真实源码一致。

这段代码要求训练集、校准集和测试集符合指定的时间先后关系。

你的 **F06 缺陷注入**故意让校准集从第1900条开始，而不是第2016条开始。

![正常划分与F06数据泄漏](assets/leakage.svg)

这样，完整测试平台就能够通过时间关系检查发现数据泄漏。

不过要明确：这个函数只能检测它所定义的时间划分规则，并不能发现所有形式的数据泄漏。

---

## 六、标准化 Standardization

这是理解数据预处理的必要知识。

假设 KPI A 的数值可能是几千，而另一个指标可能在0到1之间。即使只有一个 KPI，也可以通过标准化让输入数值处于更适合神经网络训练的尺度。

标准化公式：

$$
z=\frac{x-\mu}{\sigma}
$$

其中 $x$ 是原始值，$\mu$ 是训练集均值，$\sigma$ 是训练集标准差。

### 6.1 项目源码

```python
def scaler(fit: pd.DataFrame, k: str) -> dict:
    return dict(mean=float(fit[k].mean()),
                std=float(fit[k].std(ddof=0)))
```

输入：

- `fit`：训练集 DataFrame。
- `k`：KPI名称，本项目为 `"A"`。

返回值是一个字典。根据项目记录，其数值约为：

```python
{
    "mean": 3399.1567,
    "std": 2176.6188
}
```

`ddof=0` 表示按照总体标准差计算，分母使用样本数量 $N$。

#### 动手理解标准化

原始 KPI 数值 x 默认为6000。训练集均值3399.16，训练集标准差2176.62。

$$
z=\frac{6000-3399.1567}{2176.6188}\approx1.1949
$$

![标准化数轴](assets/standardization.svg)

标准化后，0代表训练集均值，1代表比训练集均值高一个标准差。独立 HTML 提供0–10000（步长100）的数值滑块。

### 6.2 为什么必须使用训练集的均值和标准差？

这是一个重要面试问题。

如果使用整个数据集计算均值和标准差，那么训练过程就间接利用了未来测试数据的分布信息。

如果测试数据出现整体漂移，重新计算测试集自己的均值甚至可能掩盖这种异常。

因此正确做法是：

- 在训练集上计算均值、标准差。
- 保存这两个参数。
- 校准集、测试集、后续推理全部使用相同参数。

你的项目把这些参数保存在 `manifest.json` 中。

同时，F05 缺陷注入会故意修改均值参数，检查平台能否发现标准化参数不一致。

## 七、滑动窗口 Sliding Window

**这是本节课最重要的 AI 数据处理知识。**

神经网络如何理解时间序列？

如果只把当前时刻的 KPI 数值输入模型，模型就缺乏历史信息，难以判断这个数值是正常的周期性变化，还是异常。

因此，我们将一段连续的历史数据作为一个模型输入。

### 7.1 什么是滑动窗口？

#### 交互演示：滑动窗口

教学序列：

```python
[3200,3300,3100,3400,3500,3300,3200,8500,3400,3500,3100,3200]
```

![滑动窗口](assets/window.svg)

默认窗口大小为4，第1个窗口（标准化前）：`[3200,3300,3100,3400]`，对应待检测时间点索引3。独立 HTML 中可以调整窗口大小（2–6）并点击上一个、下一个。

教学示例。真实项目的窗口大小为96。

滑动窗口的长度为4时，12个时间点可以产生9个窗口。

一般来说，如果原始序列长度为 $N$，窗口大小为 $W$，每次向后移动一个位置：

$$
\text{窗口数量}=N-W+1
$$

### 7.2 为什么项目选择96？

EON 每隔15分钟采集一个数据点。

因此：

$$
96\times15=1440\text{ 分钟}=24\text{ 小时}
$$

也就是说，每个窗口包含一天的 KPI 观测值。

这样做能够为模型提供较长的历史上下文。选择96是本项目的设计参数，并不是爱立信规定的标准，也不代表已经证明它是最优窗口大小。

### 7.3 真实源码

```python
def windows(series: np.ndarray, meta: dict) -> np.ndarray:
    w = meta["training"]["window"]

    if series.ndim != 1 or len(series) < w or not np.isfinite(series).all():
        raise ValueError("invalid series")

    a = ((series - meta["mean"]) / meta["std"]).astype("float32")

    return np.lib.stride_tricks.sliding_window_view(a, w)[:, None, :].copy()
```

逐步理解这段代码。

第一步，检查输入是否合法。

- `series.ndim != 1`：输入必须是一维数组。
- `len(series) < w`：数据长度不能小于窗口大小。
- `np.isfinite(series).all()`：所有数值必须有限。

第二步，执行标准化，并转换成 float32 数据类型。

第三步，构建滑动窗口。

```python
np.lib.stride_tricks.sliding_window_view(a, w)
```

这是 NumPy 提供的滑动窗口函数，返回一个共享原数组底层数据的窗口视图。

输入形状：

```python
a.shape  # (2880,)
w = 96
```

输出形状：

```python
(2785, 96)
```

因为：

$$
2880-96+1=2785
$$

### 7.4 为什么还要写 `[:, None, :]`？

这是 NumPy 数组索引中非常常见的一种写法，用于增加一个新的维度。

![增加 Channel 维度](assets/shape.svg)

因为 PyTorch 的 `nn.Conv1d`（一维卷积层）要求输入形状为：

$$
[\text{Batch},\text{Channels},\text{Length}]
$$

所以需要三个维度。

| 维度 | 项目实际数值 | 含义 |
|---|---:|---|
| Batch | 2785 | 一共2785个窗口 |
| Channels | 1 | 只使用 KPI A |
| Length | 96 | 每个窗口96个时间点 |

最后的 `.copy()` 会创建独立的数组存储，不再直接共享原始滑动窗口视图的底层内存。

这对后续数据扰动、测试隔离和推理数据处理都有意义。

---

## 八、标签对齐：为什么2880个标签最后只剩2785个？

这是一个容易被忽略的工程问题，也是非常值得掌握的面试知识。

打开 [tasks.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/tasks.py)。

真实源码：

```python
def generate_test_inputs(self, parts: tuple) -> tuple:
    self.validate_dataset(parts)
    test = parts[2]
    return (
        test[self.k].to_numpy(copy=True),
        (test["Anomaly_" + self.k].to_numpy()[self.w - 1:] != 0).astype(int),
        test.Timestamp.to_numpy()[self.w - 1:],
    )
```

这段代码返回三个对象：

| 返回值 | Shape | 含义 |
|---|---|---|
| `raw` | `(2880,)` | 原始 KPI 序列 |
| `y` | `(2785,)` | 异常标签 |
| `ts` | `(2785,)` | 对应时间戳 |

为什么标签要从 `self.w - 1` 开始截取？

因为每个96点窗口只预测最后一个时间点是否异常。

![标签与窗口对齐示意](assets/alignment.svg)

用窗口大小4代替实际的96进行演示。深色格为当前窗口对应的真实标签。

在实际项目中：

| 窗口 | 包含原始时间点 | 对应标签 |
|---|---|---|
| 第1个 | 0～95 | y[95] |
| 第2个 | 1～96 | y[96] |
| 第3个 | 2～97 | y[97] |
| 最后一个 | 2784～2879 | y[2879] |

因此，原始标签的前95个必须舍弃。

```python
labels[95:]
```

这里还有两个 Python/NumPy 知识点：

```python
(labels != 0).astype(int)
```

假设原始标签是：

```python
[-1, 0, 0, 1, -1]
```

执行 `!= 0`：

```python
[True, False, False, True, True]
```

再执行 `.astype(int)`：

```python
[1, 0, 0, 1, 1]
```

这就是你的项目如何将偏高、偏低异常统一转换成二分类标签。

## 九、这些数据如何交给模型？

现在终于可以理解 Task Adapter 的一小部分了。

真实源码：

```python
class AnomalyDetectionTask:
    # 省略其他方法

    def preprocess(self, raw: np.ndarray) -> TensorDict:
        return {"kpi": eon.windows(raw, self.meta)}
```

所谓 `preprocess()`，就是预处理。

它接收原始时间序列，调用刚才学习的 `windows()`，将处理结果包装成一个字典。

```python
TensorDict = dict[str, np.ndarray]
```

这是类型别名，表示字典的键是字符串，值是 NumPy 数组。

对于你的项目，实际返回结构就是：

```mermaid
flowchart TD
 A["输入 raw：NumPy 数组 (2880,)"] --> B["preprocess → windows：标准化 + 滑动窗口 + 增加 Channel 维度"]
 B --> C["输出 TensorDict：kpi → array"]
 C --> D["array.shape = (2785, 1, 96)；array.dtype = float32"]
```

为什么一定要包装成字典，而不是直接返回 NumPy 数组？

因为不同模型可能具有不同数量、不同名称的输入张量。

使用命名张量字典，可以让同一个 Backend 接口接收不同模型的数据。这就是后续要讲的**统一接口和解耦**的基础。

目前理解到这里即可。

---

## 十、这些知识如何服务于爱立信测试岗位？

前面的内容不仅仅是在学习如何处理 AI 数据，也是在学习如何设计数据质量测试。

你的项目中实际包含以下故障：

| 缺陷编号 | 注入问题 | 检测机制 |
|---|---|---|
| F01 | 删除 KPI 列 | Schema 校验 |
| F02 | 数据包含 NaN | 有限值校验 |
| F03 | 时间戳乱序 | 时间网格校验 |
| F04 | 重复数据 | 重复时间戳检查 |
| F05 | 标准化均值错误 | Scaler 一致性检查 |
| F06 | 训练集、校准集重叠 | 数据泄漏检查 |

在这6种故障中，原来的基础测试方案只能检测 F01、F02，而完整平台可以检测全部6种。

![基础测试方案2/6，完整测试平台6/6](assets/defects.svg)

仅统计本节涉及的6个预定义数据缺陷，完整实验为18种故障。

所以，为什么学习数据预处理时还要学习数据检查？

因为在 AI 工程中，数据问题可能不会让程序直接崩溃，却会让模型产生错误预测。测试平台的职责就是尽可能在这些错误影响下游系统之前将其发现。

## 十一、动手实践

建议你在项目根目录下创建一个临时文件 `learn_eon.py`，不要修改正式源码。

下面的代码直接调用你项目已有的函数。

```python
from ai_model_testbench import eon
from ai_model_testbench.config import load_config
from pathlib import Path

cfg = load_config(Path("configs/eon.yaml"))

df = eon.load()
fit, cal, test = eon.split(df)

params = eon.scaler(fit, "A")
meta = dict(training=cfg["training"], **params)

raw = test["A"].to_numpy()
x = eon.windows(raw, meta)

print("原始数据:", df.shape)
print("训练集:", fit.shape)
print("校准集:", cal.shape)
print("测试集:", test.shape)
print("标准化参数:", params)
print("原始序列:", raw.shape)
print("模型输入:", x.shape)
print("数据类型:", x.dtype)
```

运行：

```powershell
.\.venv\Scripts\python.exe learn_eon.py
```

如果你已有正确安装的项目环境和数据，预期会看到：

```text
原始数据: (8544, 21)
训练集: (2016, 21)
校准集: (672, 21)
测试集: (2880, 21)
标准化参数: {'mean': 3399.1567..., 'std': 2176.6188...}
原始序列: (2880,)
模型输入: (2785, 1, 96)
数据类型: float32
```

这段练习是根据现有源码编写的教学代码，本轮没有实际在你的本地环境中运行。

## 十二、面试题与主动回忆

> [!question]- Q1：为什么需要进行数据质量测试？
> 因为数据缺失、重复、时间戳乱序和预处理错误不一定会造成程序崩溃，却可能改变模型输入的业务含义，导致错误预测。因此平台需要在推理之前检查数据结构、类型、时间关系和数值有效性。

> [!question]- Q2：为什么标准化参数只能用训练集计算？
> 为了避免测试数据的分布信息泄漏到训练和校准过程中，并保证不同阶段使用一致的数据转换方式。

> [!question]- Q3：为什么时间序列不能简单随机划分训练集和测试集？
> 因为相邻时间点和滑动窗口之间具有相关性，随机划分可能使高度重叠的窗口同时出现在训练集和测试集中，造成测试结果虚高。

> [!question]- Q4：为什么模型输入是 [2785,1,96]？
> 测试集有2880个时间点，窗口长度96，步长1，因此产生2785个窗口。每个窗口包含1个KPI通道和96个时间点，符合Conv1d所需的三维输入格式。

> [!question]- Q5：为什么标签要舍弃前95个？
> 因为第一个完整窗口包含索引0至95的数据，模型使用其最后一个时间点计算异常评分，因此第一个窗口需要对应索引95的标签。

> [!question]- Q6：为什么已经做了SHA256校验，还需要validate()？
> SHA256主要验证文件是否与固定参考版本一致，而validate负责检查数据内容是否满足任务要求。两者分别解决文件完整性和数据逻辑正确性问题。

## 十三、本节课速记

不需要背诵全部源码，第一轮只需要牢牢记住以下内容。

| 核心知识 | 记忆内容 |
|---|---|
| SHA256 | 文件完整性与版本一致性 |
| Schema | 数据结构必须符合要求 |
| 数据质量 | 缺失、乱序、重复、非法值 |
| 数据泄漏 | 严格按时间划分，禁止利用测试信息 |
| 标准化 | 只用训练集均值和标准差 |
| 滑动窗口 | 96点为一天，2880点产生2785个窗口 |
| 标签对齐 | 每个窗口对应最后一个时间点 |
| TensorDict | 字符串名称到 NumPy 张量的映射 |

**下一节课：1D-CNN Autoencoder 异常检测原理。**

届时我会从最基础的一维卷积开始，讲解 Channel、卷积核、Padding、Stride、Pooling、Encoder、Decoder、潜变量和重构误差，再结合你的真实模型源码，完整追踪一个 `[B,1,96]` 张量在神经网络中的每一次形状变化，以及模型为什么能够用于异常检测。
