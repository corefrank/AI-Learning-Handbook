---
title: 模块三 · 第10课｜AI 模型测试用例设计
label: AI 模型测试用例设计
order: 1
---
# 模块三 · 第10课｜AI 模型测试用例设计

**预计学习时间 60 分钟。**

本节已实际重新读取 [test_validation.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/model/test_validation.py?utm_source=chatgpt.com)、[compare.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/compare.py?utm_source=chatgpt.com)、[perturb.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/perturb.py?utm_source=chatgpt.com)、[quality.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/quality.py?utm_source=chatgpt.com) 等源码及历史实验结果。

本节重点是理解如何设计 AI 模型测试，以及每一种测试究竟能够证明什么。

## 一、模型测试体系

项目的64个模型测试项来自以下八个测试函数。

| 测试函数                | 测试目标       | 数量 | 优先级 |
| ------------------- | ---------- | -- | --- |
| `test_data_quality` | 数据质量与标签对齐  | 1  | P1  |
| `test_contract`     | 模型契约与输出稳定性 | 4  | P0  |
| `test_invalid`      | 非法输入与异常处理  | 10 | P0  |
| `test_accuracy`     | 模型准确性      | 2  | P0  |
| `test_parity`       | 跨推理后端一致性   | 1  | P0  |
| `test_robustness`   | 模型鲁棒性      | 36 | P0  |
| `test_performance`  | 推理性能       | 8  | P1  |
| `test_regression`   | 模型版本回归     | 2  | P1  |

本节主要学习前六项。性能测试和模型回归的详细实现将在模块四展开。

```mermaid
flowchart TD
  A["原始数据"]
  B["数据质量测试"]
  C["Task Adapter 预处理"]
  D["推理 Backend"]
  E["输出契约与一致性测试"]
  F["异常评分与预测"]
  G["准确性测试"]
  H["数据扰动"]
  I["鲁棒性与回归评估"]
  A --> B --> C --> D --> E --> F --> G
  A --> H --> C
  F --> I
```

## 二、冒烟测试：数据质量、模型契约与非法输入

### 2.1 `test_data_quality()` — 数据质量测试

```python
@pytest.mark.smoke
def test_data_quality(bench, record):
    """Official chronology, split isolation and label alignment."""
    a, b, c = bench.parts
    assert (len(a), len(b), len(c)) == (2016, 672, 2880)
    assert len(bench.ts) == len(bench.y) == len(bench.x["kpi"])
    assert bench.ts[0] == c.Timestamp.iloc[bench.task.w - 1]
    assert bench.ts[-1] == c.Timestamp.iloc[-1]
    record(windows=len(bench.y), positive=int(bench.y.sum()))
```

前面课程已学习 EON 数据处理，这里仅关注测试目标。

| 断言                                     | 验证内容            |
| -------------------------------------- | --------------- |
| `(2016, 672, 2880)`                    | 数据集划分正确         |
| `len(ts) == len(y) == len(x)`          | 时间戳、标签和模型输入数量相同 |
| `bench.ts[0] == c.Timestamp.iloc[95]`  | 第一个窗口的标签索引正确    |
| `bench.ts[-1] == c.Timestamp.iloc[-1]` | 最后一个窗口的时间戳正确    |

如果标签偏移一个时间点，即使模型推理完全正常，计算出来的 Precision、Recall 和 F1 也可能错误。

因此数据质量测试是后续所有模型评估的基础。

此外，`bench` 初始化过程还会调用 `eon.validate()` 和 `task.validate_dataset()`，完成 Schema、时间顺序、数据泄漏、标准化参数等检查。

### 2.2 `test_contract()` — 模型契约测试

#### 什么是 Model Contract（模型契约）？

模型契约是模型对输入和输出所作的接口约定。

本项目的 CNN Autoencoder 具有以下契约。

| 属性        | 输入         | 输出               |
| --------- | ---------- | ---------------- |
| Tensor 名称 | `kpi`      | `reconstruction` |
| Shape     | `[B,1,96]` | `[B,1,96]`       |
| Dtype     | float32    | float32          |
| Batch 维度  | 动态         | 与输入一致            |
| 数值有效性     | 全部有限       | 全部有限             |

这些结构约定通过 Registry 中的元数据以及 Backend 的 `check()` 函数进行验证。

真实测试还进一步检查了两个行为。

```python
@pytest.mark.smoke
def test_contract(bench, engine, batch, record):
    s = bench.session(engine)
    x = {k: v[:batch] for k, v in bench.x.items()}
    out = s.infer(x)
    again = s.infer(x)
    single = s.infer({k: v[:1] for k, v in x.items()})
    for k in out:
        np.testing.assert_array_equal(out[k], again[k])
        np.testing.assert_allclose(out[k][:1], single[k], atol=1e-5, rtol=1e-4)
    record(shape=list(next(iter(out.values())).shape), provider=s.provider)
```

假设当前测试参数为：

```python
engine = "ort"
batch = 32
```

则：

```python
x["kpi"].shape  # (32, 1, 96)
```

模型进行了三次推理。

| 变量       | 输入       | 输出 Shape    |
| -------- | -------- | ----------- |
| `out`    | 32个样本    | `(32,1,96)` |
| `again`  | 同样的32个样本 | `(32,1,96)` |
| `single` | 第一个样本    | `(1,1,96)`  |

#### Determinism（确定性）

```python
np.testing.assert_array_equal(out[k], again[k])
```

验证同一个已加载模型、相同输入，连续执行两次推理时，输出数值完全相同。

该测试有助于发现异常随机行为、状态污染和部分非确定性问题。

它只证明了当前测试环境下这些输入的重复推理行为，无法证明所有设备及所有输入都具有完全确定性。

#### Batch Invariance（批处理不变性）

```python
np.testing.assert_allclose(out[k][:1], single[k], atol=1e-5, rtol=1e-4)
```

Batch Invariance 是指同一个样本单独推理，或者与其他样本一起组成 Batch 推理时，其结果应保持一致或足够接近。

如果模型错误地将 Batch 维度当成其他特征维度，或者在推理中进行了不合理的跨样本计算，就可能出现 Batch Invariance 失败。

当前测试只比较第一个样本，可以进一步扩展为比较批量输入中的全部样本。

### 2.3 `test_invalid()` — 非法输入测试

第7课已经详细学习过这个函数，这里重点回顾它在模型测试体系中的作用。

```python
@pytest.mark.smoke
@pytest.mark.parametrize("bad", ["nan", "empty", "name", "rank", "dtype"])
def test_invalid(bench, engine, bad):
    x = bench.x["kpi"][:1].copy()
    variants = {
        "nan": {"kpi": x * np.nan},
        "empty": {"kpi": x[:0]},
        "name": {"other": x},
        "rank": {"kpi": x[0]},
        "dtype": {"kpi": x.astype("float64")},
    }
    with pytest.raises((ValueError, TypeError)):
        bench.session(engine).infer(variants[bad])
```

五种输入分别验证数据数值、空 Batch、键名、张量维数及数据类型。

需要特别区分：

- `test_contract()` 检查合法输入是否得到满足契约的输出。
- `test_invalid()` 检查非法输入是否被正确拒绝。

一个值得改进的细节是，当前 `pytest.raises()` 内包含 `bench.session(engine)` 模型会话获取过程，因此某些加载异常也可能意外满足预期异常类型。

更精确的测试设计可以先获取模型会话，再单独验证 `infer()` 抛出的特定异常。

## 三、`test_accuracy()` — 模型准确性测试

真实源码：

```python
@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])
```

关键是理解 `bench.evaluate()` 到底返回什么。

真实 `resources.py`：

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

默认情况下使用全部2785个已预处理的测试窗口。

| 返回值 | 实际内容                     |
| --- | ------------------------ |
| 第一个 | 指标字典 `metrics`           |
| 第二个 | 原始模型输出 TensorDict        |
| 第三个 | 布尔预测数组，Shape 为 `(2785,)` |

因此：

```python
m, _, _ = bench.evaluate(engine)
```

只需要使用评估指标。

项目的实际计算链路：

```mermaid
flowchart TD
  A["输入 (2785,1,96)"]
  B["Autoencoder"]
  C["重构结果 (2785,1,96)"]
  D["最后一个位置的平方误差"]
  E["与异常阈值比较"]
  F["2785个预测标签"]
  G["与真实标签计算指标"]
  H["Quality Gate"]
  A --> B --> C --> D --> E --> F --> G --> H
```

### 3.1 真实模型表现

根据仓库 [accuracy.csv](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/accuracy.csv?utm_source=chatgpt.com)，两个后端得到相同指标。

| 指标            | 历史实验结果  |
| ------------- | ------- |
| 测试窗口          | 2785    |
| 真实异常数         | 33      |
| Precision 精确率 | 29.76%  |
| Recall 召回率    | 75.76%  |
| F1            | 0.42735 |
| AP 平均精确率      | 0.48203 |
| FPR 假阳性率      | 2.14%   |

根据这些指标，可以推导出混淆矩阵。

| 真实情况 / 预测结果 | 预测异常    | 预测正常      |
| ----------- | ------- | --------- |
| 真实异常        | TP = 25 | FN = 8    |
| 真实正常        | FP = 59 | TN = 2693 |

理解这四个数值非常重要。

$$
Precision=\frac{TP}{TP+FP} =\frac{25}{84}\approx29.76\%
$$

$$
Recall=\frac{TP}{TP+FN} =\frac{25}{33}\approx75.76\%
$$

模型检出了33个真实异常中的25个，同时产生了59次误报。

由于异常样本占比很低，即使全部预测为正常，普通 Accuracy（准确率）也能达到约98.82%。

因此异常检测项目更加关注 Precision、Recall 和 F1。

### 3.2 如何判断准确性测试是否通过？

真实源码 `quality.py`：

```python
def accuracy(result: dict, p: dict) -> None:
    for k in ("f1", "recall"):
        limit(k, result[k], p["min_" + k], True)
```

其中 `limit()`：

```python
def limit(name: str, value: float, bound: float, minimum: bool = False) -> None:
    if (
        not math.isfinite(value)
        or not math.isfinite(bound)
        or (value < bound if minimum else value > bound)
    ):
        raise GateError(f"{name}: {value} outside {'min' if minimum else 'max'} {bound}")
```

`GateError` 是继承自 `AssertionError` 的自定义异常。

YAML 配置：

```yaml
min_f1: 0.2
min_recall: 0.15
```

因此只要 F1 ≥ 0.2、Recall ≥ 0.15，两项指标均为有限数值，该测试就能通过。

当前模型满足这些最低验收阈值。但阈值较低，项目没有对 Precision、AP、FPR 设置对应的准确性门禁，也没有证据表明这些要求适合作为生产环境的模型质量标准。

## 四、`test_parity()` — 跨后端一致性测试

这是整个模型测试模块最重要的测试之一。

### 4.1 为什么两个后端的输出可能不同？

PyTorch 和 ONNX Runtime 即使运行同一个模型，也可能因为算子实现、浮点运算顺序、计算图优化等产生很小的误差。

因此跨后端测试需要验证两个层次。

| 层次                       | 验证目标           |
| ------------------------ | -------------- |
| Tensor Parity（张量一致性）     | 原始模型输出数值是否足够接近 |
| Prediction Parity（预测一致性） | 最终业务预测是否一致     |

### 4.2 `atol`、`rtol` 与 `np.allclose()`

Python 浮点数计算：

```python
0.1 + 0.2  # 0.30000000000000004
```

因此不能要求所有浮点运算结果都完全相同。

NumPy 的 `np.allclose(candidate, reference, atol=..., rtol=...)` 对每个元素使用以下判定公式。

[image](https://www.google.com/s2/favicons?domain=https://numpy.org\&sz=32)

NumPy v2.5 Manual

$$
|candidate-reference| \leq atol+rtol\times|reference|
$$

其中：

- **atol（Absolute Tolerance）**：绝对容忍误差。
- **rtol（Relative Tolerance）**：相对容忍误差。

项目使用：

```python
atol = 1e-5
rtol = 1e-4
```

为什么需要同时使用两种误差？

| 参考数值 | 允许的最大误差 |
| ---- | ------- |
| 0    | 0.00001 |
| 0.1  | 0.00002 |
| 1    | 0.00011 |
| 100  | 0.01001 |

当数值接近零时，绝对误差发挥主要作用。当数值较大时，相对误差能够适当扩大允许范围。

例如：

```python
np.allclose(1.00005, 1.0, atol=1e-5, rtol=1e-4)
# True
```

因为绝对误差为0.00005，小于允许误差0.00011。

### 4.3 真实的 `compare()` 函数

[compare.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/compare.py?utm_source=chatgpt.com)：

```python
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

第一步检查输出键名及 Shape 一致。

第二步将所有输出数组展平并拼接为一维数组。

例如：

```python
ref["reconstruction"].shape  # (2785, 1, 96)
```

执行 `ravel()` 之后：

```python
a.shape  # (267360,)
```

这里的267360来自：

$$
2785\times96=267360
$$

随后：

```python
d = np.abs(a - b)
```

计算所有元素的绝对误差。

| 指标             | 计算方法           |
| -------------- | -------------- |
| `max_abs`      | 最大绝对误差         |
| `mean_abs`     | 平均绝对误差         |
| `max_relative` | 带分母下限保护的最大相对误差 |
| `allclose`     | 每个元素是否满足浮点容忍误差 |

相对误差的分母：

```python
np.maximum(np.abs(a), policy["atol"])
```

避免参考值接近零时出现除零或误差无限放大的问题。

### 4.4 从原始张量一致性到业务预测一致性

真实测试函数：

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

其中：

| PyTorch | ONNX Runtime | 含义              |
| ------- | ------------ | --------------- |
| `a`     | `b`          | 模型指标字典          |
| `x`     | `y`          | 原始输出 TensorDict |
| `p`     | `q`          | 最终预测标签          |

预测一致率通过以下代码计算：

```python
(p == q).mean()
```

例如：

```python
p = np.array([0, 0, 1, 1, 0])
q = np.array([0, 1, 1, 1, 0])
p == q  # [True, False, True, True, True]
```

所以预测一致率为：

$$
Agreement=\frac45=80\%
$$

### 4.5 实际验收结果

根据仓库 [parity.csv](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/parity.csv?utm_source=chatgpt.com)：

| 指标         | 实际结果                      | 门禁要求            |
| ---------- | ------------------------- | --------------- |
| 最大绝对误差     | $1.1921\times10^{-6}$ | ≤ $10^{-5}$ |
| 平均绝对误差     | $7.6163\times10^{-8}$ | 记录              |
| 最大相对误差     | 0.008941                  | 记录              |
| `allclose` | True                      | True            |
| 预测一致率      | **100%**                  | ≥99.9%          |
| F1 差值      | 0                         | 记录              |

这里还有一项值得注意的设计。

除了 `allclose` 之外，项目还设置了独立的：

```python
max_abs: 0.00001
```

```python
def parity(result: dict, p: dict) -> None:
    limit("max_abs", result["max_abs"], p["max_abs"])
    limit("agreement", result["agreement"], p["min_agreement"], True)
    if not result["allclose"]:
        raise GateError("tensor tolerance exceeded")
```

因此即使某个输出误差满足 `allclose` 的相对容忍条件，也仍需满足最大绝对误差门禁。

**跨后端预测一致率100%说明两个后端在这2785个窗口上的异常预测完全一致。** 结合上一节的混淆矩阵可知，它们也同时遗漏了8个真实异常。所以一致性与模型准确性必须分别测试。

## 五、`test_robustness()` — 鲁棒性测试

鲁棒性（Robustness）关注输入数据发生扰动之后，模型能否继续正常工作，以及模型质量会下降多少。

### 5.1 六种真实扰动场景

| 扰动      | 含义     | 项目测试参数               |
| ------- | ------ | -------------------- |
| missing | 随机数据缺失 | 0%、1%、5%、10%、20%、30% |
| block   | 连续数据缺失 | 4、24、96个时间点          |
| noise   | 高斯噪声   | 0.05σ、0.2σ、0.5σ      |
| drift   | 整体数值偏移 | 0.25σ、1.0σ           |
| extreme | 局部极端值  | 5σ、10σ               |
| length  | 输入序列缩短 | 原长度50%、75%           |

这里的 $\sigma$ 是模型元数据中保存的训练集标准差。

### 5.2 随机缺失与连续缺失

真实 `perturb.py` 的主要逻辑：

```python
def perturb(raw: np.ndarray, kind: str, level: float, meta: dict) -> np.ndarray:
    rng = np.random.default_rng(meta["training"]["seed"])
    x = raw.copy()
    n = len(x)
    if kind == "missing":
        x[rng.choice(n, round(level * n), replace=False)] = np.nan
    elif kind == "block":
        i = int(rng.integers(0, n - int(level) + 1))
        x[i : i + int(level)] = np.nan
```

#### 随机缺失

假设：

```python
n = 2880
level = 0.3
```

需要选择：

$$
2880\times0.3=864
$$

个位置。

`rng.choice(n, 864, replace=False)` 从2880个索引中随机选取864个不重复的索引，将这些位置设为 NaN。

#### 连续缺失

假设：

```python
level = 96
```

`rng.integers()` 随机选择一个合法的起点 `i`，然后：

```python
x[i : i + 96] = np.nan
```

一次性将96个连续时间点设置为缺失。

红色表示缺失位置。随机缺失模拟零散采集失败，连续缺失模拟设备离线、通信中断等场景。

### 5.3 为什么缺失值还要进行填充？

模型输入契约禁止 NaN，所以鲁棒性测试需要在预处理前处理这些人为制造的缺失。

真实源码：

```python
if np.isnan(x).any():
    valid = np.where(np.isnan(x), 0, np.arange(1, n + 1))
    x = np.r_[meta["mean"], x][np.maximum.accumulate(valid)]
return x
```

这两行代码比较难理解。

假设：

```python
x = np.array([np.nan, 10, np.nan, np.nan, 13])
meta["mean"] = 8
```

第一步：

```python
valid = np.where(np.isnan(x), 0, np.arange(1, n + 1))
# [0, 2, 0, 0, 5]
```

有效值保存自身的一基索引，缺失值设为0。

第二步：

```python
np.maximum.accumulate(valid)
# [0, 2, 2, 2, 5]
```

累计最大值意味着，每个位置都保存最近一个有效数据的索引。

第三步：

```python
np.r_[8, x]
# [8, NaN, 10, NaN, NaN, 13]
```

将训练均值放在第0个位置。

最后按照累计索引取值：

```python
np.r_[8, x][[0, 2, 2, 2, 5]]
# [8, 10, 10, 10, 13]
```

这种方法称为 Forward Fill（前向填充），如果序列开头就缺失，则使用训练均值。

所以项目验证的是**经过缺失值处理后的模型整体推理流程**。直接传入 NaN 的情况由 `test_invalid()` 验证。

### 5.4 其他扰动的真实实现

```python
elif kind == "noise":
    x += rng.normal(0, level * meta["std"], n)
elif kind == "drift":
    x += level * meta["std"]
elif kind == "extreme":
    x[rng.choice(n, round(n * 0.01), replace=False)] += level * meta["std"]
elif kind == "length":
    return x[: int(n * level)]
```

其中：

- Noise 为每个原始数据点加入均值为零的随机高斯噪声。
- Drift 给全部数据点增加一个固定偏移量。这里模拟的是整体水平变化。
- Extreme 随机选择约1%的数据点，增加5倍或10倍训练标准差。
- Length 截取原始序列的前50%或75%。

这些扰动全部在原始时间序列上发生，再重新执行标准化和滑动窗口构造。

由于每次调用都使用配置中的固定随机种子初始化生成器，相同扰动参数可以在两个后端上重现，便于进行公平比较。

### 5.5 核心测试如何进行公平对照？

真实源码：

```python
@pytest.mark.robustness
def test_robustness(bench, engine, change, record):
    kind, level = change
    raw = perturb(bench.raw, kind, level, bench.task.meta)
    base, _, _ = bench.evaluate(engine, bench.raw[: len(raw)] if kind == "length" else None)
    result, _, _ = bench.evaluate(engine, raw)
    record(kind=kind, level=level, clean=base, changed=result, drop=base["f1"] - result["f1"])
    assert base["n"] == result["n"] and 0 <= result["f1"] <= 1
    if level == 0:
        assert base == result
```

最容易忽略的是：

```python
bench.raw[: len(raw)] if kind == "length" else None
```

假设序列长度缩短为50%。

$$
2880\times0.5=1440
$$

只能构造：

$$
1440-96+1=1345
$$

个窗口。

如果直接将1345个窗口的 F1 与完整2785个窗口的 F1 比较，两组数据包含的异常点可能不同。

因此项目对正常数据也进行相同长度的截取。

| 指标     | Clean | Perturbed |
| ------ | ----- | --------- |
| 原始序列长度 | 1440  | 1440      |
| 窗口数量   | 1345  | 1345      |
| 真实异常数  | 16    | 16        |

这保证了相同时间范围、相同标签和相同数据规模的对照。

### 5.6 为什么鲁棒性通过不代表模型鲁棒性很好？

根据历史 [robustness.csv](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/robustness.csv?utm_source=chatgpt.com)，选取 ONNX Runtime 后端的部分真实结果：

00.1250.250.3750.5干净数据缺失10%缺失30%噪声0.5σ漂移1σ

| 场景      | F1      | F1 下降量  |
| ------- | ------- | ------- |
| 干净数据    | 0.42735 | 0       |
| 随机缺失10% | 0.41739 | 0.00996 |
| 随机缺失30% | 0.31579 | 0.11156 |
| 噪声0.5σ  | 0.19355 | 0.23380 |
| 漂移1σ    | 0.03714 | 0.39021 |

可以看到，整体漂移1σ时，F1 甚至下降至0.03714。

可是相应鲁棒性测试仍然能够通过。

原因就在真实断言：

```python
assert base["n"] == result["n"] and 0 <= result["f1"] <= 1
```

当前测试主要验证：

- 扰动后的模型能够完成推理与评估。
- 正常数据与扰动数据的评估数量一致。
- F1 位于合法范围。
- 零扰动时，评估结果保持一致。

实际 F1 的下降幅度被记录下来，但没有为每一种扰动设置独立的最大退化门禁。

配置中的 `max_robust_drop` 用于版本回归中对固定鲁棒性场景的质量退化检查。

**因此必须区分鲁棒性测试流程通过、模型鲁棒性指标及模型能否满足实际业务要求。**

## 六、性能测试、回归测试与独立实战

### 6.1 `test_performance()` — 性能测试

```python
@pytest.mark.performance
def test_performance(cfg, engine, batch, threads, record):
    reg = Registry(cfg)
    task = AnomalyDetectionTask(reg.metadata())
    raw, _, _ = task.generate_test_inputs(task.load_dataset())
    runs = performance(reg, task, raw, engine, threads, batch)
    record(runs=runs)
    for r in runs:
        assert r["batch"] == batch and r["throughput"] > 0
        quality.limit("rss", r["rss_mb"], cfg["policy"]["max_rss_mb"])
```

该函数负责启动性能测量并判定基本性能要求。

| 检查项              | 目的               |
| ---------------- | ---------------- |
| 实际 Batch Size 一致 | 防止性能实验使用错误输入规模   |
| throughput > 0   | 验证推理吞吐量有效        |
| RSS ≤ 1536 MB    | 验证采样到的进程内存占用满足门禁 |

每次测试内部还会记录分阶段延迟、P50、P95、P99 等指标。

当前函数没有直接对每种参数组合设置 P95 延迟上限。延迟回归控制主要在后续的版本回归流程中启用。

具体计时方法将在第11课学习。

### 6.2 `test_regression()` — 模型版本回归

```python
@pytest.mark.regression
def test_regression(cfg, engine, record, pytestconfig):
    record(**check_version(cfg, engine, pytestconfig.getoption("--timing-gate")))
```

`check_version()` 加载冻结的 Baseline，检查模型制品、数据及 benchmark 配置的兼容性，再测量当前模型的准确性、固定鲁棒性场景、输出误差及性能。

主要门禁：

| 门禁               | 默认要求                  |
| ---------------- | --------------------- |
| 最低 F1            | ≥0.2                  |
| F1 最大下降量         | ≤0.03                 |
| 固定鲁棒性场景最大 F1 下降量 | ≤0.05                 |
| 原始输出最大绝对误差       | ≤0.00001              |
| RSS              | ≤1536 MB              |
| P95 最大增长比例       | ≤100%，需启用 timing gate |

需要注意，`--timing-gate` 默认关闭。开启后才会强制执行相对延迟回归门禁。

Baseline 的冻结与版本兼容性验证将在第12课详细讲解。

### 6.3 独立实战：如何增加更有价值的鲁棒性门禁？

假设有一个新增测试需求，随机缺失率为10%时，模型 F1 允许的最大绝对下降量为0.05。

可以在原有鲁棒性测试体系基础上增加：

```python
import pytest
from ai_model_testbench.perturb import perturb
@pytest.mark.robustness
def test_missing_quality(bench, engine):
    clean, _, _ = bench.evaluate(engine)
    raw = perturb(bench.raw, "missing", 0.1, bench.task.meta)
    changed, _, _ = bench.evaluate(engine, raw)
    drop = clean["f1"] - changed["f1"]
    assert drop <= 0.05, f"F1 degradation exceeded: {drop}"
```

这项测试会根据现有动态参数化机制，自动生成两个后端对应的测试项。

建议同时保留原来的鲁棒性测量测试。新增门禁适用范围和阈值需要根据实际业务要求进一步确定。

以上是基于真实项目 API 提出的练习，尚未写入仓库或运行。

## 七、模块三总结与速记

| 测试     | 一句话理解                   |
| ------ | ----------------------- |
| 数据质量   | 测试数据与真实标签是否可靠           |
| 模型契约   | 输入输出及模型行为是否满足接口约定       |
| 非法输入   | 系统能否正确拒绝不受支持的输入         |
| 准确性    | 模型预测质量是否达到要求            |
| Parity | 不同推理后端的张量及预测是否一致        |
| 鲁棒性    | 输入发生变化后，流程是否正常、质量退化多少   |
| 性能     | 推理延迟、吞吐量和内存是否满足要求       |
| 回归     | 修改后的模型相对已有版本是否发生不可接受的退化 |

64项模型测试与54项功能测试的关系：

$$
64=54_{\text{功能测试}}+8_{\text{性能测试}}+2_{\text{回归测试}}
$$

至此，模块三全部四节课已经完成。

你已经学习了从测试需求设计、Pytest 测试编排、动态参数化和 Fixture，到资源复用、测试隔离及 AI 模型质量验证的完整过程。

本节所使用的实验数据均来自仓库历史记录，未重新执行实验或修改仓库。

**下一节进入模块四，第11课《Benchmark 与推理性能分析》。**

## 附录 · 粘贴稿中的前一版开头

**预计学习时间 60 分钟。**

本节是模块三最后一课。已实际重新读取 [test_validation.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/model/test_validation.py?utm_source=chatgpt.com)、[compare.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/compare.py?utm_source=chatgpt.com)、[perturb.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/perturb.py?utm_source=chatgpt.com)、[quality.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/quality.py?utm_source=chatgpt.com) 及相关实验结果。

### 一、AI 模型测试体系

前面已经学习如何利用 Pytest 搭建测试框架。本节重点是如何设计真正有价值的 AI 模型测试用例。

| 测试函数                | 验证目标         | 数量     | 优先级 |
| ------------------- | ------------ | ------ | --- |
| `test_data_quality` | 数据质量与标签对齐    | 1      | P0  |
| `test_contract`     | 模型接口契约与输出稳定性 | 4      | P0  |
| `test_invalid`      | 非法输入处理       | 10     | P0  |
| `test_accuracy`     | 模型预测质量       | 2      | P0  |
| `test_parity`       | 跨后端一致性       | 1      | P0  |
| `test_robustness`   | 数据扰动下的模型表现   | 36     | P0  |
| `test_performance`  | 推理性能与资源占用    | 8      | P1  |
| `test_regression`   | 模型版本回归       | 2      | P1  |
| **合计**              |              | **64** |     |

其中前六个函数生成54项功能测试，后两个函数生成10项性能与版本回归测试。

```mermaid
flowchart TD
  A["原始数据"]
  B["数据质量测试"]
  C["模型输入"]
  D["契约与非法输入测试"]
  E["Backend 模型推理"]
  F["模型输出"]
  G["数值一致性测试"]
  H["后处理与异常预测"]
  I["准确性与鲁棒性测试"]
  J["性能测试"]
  K["版本回归测试"]
  A --> B --> C --> D --> E --> F
  F --> G & H
  H --> I
  E --> J
  G & I --> K
```

### 二、基础功能测试：数据质量、契约、非法输入

#### 2.1 `test_data_quality`（数据质量测试）

真实源码：

```python
@pytest.mark.smoke
def test_data_quality(bench, record):
    """Official chronology, split isolation and label alignment."""
    a, b, c = bench.parts
    assert (len(a), len(b), len(c)) == (2016, 672, 2880)
    assert len(bench.ts) == len(bench.y) == len(bench.x["kpi"])
    assert bench.ts[0] == c.Timestamp.iloc[bench.task.w - 1]
    assert bench.ts[-1] == c.Timestamp.iloc[-1]
    record(windows=len(bench.y), positive=int(bench.y.sum()))
```

这里验证四个关键问题。

| 断言                  | 验证目标              |
| ------------------- | ----------------- |
| `(2016, 672, 2880)` | 数据集划分是否正确         |
| 三者长度相等              | 时间戳、标签、输入窗口数量是否匹配 |
| 首个时间戳               | 第一个标签是否对应第一个窗口末尾  |
| 最后时间戳               | 最后一个窗口是否与原始序列末尾对齐 |

回顾滑动窗口：

$$
2880-96+1=2785
$$

因此：

```python
bench.x["kpi"].shape  # (2785, 1, 96)
bench.y.shape         # (2785,)
bench.ts.shape        # (2785,)
```

为什么测试首个时间戳需要使用 `w - 1`？

因为第一个96点窗口的索引范围为 `0～95`，异常标签对应最后一个时间点，即索引95。

实际上，在 Fixture 创建 `Resources` 的阶段，还会执行 SHA256、数据 Schema、时间划分、标准化参数等检查。这里的测试进一步验证了准备完成后的模型输入是否正确对齐。

#### 2.2 `test_contract`（模型契约测试）

Contract（契约）指一个组件明确承诺满足的接口与行为规范。

例如，项目的 Autoencoder 具有如下输入输出契约。

| 属性        | 输入           | 输出               |
| --------- | ------------ | ---------------- |
| Tensor 名称 | `kpi`        | `reconstruction` |
| Shape     | `[B, 1, 96]` | `[B, 1, 96]`     |
| Dtype     | float32      | float32          |
| 数值要求      | 有限数值         | 有限数值             |

真实源码：

```python
@pytest.mark.smoke
def test_contract(bench, engine, batch, record):
    """Finite, deterministic and batch-invariant output."""
    s = bench.session(engine)
    x = {k: v[:batch] for k, v in bench.x.items()}
    out = s.infer(x)
    again = s.infer(x)
    single = s.infer({k: v[:1] for k, v in x.items()})
    for k in out:
        np.testing.assert_array_equal(out[k], again[k])
        np.testing.assert_allclose(out[k][:1], single[k], atol=1e-5, rtol=1e-4)
    record(shape=list(next(iter(out.values())).shape), provider=s.provider)
```

这个测试验证三个方面。

**第一，输入输出契约。**

`Backend.infer()` 内部已经实现：

```python
dims = {}
check(x, self.inputs, dims)
y = self.run(x)
check(y, self.outputs, dims)
return y
```

因此调用 `s.infer(x)` 就会自动校验输入输出名称、Shape、Dtype 和非有限数值。

其中共用同一个 `dims` 字典，可以约束动态 Batch 维度保持一致。

**第二，Determinism（确定性）。**

```python
out = s.infer(x)
again = s.infer(x)
np.testing.assert_array_equal(out[k], again[k])
```

在相同模型、后端、会话及输入条件下，连续两次推理的输出必须逐元素相等。

它可以发现某些随机性、模型状态变化或者推理不稳定问题。不过仅验证了当前会话中相同输入的重复推理，不能直接保证跨设备、跨版本的完全可复现性。

**第三，Batch Invariance（批量不变性）。**

对于 Batch Size 为32的情况：

```python
x["kpi"].shape  # (32, 1, 96)
```

先执行32个样本的批量推理，再单独执行第一个样本的推理。
