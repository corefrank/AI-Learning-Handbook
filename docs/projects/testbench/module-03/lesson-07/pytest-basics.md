---
title: 模块三 · 第7课：软件测试理论与 Pytest 基础
label: 软件测试理论与 Pytest 基础
order: 1
---
# 模块三 · 第7课：软件测试理论与 Pytest 基础

**预计学习时间：60分钟**

本节课基于已经实际阅读的 AI Model TestBench 仓库源码，包括 `tests/unit/` 和 `tests/integration/` 下的全部七个测试文件，以及 `test_validation.py`、`conftest.py`、`pyproject.toml` 和相关被测函数。

## 1. 学习目标与优先级

| 优先级   | 学习内容                             | 时间   |
| ----- | -------------------------------- | ---- |
| 🔴 P0 | 软件测试理论与测试用例设计                    | 15分钟 |
| 🔴 P0 | Pytest、assert、raises、parametrize | 20分钟 |
| 🔴 P0 | Fixture、Marker、tmp_path          | 10分钟 |
| 🟠 P1 | Mock、patch、monkeypatch           | 10分钟 |
| 🟠 P1 | 行覆盖率、分支覆盖率及局限                    | 5分钟  |
| ⚪ P2  | Pytest 插件内部实现                    | 暂缓   |

**本节最重要的目标是能够独立将一个测试需求转化为 Pytest 自动化测试用例。**

## 2. 软件测试究竟是什么？

### 2.1 从项目中的实际问题出发

假设已经完成 CNN Autoencoder 的训练，并导出了 ONNX 模型。

现在构造一个张量：

```python
x = np.zeros((32, 1, 96), dtype=np.float32)
out = session.infer({"kpi": x})
```

模型成功返回了推理结果。

但是，我们还有很多问题需要回答：

- 输出张量的 Shape 是否正确？
- 输入包含 NaN 时，系统会发生什么？
- 数据和标签是否正确对齐？
- PyTorch 和 ONNX Runtime 的输出是否一致？
- 模型的异常检测 F1 是否达到要求？
- 模型版本更新后，推理性能是否出现退化？
- 模型使用结束后，资源是否被正确释放？

**软件测试（Software Testing）是通过构造输入、执行被测软件、检查输出或行为，判断软件是否满足预先定义的要求。**

```mermaid
flowchart TD
  A["构造测试输入"]
  B["执行被测系统"]
  C["获取实际结果"]
  D["是否满足预期结果"]
  E["预先定义的测试要求"]
  F["PASS 测试通过"]
  G["FAIL 测试失败"]
  A --> B --> C --> D
  E --> D
  D -->|是| F
  D -->|否| G
```

软件测试中有一个重要概念，**Test Oracle（测试判定依据）**。

它可以是：

- 预先计算出的正确数值。
- 数据的 Shape、Dtype。
- 某种数学性质。
- 预先规定的异常类型。
- 模型参考输出。
- 模型质量或性能阈值。

例如，项目中要求模型的 F1 大于等于 0.2，这个阈值就是模型准确性测试的判定依据之一。

### 2.2 软件测试与调试的区别

| 概念   | Software Testing 软件测试 | Debugging 调试             |
| ---- | --------------------- | ------------------------ |
| 目标   | 发现软件是否存在问题            | 定位并解决问题                  |
| 操作   | 执行测试用例                | 检查变量、日志、断点               |
| 输出   | PASS、FAIL、异常信息        | 缺陷原因与修复方案                |
| 项目实例 | 发现后端接受了非法张量           | 定位 `backends.py` 的输入检查逻辑 |

一般的工程流程如下。

```mermaid
flowchart TD
  A["执行自动化测试"]
  B["是否通过"]
  C["继续其他测试"]
  D["分析失败信息"]
  E["定位缺陷"]
  F["修复代码"]
  A --> B
  B -->|通过| C
  B -->|失败| D --> E --> F --> A
```

## 3. 从测试需求到测试用例

### 3.1 五个基本概念

| 英文               | 中文   | 项目中的例子                 |
| ---------------- | ---- | ---------------------- |
| Test Requirement | 测试需求 | 模型必须拒绝非法输入             |
| Test Plan        | 测试计划 | 确定测试范围、后端、指标、执行环境      |
| Test Case        | 测试用例 | 向 PyTorch 输入包含 NaN 的张量 |
| Expected Result  | 预期结果 | 抛出 `ValueError`        |
| Actual Result    | 实际结果 | 程序实际返回的结果或异常           |

假设我们有这样一个测试需求：

> 推理后端必须能够正确拒绝包含非有限数值的输入。

可以将其转换成以下测试用例。

| 字段   | 内容                              |
| ---- | ------------------------------- |
| 被测对象 | `Backend.infer()`               |
| 前置条件 | 模型已经成功加载                        |
| 测试输入 | Shape 为 `[1, 1, 96]`、包含 NaN 的张量 |
| 测试操作 | 调用 `infer()`                    |
| 预期结果 | 抛出 `ValueError`                 |
| 判定标准 | 是否产生预期异常                        |

再将该测试用例转换成 Python 代码，就可以实现自动化验证。

```python
with pytest.raises(ValueError):
    session.infer({"kpi": invalid_input})
```

### 3.2 为什么需要自动化测试？

假设每次修改模型后，都需要手动：

1. 加载 PyTorch 模型和 ONNX 模型。
2. 构造不同 Batch Size 的输入。
3. 测试各种非法输入。
4. 比较两个模型的推理结果。
5. 检查模型质量指标。
6. 测量推理性能。
7. 记录测试结果。

随着模型版本、数据场景和推理后端越来越多，这些工作会产生大量重复劳动，也很容易发生遗漏。

自动化测试平台能够统一完成这些测试的准备、执行、判定与记录。

在项目中，可以将整个系统划分为两个部分。

| 被测系统（System Under Test） | 测试系统（Test System） |
| ----------------------- | ----------------- |
| Model Registry          | Pytest            |
| Task Adapter            | 测试配置              |
| Inference Backend       | 测试用例              |
| 模型与推理结果                 | 测试断言、测试报告         |

前两个模块主要学习了被测系统。本模块主要学习如何验证这个系统。

## 4. 软件测试的五种常见类型

### 4.1 Unit Test（单元测试）

单元测试用于验证程序中的一个较小功能单元，通常是函数、方法或类。

#### 真实源码

[tests/unit/test_eon.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/unit/test_eon.py?utm_source=chatgpt.com)

```python
import numpy as np
import pytest
from ai_model_testbench.eon import windows, scores, metrics
def test_alignment():
    x = windows(np.arange(6), dict(mean=1, std=2, training=dict(window=4)))
    assert x.shape == (3, 1, 4)
    np.testing.assert_array_equal(scores(x, np.zeros_like(x)), [1, 2.25, 4])
    assert metrics(np.array([0, 1, 1]), np.array([1, 2, 3]), 1)["f1"] == 1
```

这个测试验证三个功能。

| 函数          | 测试目标       |
| ----------- | ---------- |
| `windows()` | 标准化与滑动窗口构造 |
| `scores()`  | 异常分数计算     |
| `metrics()` | 评价指标计算     |

#### 第一步：构造测试输入

```python
np.arange(6)
# array([0, 1, 2, 3, 4, 5])
```

传入 `windows()` 的配置为：

```python
{"mean": 1, "std": 2, "training": {"window": 4}}
```

执行标准化：

$$
z=\frac{x-\mu}{\sigma}
$$

得到：

```python
[-0.5, 0, 0.5, 1, 1.5, 2]
```

#### 第二步：验证滑动窗口

六个数据点，窗口长度为四。

$$
N=6-4+1=3
$$

| 窗口       | 第1个值 | 第2个值 | 第3个值 | 第4个值    |
| -------- | ---- | ---- | ---- | ------- |
| Window 1 | -0.5 | 0    | 0.5  | **1**   |
| Window 2 | 0    | 0.5  | 1    | **1.5** |
| Window 3 | 0.5  | 1    | 1.5  | **2**   |

因此输出 Shape 应为：

```python
(3, 1, 4)
```

测试代码执行：

```python
assert x.shape == (3, 1, 4)
```

#### 第三步：验证异常分数

真实被测源码 `eon.py`：

```python
def scores(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    return np.square(x[:, 0, -1] - out[:, 0, -1])
```

其中：

```python
np.zeros_like(x)
```

创建一个 Shape 和 Dtype 与 `x` 相同的全零数组，作为人为构造的重构结果。

每个窗口最后一个位置的平方误差分别为：

$$
[1^2,1.5^2,2^2]=[1,2.25,4]
$$

因此执行：

```python
np.testing.assert_array_equal(scores(x, np.zeros_like(x)), [1, 2.25, 4])
```

#### 第四步：验证 F1

```python
metrics(np.array([0, 1, 1]), np.array([1, 2, 3]), 1)["f1"]
```

`metrics()` 中使用：

```python
p = score > threshold
```

| 真实标签 | 异常分数 | 阈值 | 预测标签 |
| ---- | ---- | -- | ---- |
| 0    | 1    | 1  | 0    |
| 1    | 2    | 1  | 1    |
| 1    | 3    | 1  | 1    |

三项预测全部正确，因此 F1 为 1。

这里的 F1 是人为构造数据得到的预期单元测试结果，与真实 CNN 模型在 EON 测试集上的 F1 无关。

**这就是单元测试的典型设计方式，通过很小且可以手工计算的数据，验证基础算法是否实现正确。**

### 4.2 Integration Test（集成测试）

集成测试用于验证多个组件连接起来后，能否正确协作。

即使 Registry 和 Backend 各自工作正常，连接起来仍可能发生接口不匹配、模型加载失败或者资源清理错误。

#### 真实源码

[tests/integration/test_pipeline.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/integration/test_pipeline.py?utm_source=chatgpt.com)

```python
@pytest.mark.parametrize("name", ["torch", "ort"])
def test_lifecycle(cfg, name):
    s = backend(name, Registry(cfg))
    with s:
        assert s.input_metadata()["kpi"]["shape"][0] == "batch"
        assert "reconstruction" in s.output_metadata()
    with pytest.raises(RuntimeError):
        s.infer({})
```

它涉及以下组件：

```mermaid
flowchart TD
  A["Registry(cfg)"]
  B["backend(name, registry)"]
  C["with s 加载模型"]
  D["验证输入输出元数据"]
  E["退出 with，清理会话"]
  F["验证关闭后的推理调用被拒绝"]
  A --> B --> C --> D --> E --> F
```

逐行理解：

```python
s = backend(name, Registry(cfg))
```

创建真实的 Registry，并进一步创建相应 Backend 对象。

```python
with s:
```

调用 Backend 的 `__enter__()`，加载真实模型。

```python
assert s.input_metadata()["kpi"]["shape"][0] == "batch"
```

验证输入的第一个维度为模型声明的动态 Batch 维度。

```python
assert "reconstruction" in s.output_metadata()
```

验证输出元数据中包含 `reconstruction`。

退出 `with` 后：

```python
with pytest.raises(RuntimeError):
    s.infer({})
```

验证后端关闭之后无法继续正常调用推理。

这属于集成测试，因为它验证了 Registry、Backend、真实模型制品以及资源生命周期之间的协作。该用例没有在 `with s` 内执行正常输入的推理。

### 4.3 End-to-End Test（端到端测试，E2E）

端到端测试用于验证一个完整的业务流程。

项目中的典型例子是 [tests/integration/test_release.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/integration/test_release.py?utm_source=chatgpt.com) 里的 `test_release_guard()`。

它包含以下操作。

```mermaid
flowchart TD
  A["复制已有模型与数据至临时目录"]
  B["冻结参考模型 Baseline"]
  C["生成候选模型配置"]
  D["训练候选模型 1 Epoch"]
  E["导出 ONNX"]
  F["计算候选模型指标"]
  G["比较参考模型和候选模型"]
  H["验证质量门禁拒绝不合格模型"]
  A --> B --> C --> D --> E --> F --> G --> H
```

这是从模型制品准备、模型训练、导出 ONNX 到发布质量验证的端到端流程。

由于涉及模型训练、部署和评估，执行成本通常比普通单元测试更高。

### 4.4 Smoke Test（冒烟测试）

冒烟测试是一组用于快速检查系统关键功能是否正常的测试。

项目中有三个模型测试函数被标记为 `smoke`：

```python
@pytest.mark.smoke
def test_data_quality(bench, record):
    ...
@pytest.mark.smoke
def test_contract(bench, engine, batch, record):
    ...
@pytest.mark.smoke
@pytest.mark.parametrize("bad", ["nan", "empty", "name", "rank", "dtype"])
def test_invalid(bench, engine, bad):
    ...
```

默认 EON 配置下：

| 测试函数                | 数量计算                 | 测试项    |
| ------------------- | -------------------- | ------ |
| `test_data_quality` | 1                    | 1      |
| `test_contract`     | 2个后端 × 2种 Batch Size | 4      |
| `test_invalid`      | 2个后端 × 5种非法输入        | 10     |
| **合计**              |                      | **15** |

如果修改了 Backend 的实现，可以先运行冒烟测试，快速判断整体基础功能是否正常。

```bash
python scripts/run_tests.py --smoke
```

### 4.5 Regression Test（回归测试）

回归测试用于验证软件或模型发生变化后，原本正确的功能和质量是否仍然满足要求。

例如，修改模型加载方式后：

- 原有功能是否正常？
- 输出是否出现不可接受的数值误差？
- 模型的 F1 是否明显下降？
- 推理延迟是否增加？
- 内存占用是否出现退化？

项目中的 `test_regression()` 负责模型版本回归验证。

```python
@pytest.mark.regression
def test_regression(cfg, engine, record, pytestconfig):
    record(**check_version(cfg, engine, pytestconfig.getoption("--timing-gate")))
```

具体 Baseline 和 Quality Gate 的实现将在第12课详细学习。

### 4.6 五种测试的关系

| 测试类型  | 验证范围或目的    | 通常执行成本  |
| ----- | ---------- | ------- |
| 单元测试  | 小型功能单元     | 低       |
| 集成测试  | 多个组件协作     | 中       |
| 端到端测试 | 完整业务流程     | 较高      |
| 冒烟测试  | 快速验证关键功能   | 通常较低    |
| 回归测试  | 验证修改后的系统质量 | 取决于测试范围 |

需要理解两种不同的分类维度：

- 单元、集成、端到端描述测试范围。
- 冒烟、回归描述测试目的与执行场景。

一个集成测试也可以同时作为冒烟测试或回归测试。

## 5. 黑盒、白盒与测试用例设计

### 5.1 Black-box Testing（黑盒测试）

根据软件的外部接口、输入和预期行为设计测试。

例如：

```python
with pytest.raises(ValueError):
    session.infer({"kpi": invalid_input})
```

只要知道非法输入应该被拒绝，就可以设计该测试，无须掌握 CNN 或 Backend 的内部检查逻辑。

### 5.2 White-box Testing（白盒测试）

根据程序内部的实现、分支、变量和状态设计测试。

例如，项目中的 `Backend.infer()`：

```python
def infer(self, x: TensorDict) -> TensorDict:
    if self.session is None:
        raise RuntimeError("inactive backend")
    dims = {}
    check(x, self.inputs, dims)
    y = self.run(x)
    check(y, self.outputs, dims)
    return y
```

阅读源码后，可以有意识地构造不同执行路径。

| 内部状态                   | 预期执行路径          |
| ---------------------- | --------------- |
| `self.session is None` | 抛出 RuntimeError |
| 会话已加载，输入非法             | 输入检查失败          |
| 会话已加载，输入合法             | 执行推理并检查输出       |
| 模型输出非法                 | 输出检查失败          |

黑盒测试与白盒测试可以结合使用。例如，先根据接口需求设计非法输入测试，再阅读源码寻找遗漏的检查分支。

### 5.3 Equivalence Partitioning（等价类划分）

一个函数的可能输入有无数种，无法穷举全部情况。

等价类划分将具有相似预期行为的输入归为一类，然后选择具有代表性的输入进行测试。

项目的非法模型输入可以划分为：

| 输入等价类   | 代表性输入                | 预期结果 |
| ------- | -------------------- | ---- |
| 正确输入    | `float32`、`[1,1,96]` | 正常推理 |
| 非有限数值   | NaN                  | 拒绝   |
| 空 Batch | `[0,1,96]`           | 拒绝   |
| 错误名称    | `other`              | 拒绝   |
| 错误维数    | `[1,96]`             | 拒绝   |
| 错误数据类型  | `float64`            | 拒绝   |

这就是项目中 `test_invalid()` 的设计思路。

### 5.4 Boundary Value Analysis（边界值分析）

很多缺陷会出现在允许范围的边界附近。

例如，`config.py` 要求 Batch Size 为正整数，并且不能超过可用窗口数量。

默认配置下：

$$
1\leq B\leq2785
$$

应该重点测试：

| Batch Size | 位置    | 预期结果 |
| ---------- | ----- | ---- |
| -1         | 非法负数  | 拒绝   |
| 0          | 最小值以下 | 拒绝   |
| 1          | 最小合法值 | 通过   |
| 2          | 最小值附近 | 通过   |
| 2784       | 最大值附近 | 通过   |
| 2785       | 最大合法值 | 通过   |
| 2786       | 最大值以上 | 拒绝   |

实际项目已在 `test_bad_config()` 中测试 `batch_sizes=[0]`。表格中的其余值是我们可以进一步新增的测试场景。

另一个真实边界测试来自 `tests/unit/test_bounds.py`：

```python
@pytest.mark.parametrize(
    ("key", "field", "v"),
    [
        ("policy", "atol", 0),
        ("policy", "min_f1", 2),
        ("training", "window", 7),
        ("perturbations", "missing", [2]),
        ("perturbations", "other", [1]),
    ],)
def test_nested(cfg, key, field, v):
    c = deepcopy(cfg)
    c[key][field] = v
    with pytest.raises(ValueError):
        validate(c)
```

其中，`min_f1=2` 超过了指标允许的 `[0,1]` 范围，`window=7` 不满足项目的训练窗口限制。

该测试结合了非法范围、边界值和非法配置类别的检查。

### 5.5 正向、负向与异常路径测试

| 类型                         | 目的           | 项目实例                   |
| -------------------------- | ------------ | ---------------------- |
| Positive Test 正向测试         | 验证正常行为       | `test_alignment`       |
| Negative Test 负向测试         | 验证非法输入被正确处理  | `test_invalid`         |
| Exception Path Test 异常路径测试 | 验证异常发生后的程序行为 | `test_context_cleanup` |

尤其要记住，程序主动抛出正确的异常，也可以意味着测试成功。

## 6. Pytest 究竟是什么？

Pytest 是一个 Python 自动化测试框架，负责：

- 自动发现测试函数。
- 为测试准备依赖资源。
- 根据参数生成多个测试用例。
- 执行测试并捕获异常。
- 筛选不同测试类别。
- 汇总测试结果。
- 通过插件生成报告与覆盖率统计。

### 6.1 项目中的 Pytest 配置

真实源码 [pyproject.toml](https://github.com/corefrank/AI-Model-TestBench/blob/main/pyproject.toml?utm_source=chatgpt.com) 的相关部分：

```toml
[project.optional-dependencies]
dev = ["pytest==8.4.2","pytest-html==4.1.1","pytest-cov==7.0.0","matplotlib==3.10.7","ruff==0.14.5"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--strict-markers"
markers = ["smoke","accuracy","performance","robustness","regression","fault","parity","full"]
```

| 依赖或配置              | 作用                 |
| ------------------ | ------------------ |
| `pytest`           | 测试框架主体             |
| `pytest-html`      | 生成 HTML 测试报告       |
| `pytest-cov`       | 集成代码覆盖率检测          |
| `testpaths`        | 默认测试发现目录           |
| `addopts`          | 默认附加命令行参数          |
| `--strict-markers` | 使用未注册 Marker 时报告错误 |
| `markers`          | 注册自定义测试类别          |

### 6.2 Pytest 的测试发现规则

默认情况下，Pytest 会发现：

- `test_*.py` 或 `*_test.py` 文件。
- 以 `test_` 开头的测试函数。
- 符合收集规则的、以 `Test` 开头的测试类中的测试方法。

因此，项目中的测试代码不需要手动执行：

```python
test_alignment()
test_invalid(...)
```

Pytest 会自动发现并调用它们。

### 6.3 常用命令

在仓库根目录运行：

```bash
# 安装项目及开发依赖
python -m pip install -e ".[dev]"

# 执行默认测试
python -m pytest

# 只收集测试，不执行测试函数
python -m pytest --collect-only -q

# 仅执行单元测试
python -m pytest tests/unit -v

# 仅执行指定文件
python -m pytest tests/unit/test_eon.py -v

# 仅执行指定测试函数
python -m pytest tests/unit/test_eon.py::test_alignment -v

# 按测试标记筛选
python -m pytest -m smoke -v

# 按测试名称筛选
python -m pytest -k "alignment or invalid" -v
```

| 参数               | 含义             |
| ---------------- | -------------- |
| `-v`             | Verbose，显示详细信息 |
| `-q`             | Quiet，减少输出内容   |
| `-m`             | 按 Marker 筛选    |
| `-k`             | 按名称表达式筛选       |
| `--collect-only` | 只发现和收集测试项      |

项目还提供了完整测试入口：

```bash
python scripts/run_tests.py --prepare
```

`--prepare` 用于准备所需数据、模型制品及 Baseline。

需要注意，直接调用 Pytest 时，项目的 `conftest.py` 仍然会被加载，执行配置读取及其他测试框架逻辑。

## 7. Pytest 三大基本功能（P0）

### 7.1 `assert` —— 验证预期结果

`assert` 是 Python 自带的语法。

```python
assert condition
```

- 条件为 `True`，程序继续执行。
- 条件为 `False`，抛出 `AssertionError`。

例如：

```python
assert x.shape == (3, 1, 4)
```

假设程序错误地生成了两个窗口：

```python
x.shape  # (2, 1, 4)
assert x.shape == (3, 1, 4)
# AssertionError
```

Pytest 捕获这个错误，并将当前测试项标记为失败，同时输出实际值和预期值。

#### NumPy 数组如何断言？

对于 NumPy 数组：

```python
actual == expected
```

通常得到一个布尔数组。

例如：

```python
np.array([1, 2, 3]) == np.array([1, 2, 4])
# array([True, True, False])
```

因此直接对这两个数组使用普通 `assert` 可能产生布尔值歧义错误。

项目使用了：

```python
np.testing.assert_array_equal(actual, expected)
```

对于存在浮点误差的情况，则使用：

```python
np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
```

这两种 NumPy 断言失败时都会抛出 `AssertionError`，进而导致 Pytest 测试失败。

`atol` 和 `rtol` 将在第10课详细学习。

### 7.2 `pytest.raises()` —— 验证预期异常

真实源码 `tests/unit/test_eon.py`：

```python
@pytest.mark.parametrize("x", [np.arange(3), np.array([1, 2, 3, np.nan])])
def test_bad_series(x):
    with pytest.raises(ValueError):
        windows(x, dict(training=dict(window=4)))
```

对应的被测函数：

```python
def windows(series: np.ndarray, meta: dict) -> np.ndarray:
    w = meta["training"]["window"]
    if series.ndim != 1 or len(series) < w or not np.isfinite(series).all():
        raise ValueError("invalid series")    # 省略后续标准化与滑动窗口计算
```

这里人为构造了两个非法输入。

| 输入            | 问题       | 预期异常       |
| ------------- | -------- | ---------- |
| `[0,1,2]`     | 长度3小于窗口4 | ValueError |
| `[1,2,3,NaN]` | 包含非有限数值  | ValueError |

`pytest.raises(ValueError)` 是一个上下文管理器，用于验证 `with` 代码块是否抛出指定异常。

| 实际运行情况        | 测试结果 |
| ------------- | ---- |
| 抛出 ValueError | PASS |
| 未抛出异常         | FAIL |
| 抛出 KeyError   | FAIL |

如果需要检查异常信息，可以使用：

```python
with pytest.raises(ValueError, match="shape"):
    check(inputs, spec, {})
```

`match` 会使用正则表达式检查异常消息。

还可以取得异常对象：

```python
with pytest.raises(ValueError) as exc:
    windows(np.arange(3), {"training": {"window": 4}})
print(str(exc.value))
# invalid series
```

这一写法适合进一步判断、记录异常信息。

### 7.3 `pytest.mark.parametrize()` —— 参数化测试

参数化测试（Parameterized Testing）允许使用同一个测试函数运行多组输入。

真实源码 [tests/unit/test_contracts.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/unit/test_contracts.py?utm_source=chatgpt.com)：

```python
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("device", "cuda"),
        ("task", "bad"),
        ("batch_sizes", [0]),
        ("backends", ["ort"]),
        ("suites", ["unknown"]),
    ],)
def test_bad_config(cfg, key, value):
    with pytest.raises(ValueError):
        validate(cfg | {key: value})
```

#### 第一，装饰器

```python
@pytest.mark.parametrize(...)
```

是给测试函数添加参数化标记的装饰器。

Pytest 收集测试函数时，会根据这个标记生成多个独立测试项。

#### 第二，字典合并

```python
cfg | {key: value}
```

是 Python 字典合并语法。

```python
cfg = {"device": "cpu", "task": "anomaly"}
key = "device"
value = "cuda"
cfg | {key: value}
# {"device": "cuda", "task": "anomaly"}
```

它创建一个新的顶层字典，原来的顶层字典不发生修改。需要注意，这是浅层合并。

#### 第三，五个测试项如何生成？

| 测试项 | key           | value         | 为什么失败              |
| --- | ------------- | ------------- | ------------------ |
| 1   | `device`      | `"cuda"`      | 当前项目只支持 CPU        |
| 2   | `task`        | `"bad"`       | 不支持该任务             |
| 3   | `batch_sizes` | `[0]`         | Batch Size 必须大于0   |
| 4   | `backends`    | `["ort"]`     | 默认 parity 套件需要两个后端 |
| 5   | `suites`      | `["unknown"]` | 未知测试套件             |

因此，一个 Python 测试函数被扩展为五个可独立执行、统计结果的测试项。

可以使用：

```bash
python -m pytest tests/unit/test_contracts.py::test_bad_config --collect-only -q
```

观察 Pytest 收集到的这些参数化测试项。

## 8. 核心实战：完整阅读 `test_invalid()`

下面将 `assert`、`raises` 和参数化测试结合起来。

真实源码 [tests/model/test_validation.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/model/test_validation.py?utm_source=chatgpt.com)：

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

### 8.1 参数从哪里来？

| 参数       | 来源                        | 实际类型           |
| -------- | ------------------------- | -------------- |
| `bench`  | `conftest.py` 定义的 Fixture | `Resources` 对象 |
| `engine` | YAML 配置动态参数化              | `str`          |
| `bad`    | `pytest.mark.parametrize` | `str`          |

默认配置：

```python
backends: [torch, ort]
```

因此产生：

$$
2\times5=10
$$

个测试项。

### 8.2 获取原始数据

```python
x = bench.x["kpi"][:1].copy()
```

`bench.x` 是之前学过的 TensorDict。

```python
bench.x["kpi"].shape  # (2785, 1, 96)
x.shape  # (1, 1, 96)
x.dtype  # float32
```

`.copy()` 创建独立数组，避免构造非法输入时污染其他测试的共享数据。

### 8.3 五种非法输入如何构造？

| 参数      | Python 操作             | Shape      | Dtype   | 错误原因     |
| ------- | --------------------- | ---------- | ------- | -------- |
| `nan`   | `x * np.nan`          | `(1,1,96)` | float32 | 包含 NaN   |
| `empty` | `x[:0]`               | `(0,1,96)` | float32 | Batch 为空 |
| `name`  | `{"other": x}`        | `(1,1,96)` | float32 | 输入名称错误   |
| `rank`  | `x[0]`                | `(1,96)`   | float32 | 缺少一个维度   |
| `dtype` | `x.astype("float64")` | `(1,1,96)` | float64 | 数据类型错误   |

需要特别区分 `x[:1]` 和 `x[0]`。

```python
x[:1].shape  # (1, 1, 96)
x[0].shape  # (1, 96)
```

切片会保留对应维度，整数索引会消除对应维度。

### 8.4 被测源码 `check()`

[backends.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/backends.py?utm_source=chatgpt.com)：

```python
def check(tensors: TensorDict, specs: dict, dims: dict) -> None:
    if tensors.keys() != specs.keys():
        raise ValueError(f"tensor names: expected {list(specs)}, got {list(tensors)}")
    for name, array in tensors.items():
        spec = specs[name]
        if not isinstance(array, np.ndarray) or array.dtype != np.dtype(spec["dtype"]):
            raise TypeError(f"{name} dtype expected {spec['dtype']}")
        shape = spec["shape"]
        if array.ndim != len(shape):
            raise ValueError(f"{name} rank")
        for dim, size in zip(shape, array.shape):
            expected = dims.setdefault(dim, size) if isinstance(dim, str) else dim
            if not size or expected not in (None, size):
                raise ValueError(f"{name} shape {array.shape} != {shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"nonfinite tensor {name}")
```

测试场景与对应检查逻辑的映射：

| 测试场景    | 触发的检查                                    | 异常         |
| ------- | ---------------------------------------- | ---------- |
| `name`  | `tensors.keys() != specs.keys()`         | ValueError |
| `dtype` | `array.dtype != np.dtype(spec["dtype"])` | TypeError  |
| `rank`  | `array.ndim != len(shape)`               | ValueError |
| `empty` | `not size`                               | ValueError |
| `nan`   | `not np.isfinite(array).all()`           | ValueError |

所以测试中使用：

```python
with pytest.raises((ValueError, TypeError)):
    ...
```

Python 元组中的两个异常类型，任意一个被捕获都能够满足这里的异常类型要求。

这里还有进一步改进空间，可以为每种非法输入指定更精确的异常类型和异常消息，以避免程序因为其他错误而意外通过测试。

### 8.5 完整调用链

```mermaid
flowchart TD
  A["Pytest 调用 test_invalid"]
  B["bench 提供 Resources"]
  C["构造非法 TensorDict"]
  D["bench.session(engine)"]
  E["Backend.infer"]
  F["check 检查输入"]
  G["输入是否合法"]
  H["run 执行模型推理"]
  I["抛出预期异常"]
  J["pytest.raises 捕获异常"]
  K["测试通过"]
  A --> B --> C --> D --> E --> F --> G
  G -->|合法| H
  G -->|非法| I --> J --> K
```

至此，你已经完整学习了一个真实模型测试用例从测试需求、参数化设计、输入构造，到调用被测模块和判定结果的全过程。

## 9. Fixture（测试夹具）

这是未来第9课的重要前置知识。

### 9.1 Fixture 为什么存在？

观察测试函数：

```python
def test_invalid(bench, engine, bad):
    ...
```

奇怪的是，我们没有手动创建 `bench` 对象，也没有直接调用 `test_invalid()`。

那么 `bench` 从何而来？

答案就是 **Fixture**。

Fixture 是 Pytest 管理测试依赖与资源的机制，可以负责：

- 准备测试数据。
- 创建数据库连接。
- 读取测试配置。
- 加载模型。
- 提供测试所需对象。
- 测试结束后清理资源。

如果没有 Fixture，每个模型测试函数可能都要重复编写配置读取、数据加载、预处理和模型初始化代码。

### 9.2 真实 Fixture：`cfg`

[conftest.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/conftest.py?utm_source=chatgpt.com)：

```python
@pytest.fixture
def cfg(pytestconfig):
    return deepcopy(pytestconfig.bench)
```

| 对象                   | 含义                             |
| -------------------- | ------------------------------ |
| `@pytest.fixture`    | 将下面的函数注册为 Fixture              |
| `cfg`                | Fixture 名称                     |
| `pytestconfig`       | Pytest 内置 Fixture，返回 Config 对象 |
| `pytestconfig.bench` | 项目保存的业务配置字典                    |
| `deepcopy()`         | 创建独立的深拷贝                       |

当 Pytest 遇到：

```python
def test_bad_config(cfg, key, value):
    ...
```

它会：

1. 发现测试函数需要名为 `cfg` 的参数。
2. 查找同名 Fixture。
3. 执行 `cfg()`。
4. 将返回的配置字典传入测试函数。

这种机制称为 **Dependency Injection（依赖注入）**。

测试函数声明自己需要什么依赖，框架负责提供依赖。

### 9.3 `return` Fixture 与 `yield` Fixture

#### return Fixture

```python
@pytest.fixture
def cfg(pytestconfig):
    return deepcopy(pytestconfig.bench)
```

返回所需资源即可。

#### yield Fixture

项目中的真实代码：

```python
@pytest.fixture(scope="session")
def pool(pytestconfig):
    resource_pool = Pool(pytestconfig.counts)
    yield resource_pool
    resource_pool.close()
```

执行可以分为三个阶段。

| 阶段          | 执行内容                        |
| ----------- | --------------------------- |
| Setup 初始化   | `resource_pool = Pool(...)` |
| Yield 提供资源  | 将资源池交给测试使用                  |
| Teardown 清理 | `resource_pool.close()`     |

Pytest 在执行到 `yield` 时取得资源对象，在对应 Fixture 作用域结束之后，继续执行 `yield` 后面的清理代码。

### 9.4 Fixture 的 Scope（作用域）

| Scope      | Fixture 的生命周期 |
| ---------- | ------------- |
| `function` | 每个测试项一次，默认作用域 |
| `class`    | 在测试类范围内复用     |
| `module`   | 在测试文件范围内复用    |
| `package`  | 在测试包范围内复用     |
| `session`  | 在整次测试会话中复用    |

例如：

```python
@pytest.fixture(scope="session")
def pool(pytestconfig):
    ...
```

整个 Pytest 会话中的测试可以共享这个 `Pool` 实例。

而：

```python
@pytest.fixture
def cfg(pytestconfig):
    ...
```

默认是 function 作用域，每个测试项会获得自己的配置副本。

### 9.5 Fixture 之间也可以存在依赖

真实源码：

```python
@pytest.fixture
def bench(cfg, pytestconfig, pool):
    with pool.use(cfg, not pytestconfig.getoption("--isolated")) as resource:
        yield resource
```

```mermaid
flowchart TD
  A["pytestconfig"]
  B["cfg"]
  C["pool"]
  D["bench"]
  E["test_invalid 等模型测试"]
  A --> B
  A & B & C --> D --> E
```

`bench` 本身也是 Fixture，并且依赖另外三个 Fixture。

Pytest 负责处理这些依赖关系，根据依赖顺序完成初始化。

这一部分涉及资源复用的重要工程设计，将在第9课深入学习。

## 10. Marker（测试标记）

Marker 用于给测试函数附加元数据。

例如：

```python
@pytest.mark.smoke
def test_data_quality(bench, record):
    ...
```

```python
@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    ...
```

项目中的 Marker：

| Marker        | 对应测试内容         |
| ------------- | -------------- |
| `smoke`       | 基础功能验证         |
| `accuracy`    | 模型准确性          |
| `parity`      | 跨后端一致性         |
| `robustness`  | 模型鲁棒性          |
| `performance` | 推理性能           |
| `regression`  | 模型版本回归         |
| `fault`       | 故障测试           |
| `full`        | 项目为模型测试添加的通用标记 |

根据 Marker 执行指定测试：

```bash
python -m pytest -m accuracy
python -m pytest -m "smoke or parity"
python -m pytest -m "not performance"
```

Marker 本身提供分类信息，Pytest 和项目自定义的测试逻辑负责根据这些信息筛选测试。

#### Fixture、Marker、Parametrize 的区别

| 概念          | 解决的问题       | 项目例子                      |
| ----------- | ----------- | ------------------------- |
| Fixture     | 测试需要什么资源？   | `bench`                   |
| Parametrize | 测试需要运行哪些参数？ | `bad=["nan","empty",...]` |
| Marker      | 测试属于什么类别？   | `smoke`                   |

同一个测试函数可以同时使用这三种机制。

## 11. tmp_path（临时目录 Fixture）

`tmp_path` 是 Pytest 内置的 Fixture，为每个测试项提供一个独立的临时目录。

假设我们要验证“模型文件不存在时，Registry 应该报错”，如果直接删除真实模型文件，会破坏项目。

因此应当在临时目录中进行测试。

### 11.1 真实源码：测试缺失文件

`tests/unit/test_contracts.py`：

```python
def test_missing(cfg, tmp_path):
    reg = Registry(cfg, tmp_path)
    with pytest.raises(FileNotFoundError):
        reg.model()
    with pytest.raises(FileNotFoundError):
        quality.baseline(tmp_path / "none.json")
```

`tmp_path` 是一个 `pathlib.Path` 对象的具体平台实现。

回顾 Registry：

```python
def __init__(self, cfg: dict, root: Path = Path("artifacts/models")):
    self.cfg = cfg
    self.root = root / cfg["model"] / cfg["version"]
    self.manifest = self.root / "manifest.json"
```

以上摘录省略了构造函数开头的模型名称和版本校验逻辑。

正常的模型根目录是：

```text
artifacts/models/conv1d/v1/
    manifest.json
    weights.pt
    model.onnx
```

测试传入 `tmp_path` 后，模型目录变成：

```text
tmp_path/conv1d/v1/
```

由于临时目录中并不存在对应文件，调用 `reg.model()` 就应该抛出 `FileNotFoundError`。

整个测试不会影响真实模型文件。

### 11.2 真实源码：验证报告生成

```python
def test_report(tmp_path):
    path = tmp_path / "results.json"
    write_report(path, [dict(status=s) for s in ("PASS", "FAIL", "SKIP", "ERROR")], {}, {}, {}, 1)
    assert read(path)["summary"]["ERROR"] == 1
```

这里人为构造了四条测试结果：

```python
[
    {"status": "PASS"},
    {"status": "FAIL"},
    {"status": "SKIP"},
    {"status": "ERROR"}]
```

调用真实 `write_report()` 生成报告，再读取文件并检查 ERROR 数量。

使用 `tmp_path` 可以避免覆盖项目正式测试报告。

## 12. Mock、patch 与 monkeypatch

### 12.1 Mock（模拟对象）是什么？

有时验证一个很小的功能，却依赖很多其他组件。

例如：

```python
def close(self) -> None:
    self.session = None
```

如果只想验证异常发生后 Backend 是否调用清理逻辑，就不一定需要加载一个真实的模型。

Mock 可以用于创建模拟依赖对象，并控制它的返回值、异常和调用行为。

### 12.2 真实源码：异常发生后的资源清理

`tests/unit/test_contracts.py`：

```python
from unittest.mock import Mock
def test_context_cleanup(cfg):
    reg = Mock(cfg=cfg)
    reg.metadata.return_value = dict(inputs={}, outputs={})
    obj = backend("torch", reg)
    with pytest.raises(RuntimeError):
        with obj:
            raise RuntimeError("inference")
    assert obj.session is None
```

#### 第一步：创建模拟 Registry

```python
reg = Mock(cfg=cfg)
```

`Mock` 来自 Python 标准库 `unittest.mock`。

该语句创建了一个模拟对象，并设置 `cfg` 属性。

```python
reg.cfg  # 返回传入的配置字典
```

#### 第二步：设置方法返回值

```python
reg.metadata.return_value = dict(inputs={}, outputs={})
```

规定调用 `reg.metadata()` 时返回：

```python
{"inputs": {}, "outputs": {}}
```

为什么需要这么做？

因为真实的 `Backend.__init__()` 会读取 Registry 元数据。

```python
def __init__(self, registry: Registry, threads: int = 1):
    self.reg = registry
    self.threads = threads
    meta = registry.metadata()
    self.inputs = meta["inputs"]
    self.outputs = meta["outputs"]
```

因此 Mock Registry 必须提供项目实际需要的元数据结构。

#### 第三步：创建真实 Backend

```python
obj = backend("torch", reg)
```

这里的 `obj` 仍然是真实 `PyTorchBackend` 对象，只是 Registry 依赖变成了 Mock。

真实 Backend 的模型加载方法：

```python
def load(self) -> None:
    torch.set_num_threads(self.threads)
    self.session = self.reg.model()
```

由于 `self.reg` 是 Mock，`self.reg.model()` 默认会返回另一个 Mock 对象，无需真正读取模型权重。

| 正常运行        | Mock 测试       |
| ----------- | ------------- |
| Backend     | Backend       |
| 真实 Registry | Mock Registry |
| 加载真实模型权重    | 返回模拟模型对象      |

#### 第四步：模拟异常并验证清理

```python
with pytest.raises(RuntimeError):
    with obj:
        raise RuntimeError("inference")
```

进入和退出 `with obj` 时，实际调用：

```python
def __enter__(self) -> Self:
    self.load()
    return self
def __exit__(self, *args) -> None:
    self.close()
```

即使代码块中发生异常，Python 仍会调用 `__exit__()`。

最终测试：

```python
assert obj.session is None
```

验证后端会话引用已经被清除。

这就是通过 Mock 隔离模型加载依赖，验证 Backend 异常路径的完整过程。

### 12.3 Mock 常用 API

以下是教学示例。

```python
from unittest.mock import Mock
reg = Mock()
# 设置返回值reg.metadata.return_value = {"model": "conv1d"}
reg.metadata()
# {"model": "conv1d"}
# 设置调用时抛出的异常reg.model.side_effect = FileNotFoundError("missing model")
# 检查 metadata 是否恰好被调用了一次reg.metadata.assert_called_once()
```

| API                             | 作用            |
| ------------------------------- | ------------- |
| `.return_value`                 | 控制方法返回值       |
| `.side_effect`                  | 控制抛出异常或执行替代行为 |
| `.call_count`                   | 获取调用次数        |
| `.assert_called_once()`         | 验证恰好调用一次      |
| `.assert_called_once_with(...)` | 验证调用次数及参数     |

### 12.4 patch（临时替换）

`patch` 也来自 Python 标准库 `unittest.mock`，用于在指定范围内临时替换某个真实对象或属性。

例如：

```python
from unittest.mock import patch
from ai_model_testbench.registry import Registry
with patch.object(Registry, "model", return_value=None):    # 这个范围内 Registry.model() 返回 None
    ...
```

退出 `with` 后，原始方法会恢复。

这是使用项目真实类构造的教学示例，本节阅读的单元测试和集成测试中没有直接使用该 `patch.object()` 写法。

使用 patch 时需要注意替换目标。一般应替换被测模块实际查找该对象的位置。

### 12.5 monkeypatch（Pytest 内置替换工具）

`monkeypatch` 是 Pytest 内置 Fixture，用于临时修改程序使用的对象、属性、环境变量和工作目录。

测试结束后，Pytest 会恢复相关修改。

真实源码 [tests/integration/test_cache.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/integration/test_cache.py?utm_source=chatgpt.com)：

```python
def test_file_change(cfg, monkeypatch, tmp_path):
    from ai_model_testbench import cache
    data = tmp_path / "data"
    monkeypatch.setattr(cache, "DATA", data)
    data.write_bytes(b"old")
    key = fingerprint(cfg)
    data.write_bytes(b"new")
    assert key != fingerprint(cfg)
```

这一测试用于验证，数据文件发生改变后，缓存键也应该发生改变。

原始文件 `cache.py` 包含：

```python
from .io_utils import DATA, digest
```

其中 `DATA` 原本指向 EON 数据文件。

现在执行：

```python
monkeypatch.setattr(cache, "DATA", data)
```

相当于临时将 `cache` 模块中的 `DATA` 替换为临时路径。

然后写入第一份内容：

```python
data.write_bytes(b"old")
key = fingerprint(cfg)
```

获得旧缓存键。

修改文件内容：

```python
data.write_bytes(b"new")
```

重新计算缓存键：

```python
assert key != fingerprint(cfg)
```

文件路径保持相同，但内容发生变化，缓存键应当发生变化。

这个测试不需要修改真实 EON 数据文件，但真实 `fingerprint()` 还会检查模型制品，因此仍需要相关模型文件存在。

### 12.6 三者的区别

| 技术            | 来源              | 主要作用               |
| ------------- | --------------- | ------------------ |
| `Mock`        | `unittest.mock` | 创建模拟对象             |
| `patch`       | `unittest.mock` | 临时替换已有对象或属性        |
| `monkeypatch` | Pytest          | 修改属性、环境变量、字典、工作目录等 |

它们共同帮助我们控制测试环境、隔离依赖、构造异常情况以及保证测试独立性。

## 13. 测试覆盖率（Test Coverage）

### 13.1 行覆盖率（Line Coverage）

衡量测试执行过程中，被执行过的可执行语句行所占比例。

$$
\text{Line Coverage} = \frac{\text{已覆盖语句行数}} {\text{应覆盖语句行数}} \times100\%
$$

注释和空行通常不属于可执行语句。

### 13.2 分支覆盖率（Branch Coverage）

考虑以下教学示例：

```python
def select_threshold(adaptive):
    threshold = 0.5
    if adaptive:
        threshold = 0.8
    return threshold
```

存在两个执行分支。

```mermaid
flowchart TD
  A["threshold = 0.5"]
  B["adaptive"]
  C["threshold = 0.8"]
  D["保持原值"]
  E["return threshold"]
  A --> B
  B -->|True| C --> E
  B -->|False| D --> E
```

仅执行：

```python
select_threshold(True)
```

函数体中的四行可执行代码全部被访问。

但是，`adaptive=False` 的分支没有被执行。

在这个简化示例中：

| 测试输入         | 函数体行覆盖率 | 判断分支覆盖率 |
| ------------ | ------- | ------- |
| 仅 True       | 100%    | 50%     |
| 仅 False      | 75%     | 50%     |
| True 和 False | 100%    | 100%    |

实际 coverage.py 根据源码可执行语句及可能的代码跳转路径进行统计。

### 13.3 项目真实覆盖率

历史验收文件 [experiments/acceptance/summary.json](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/acceptance/summary.json?utm_source=chatgpt.com)：

核心包行覆盖率

**97.82%**

核心包分支覆盖率

**93.69%**

项目的 `scripts/run_tests.py` 使用了以下参数：

```python
"--cov=ai_model_testbench","--cov-branch","--cov-report=term",
```

其中：

- `--cov=ai_model_testbench` 指定统计核心包的覆盖率。
- `--cov-branch` 启用分支覆盖率。
- `--cov-report=term` 在终端输出覆盖率报告。

脚本还会生成 HTML 和 JSON 覆盖率报告，最终通过以下代码分别计算两个指标。

```python
lines = cov["covered_lines"] / cov["num_statements"]
branches = cov["covered_branches"] / cov["num_branches"]
```

### 13.4 覆盖率的局限

即使代码行和分支覆盖率达到100%，也不能证明软件不存在缺陷。

可能的原因包括：

- 代码虽然被执行，但测试没有检查实际输出。
- 输入场景不够丰富。
- 多个条件的组合没有全部覆盖。
- 特定数据下才会发生的缺陷尚未被触发。
- 测试预期本身可能存在错误。
- AI 模型在分布外数据上的表现未知。

**代码覆盖率衡量测试对程序结构的覆盖程度，无法直接说明实际缺陷检出率或模型质量。**

## 14. AI 模型测试与传统软件测试的区别

对于普通函数：

```python
def add(a, b):
    return a + b
```

我们可以精确知道 `add(2, 3)` 应当返回5。

但是对于已经训练好的 CNN Autoencoder，输入一组新的 KPI 数据，很难预先计算出每一个正常重构值究竟应该是多少。

因此 AI 模型测试需要引入统计指标、数值容忍误差、鲁棒性验证和参考模型等机制。

| 维度    | 传统软件测试    | AI 模型测试           |
| ----- | --------- | ----------------- |
| 预期输出  | 通常明确      | 可能取决于数据和模型        |
| 正确性判定 | 精确值、状态、异常 | F1、Recall、浮点误差    |
| 测试数据  | 功能测试输入    | 代表性数据集及扰动数据       |
| 稳定性   | 功能路径稳定    | 还涉及随机性和数值误差       |
| 性能    | 响应时间、资源占用 | 推理延迟、吞吐量、内存       |
| 回归    | 已有功能正常    | 模型质量及性能不发生不可接受的退化 |
| 鲁棒性   | 异常输入处理    | 还需考虑噪声、缺失和数据漂移    |

本项目可以分成三个质量验证层次。

| 层次      | 测试内容               | 对应项目                       |
| ------- | ------------------ | -------------------------- |
| 软件工程质量  | 配置、输入检查、资源管理、异常处理  | unit、integration 测试        |
| AI 模型质量 | 数据质量、准确性、鲁棒性、模型一致性 | accuracy、robustness、parity |
| 推理系统质量  | 后端运行、延迟、内存、版本回归    | performance、regression     |

例如项目中的准确性测试：

```python
@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])
```

其中 `bench.evaluate(engine)` 返回三个结果：

```python
(metrics, outputs, predictions)
```

测试只关心 `metrics`，因此通过 `_` 忽略另外两个返回值。

接下来：

```python
record(**m)
```

将指标字典展开为关键字参数，交给 `record` Fixture 记录。

最后：

```python
quality.accuracy(m, bench.cfg["policy"])
```

使用配置中预先规定的最低 F1 和 Recall 进行判断。

```yaml
policy:
  min_f1: 0.2
  min_recall: 0.15
```

这种机制就是 Quality Gate（质量门禁）。

## 15. 项目实际测试体系

根据仓库历史验收记录，EON 主测试套件共有142个测试项通过。

**142 / 142**

历史验收通过数量

模型测试

**64项**

故障测试

**40项**

单元测试

**31项**

集成测试

**7项**

**测试函数数量与实际测试项数量是两个不同的概念。**

例如，模型测试文件中只有八个主要测试函数，但通过动态参数化生成了64个模型测试项。

这就是下一课配置驱动测试引擎需要解决的核心问题。

## 16. 独立编程练习及参考答案

### 练习一：编写滑动窗口边界测试（P0）

验证输入序列长度刚好等于窗口长度时，只生成一个窗口，并且 Dtype 为 `float32`。

**参考答案：**

```python
import numpy as np
from ai_model_testbench.eon import windows
def test_window_boundary():
    meta = dict(mean=0, std=1, training=dict(window=4))
    result = windows(np.arange(4), meta)
    assert result.shape == (1, 1, 4)
    assert result.dtype == np.float32
```

解析：长度为4的序列与长度为4的窗口恰好匹配，因此只有一个合法窗口。

### 练习二：编写参数化负向测试（P0）

验证默认 EON 配置中的 Batch Size 为 -1、0、2786 时，`validate()` 应抛出 ValueError。

**参考答案：**

```python
import pytest
from ai_model_testbench.config import validate
@pytest.mark.parametrize("batch", [-1, 0, 2786])
def test_invalid_batch_boundary(cfg, batch):
    with pytest.raises(ValueError):
        validate(cfg | {"batch_sizes": [batch]})
```

这一个测试函数会生成三个测试项。

其中2786的非法性依赖于默认窗口长度96和2880个测试数据点。

### 练习三：改进 Mock 测试（P1）

原有 `test_context_cleanup()` 可以进一步加强。

要求验证：

- 模型加载方法被调用一次。
- 成功进入上下文后，会话已经存在。
- 预期捕获的异常来自我们主动构造的推理异常。
- 异常发生后，会话引用被清理。

**参考答案：**

```python
from unittest.mock import Mock
import pytest
from ai_model_testbench.backends import backend
def test_context_cleanup_strict(cfg):
    reg = Mock(cfg=cfg)
    reg.metadata.return_value = dict(inputs={}, outputs={})
    obj = backend("torch", reg)
    with pytest.raises(RuntimeError, match="inference"):
        with obj:
            assert obj.session is reg.model.return_value
            raise RuntimeError("inference")
    assert obj.session is None
    reg.model.assert_called_once()
```

新增了异常消息、会话状态及调用次数验证，使测试能够更加准确地判断预期的异常路径是否发生。

以上三个练习属于基于现有源码提出的新增测试建议，尚未写入仓库或实际运行。

## 17. 核心问题与参考答案

#### Q1：为什么需要单元测试与集成测试？

单元测试能够快速验证单个功能是否正确，并帮助缩小故障定位范围。集成测试则验证多个组件连接后的行为，包括接口兼容性、数据传递和资源生命周期。

即使所有单元测试都通过，仍然可能出现组件连接错误，因此需要不同层次的测试共同保障系统质量。

#### Q2：为什么 `pytest.raises()` 捕获到异常后，测试还能通过？

因为该测试预期软件在非法输入或异常场景下主动抛出指定异常。符合预期的异常行为意味着该测试通过。

如果程序没有抛出异常，或者抛出了不符合要求的异常，测试就会失败。

#### Q3：Fixture 是什么？项目为什么使用它？

Fixture 是 Pytest 提供的测试依赖与资源管理机制。

通过 Fixture，可以统一管理数据加载、配置读取、模型初始化与资源清理，避免在测试函数中重复编写准备代码，也为后续资源复用和测试隔离提供基础。

#### Q4：Parametrize 与 Fixture 有什么区别？

Parametrize 将一个测试函数扩展为多个不同参数组合的测试项。

Fixture 负责为测试提供所需的依赖对象和资源。

例如，`test_invalid()` 通过参数化生成不同后端和非法输入的组合，同时通过 `bench` Fixture 获得模型推理所需的 `Resources` 对象。

#### Q5：为什么需要 Mock？

Mock 可以隔离真实外部依赖、控制依赖返回结果、模拟故障，以及检查某些方法是否按预期被调用。

例如测试 Backend 的异常清理行为时，可以通过 Mock Registry 避免加载真实模型，从而降低执行成本。

#### Q6：为什么100%的行覆盖率不能保证软件没有缺陷？

因为行覆盖率只能说明某些代码被执行过。它无法验证测试断言是否充分、输入场景是否丰富、条件组合是否完整，也不能保证测试预期正确。

因此需要结合分支覆盖率、边界值测试、故障注入以及实际业务质量指标。

#### Q7：为什么跨后端预测一致率100%，不能说明模型准确率100%？

跨后端一致率衡量 PyTorch 和 ONNX Runtime 的预测结果是否一致。

模型准确率则衡量预测与真实标签之间的符合程度。

两个后端完全可能同时作出相同的错误预测，所以两项指标具有不同的验证目标。

## 18. 本节总结与速记

### 18.1 核心知识表

| 技术              | 一句话理解           |
| --------------- | --------------- |
| 软件测试            | 执行系统并验证是否符合预期要求 |
| 单元测试            | 验证较小的功能单元       |
| 集成测试            | 验证多个组件之间的协作     |
| 端到端测试           | 验证完整业务流程        |
| 冒烟测试            | 快速检查关键功能        |
| 回归测试            | 验证修改后的系统质量      |
| 黑盒测试            | 根据外部行为和接口设计测试   |
| 白盒测试            | 根据内部代码结构设计测试    |
| 等价类             | 将相似输入划分类别后选取代表  |
| 边界值             | 重点测试合法范围边界附近的输入 |
| `assert`        | 验证条件是否成立        |
| `pytest.raises` | 验证是否抛出预期异常      |
| `parametrize`   | 生成多个参数化测试项      |
| Fixture         | 准备并管理测试资源       |
| Marker          | 对测试进行标记与分类      |
| `tmp_path`      | 创建隔离的临时测试目录     |
| Mock            | 模拟测试依赖          |
| patch           | 临时替换已有对象        |
| monkeypatch     | 临时修改测试运行环境      |
| 行覆盖率            | 可执行语句行的覆盖程度     |
| 分支覆盖率           | 不同执行分支的覆盖程度     |

### 18.2 必须熟练掌握的三个代码模式

**验证返回结果**

```python
def test_result():
    result = windows(x, meta)
    assert result.shape == expected_shape
```

**验证异常行为**

```python
def test_exception():
    with pytest.raises(ValueError):
        validate(invalid_config)
```

**参数化测试**

```python
@pytest.mark.parametrize("value", [0, -1, 2786])
def test_invalid_batch(cfg, value):
    with pytest.raises(ValueError):
        validate(cfg | {"batch_sizes": [value]})
```

### 18.3 整个测试平台的核心逻辑

```mermaid
flowchart TD
  A["测试需求"]
  B["编写测试用例"]
  C["参数化生成测试矩阵"]
  D["Fixture 准备测试资源"]
  E["Pytest 执行测试"]
  F["断言与质量判定"]
  G["汇总测试报告"]
  A --> B --> C --> D --> E --> F --> G
```

本节已完成最必要的软件测试与 Pytest 基础知识。所有仓库实验数字均采用历史验收记录，本次没有重新执行完整测试套件。

**下一节，第8课：配置驱动的 Pytest Test Engine（90分钟）。**

我们将从 `scripts/run_tests.py` 出发，结合 `configs/eon.yaml`、`config.py`、`conftest.py`，详细追踪 Pytest 的收集、Hook、动态参数化、执行以及报告生成过程。这一课将真正进入整个自动化测试平台的核心架构。
