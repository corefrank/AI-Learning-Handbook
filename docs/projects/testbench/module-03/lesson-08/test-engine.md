---
title: 模块三 · 第8课｜配置驱动的 Pytest Test Engine
label: 配置驱动的 Pytest Test Engine
order: 1
---
# 模块三 · 第8课｜配置驱动的 Pytest Test Engine

**预计学习时间为 90 分钟。**

上一节课已经学习了软件测试理论，以及 Pytest 的 `assert`、`raises`、`parametrize`、Fixture、Marker 等基础知识。

这一节课将这些知识整合起来，理解整个 AI Model TestBench 自动化测试平台是怎样运行的。

本节已实际重新读取以下源码：

| 核心源码                                                                                                                                  | 主要职责           |
| ------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| [scripts/run_tests.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_tests.py?utm_source=chatgpt.com)         | 启动测试进程         |
| [configs/eon.yaml](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/eon.yaml?utm_source=chatgpt.com)                 | 定义测试需求与参数      |
| [config.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/config.py?utm_source=chatgpt.com)        | 加载并校验配置        |
| [conftest.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/conftest.py?utm_source=chatgpt.com)                           | 扩展 Pytest 测试框架 |
| [test_validation.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/model/test_validation.py?utm_source=chatgpt.com) | 实现模型测试用例       |
| [report.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/report.py?utm_source=chatgpt.com)        | 生成结构化测试报告      |

## 一、学习目标与优先级

| 优先级   | 学习内容                  | 时间     |
| ----- | --------------------- | ------ |
| 🔴 P0 | Test Engine 架构与完整生命周期 | 10 min |
| 🔴 P0 | 测试入口与 YAML 配置驱动       | 15 min |
| 🔴 P0 | Hook、动态参数化、测试矩阵       | 30 min |
| 🔴 P0 | 测试结果收集与报告生成           | 20 min |
| 🔴 P0 | 完整调用链与独立编程练习          | 15 min |
| ⚪ P2  | Pluggy 内部源码及插件开发      | 暂缓     |

本节最重要的目标是理解：

**为什么仓库中只有八个主要模型测试函数，却能够自动生成64个模型测试项，并自动完成测试、结果统计和报告生成？**

## 二、什么是 Test Engine？

### 2.1 普通测试脚本存在什么问题？

假设我们想测试两个推理后端。

- PyTorch
- ONNX Runtime

每个后端又需要测试不同的 Batch Size 和线程数。

最直接的实现方式是编写循环。

以下是基于项目场景构造的教学示例。

```python
for engine in ["torch", "ort"]:
    for batch in [1, 32]:
        for threads in [1, 2]:
            run_test(engine, batch, threads)
```

这段代码确实可以执行八次测试，但我们还需要自行解决很多工程问题。

- 某一项测试失败后，如何继续其他测试？
- 如何区分每一项测试？
- 如何只运行其中某一项测试？
- 如何自动准备和清理模型资源？
- 如何记录每项测试的执行时间？
- 如何统计测试通过率？
- 如何保存失败现场？
- 如何生成测试报告？

随着测试数量增加，这些公共功能会变得越来越复杂。

### 2.2 Test Engine（测试引擎）

测试引擎负责组织、调度、执行测试并收集结果。

在本项目中，Pytest 提供通用的测试执行能力，项目通过 `conftest.py`、YAML 配置和报告模块扩展 Pytest，使其能够完成 AI 模型测试。

| 组成部分   | 对应文件或技术                | 职责              |
| ------ | ---------------------- | --------------- |
| 测试入口   | `scripts/run_tests.py` | 启动测试            |
| 测试配置   | `configs/eon.yaml`     | 定义测试范围与要求       |
| 配置校验   | `config.py`            | 检查配置合法性         |
| 测试执行引擎 | Pytest                 | 收集、调度及执行测试      |
| 框架扩展   | `conftest.py`          | 动态参数化、资源管理、结果收集 |
| 测试用例   | `tests/`               | 定义具体的测试逻辑       |
| 被测系统   | Backend、Task Adapter 等 | 提供数据处理与模型推理     |
| 测试报告   | `report.py`            | 记录和输出测试结果       |

### 2.3 项目的完整架构

```mermaid
flowchart TD
  A["run_tests.py 启动测试"]
  B["Pytest"]
  C["configs/eon.yaml 测试配置"]
  D["conftest.py"]
  E["生成测试矩阵"]
  F["Fixture 准备资源"]
  G["tests/ 执行测试用例"]
  H["Backend 与 Task Adapter"]
  I["返回推理与评估结果"]
  J["断言与质量门禁"]
  K["收集测试结果"]
  L["生成测试报告"]
  A --> B --> D
  C --> D --> E --> F --> G --> H --> I --> J --> K --> L
```

记住这张架构图，下面的课程内容就是沿着这条链路逐步展开。

## 三、第一步：从 `scripts/run_tests.py` 启动测试

### 3.1 整个项目的测试入口

例如执行：

```bash
python scripts/run_tests.py --prepare --out reports
```

Python 首先运行 `scripts/run_tests.py`。

源码首先导入以下模块：

```python
from pathlib import Path
import argparse
import subprocess
import sys
from ai_model_testbench.config import load_config
from ai_model_testbench.io_utils import dump, read
```

| 模块             | 来源         | 用途                 |
| -------------- | ---------- | ------------------ |
| `pathlib.Path` | Python 标准库 | 管理文件与目录路径          |
| `argparse`     | Python 标准库 | 解析命令行参数            |
| `subprocess`   | Python 标准库 | 启动其他程序或子进程         |
| `sys`          | Python 标准库 | 获取当前 Python 解释器等信息 |
| `load_config`  | 项目自定义函数    | 加载并校验 YAML         |
| `dump`         | 项目自定义函数    | 写入 JSON 文件         |
| `read`         | 项目自定义函数    | 读取 JSON 文件         |

### 3.2 为什么需要 `subprocess`？

真实源码：

```python
def run(*args: str) -> None:
    print("python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)
```

这是一个统一的 Python 子进程启动函数。

假设调用：

```python
run("scripts/train_autoencoder.py")
```

函数内部的 `args` 为：

```python
("scripts/train_autoencoder.py",)
```

其中 `*args` 表示接收任意数量的位置参数，并将它们保存为元组。

```python
[sys.executable, *args]
```

将元组中的元素展开到列表中。

假设当前 Python 解释器位于虚拟环境：

```python
[
    "/project/.venv/bin/python",
    "scripts/train_autoencoder.py"]
```

最终相当于执行：

```bash
python scripts/train_autoencoder.py
```

使用 `sys.executable` 可以保证子进程使用与当前进程相同的 Python 解释器，减少虚拟环境、依赖版本不一致的问题。

此外：

```python
subprocess.run(..., check=True)
```

会等待子进程执行结束。如果返回非零退出码，则抛出 `subprocess.CalledProcessError`。

`subprocess.run()` 正常情况下会返回一个 `CompletedProcess` 对象，包含执行参数、退出码等信息。项目这里没有使用返回值，主要依靠 `check=True` 来判断子进程是否成功。

### 3.3 解析命令行参数

真实源码：

```python
parser = argparse.ArgumentParser()
parser.add_argument(
    "--prepare",
    action="store_true",
    help="Create missing data/model/baseline for a fresh checkout",)
parser.add_argument("--out", type=Path, default=Path("reports"))
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
```

这个脚本支持三个参数。

| 参数          | 类型   | 默认值       | 含义          |
| ----------- | ---- | --------- | ----------- |
| `--prepare` | bool | False     | 准备所需数据和模型制品 |
| `--out`     | Path | `reports` | 测试报告输出目录    |
| `--smoke`   | bool | False     | 是否只执行冒烟测试   |

例如运行：

```bash
python scripts/run_tests.py --prepare --out reports/demo
```

`parse_args()` 返回一个 `argparse.Namespace` 对象，其内容相当于：

```python
Namespace(prepare=True, out=Path("reports/demo"), smoke=False)
```

后续便可以通过：

```python
args.prepareargs.outargs.smoke
```

访问相应的值。

`action="store_true"` 表示命令行出现该选项时设为 `True`，否则默认为 `False`。

### 3.4 准备模型与数据

真实源码：

```python
cfg = load_config(Path("configs/eon.yaml"))
if args.prepare:
    run("scripts/download_data.py")
    manifest = Path("artifacts/models") / cfg["model"] / cfg["version"] / "manifest.json"
    if not manifest.exists():
        run("scripts/train_autoencoder.py")
    if "ort" not in read(manifest)["files"]:
        run("scripts/export_models.py")
    if not Path(cfg["baseline"]).exists():
        run("scripts/freeze_baseline.py")
```

这里主要复用了模块一、模块二已经学习过的知识。

每次指定 `--prepare` 时，先调用数据准备脚本，再根据 Manifest 和 Baseline 的存在情况决定是否进行模型训练、ONNX 导出或 Baseline 冻结。

需要注意，文件存在性检查只能判断相应制品是否存在。制品的内容完整性、配置匹配和 SHA256 校验由项目其他机制处理。

### 3.5 构造 Pytest 启动命令

真实源码：

```python
target = args.outtarget.mkdir(parents=True, exist_ok=True)
options = [
    "-m",
    "pytest",
    "-q",
    "--config",
    "configs/eon.yaml",
    "--results",
    str(target / "results.json"),
    f"--html={target / 'eon.html'}",
    "--self-contained-html",
    f"--junitxml={target / 'eon.xml'}",]
```

这里的 `options` 是一个 `list[str]`，保存即将传递给 Python 子进程的命令行参数。

如果使用：

```bash
python scripts/run_tests.py --out reports/demo
```

则这部分参数对应的命令为：

```bash
python -m pytest -q \
  --config configs/eon.yaml \
  --results reports/demo/results.json \
  --html=reports/demo/eon.html \
  --self-contained-html \
  --junitxml=reports/demo/eon.xml
```

各参数含义如下。

| 参数                      | 用途                     |
| ----------------------- | ---------------------- |
| `python -m pytest`      | 使用 Python 运行 Pytest 模块 |
| `-q`                    | 减少终端输出                 |
| `--config`              | 项目自定义的测试配置路径           |
| `--results`             | 项目自定义的 JSON 报告路径       |
| `--html`                | pytest-html 插件的报告路径    |
| `--self-contained-html` | 生成自包含 HTML 报告          |
| `--junitxml`            | 生成 JUnit XML 报告        |

#### 两种 `-m` 的区别

后面还有这样的命令：

```bash
python -m pytest -m smoke
```

这里存在两个 `-m`：

| 位置                 | 含义                          |
| ------------------ | --------------------------- |
| `python -m pytest` | Python 将 pytest 作为模块运行      |
| `pytest -m smoke`  | Pytest 根据 smoke Marker 筛选测试 |

虽然写法相同，但属于不同程序的命令行选项。

### 3.6 冒烟测试与完整测试

```python
if args.smoke:
    options += ["-m", "smoke"]
else:
    options += [
        "--cov=ai_model_testbench",
        "--cov-branch",
        f"--cov-report=html:{target / 'coverage'}",
        f"--cov-report=json:{target / 'coverage.json'}",
        "--cov-report=term",
    ]
```

当 `--smoke` 被启用时，脚本会附加 Marker 筛选条件。

否则，会执行默认完整测试范围并收集代码覆盖率。

最后：

```python
dump(target / "command.json", ["python", *options])
run(*options)
```

第一行保存测试启动命令，便于追溯。第二行通过 `subprocess.run()` 启动真正的 Pytest 进程。

这里需要明确两个进程的关系。

```mermaid
flowchart TD
  A["run_tests.py"]
  B["解析参数和准备制品"]
  C["subprocess.run"]
  D["Pytest 子进程"]
  E["收集和执行测试"]
  F["写入报告"]
  G["测试报告"]
  H["返回退出状态"]
  I["读取结果并生成汇总"]
  A --> B --> C --> D --> E --> F --> G --> H --> I
```

`run_tests.py` **负责启动和组织测试。Pytest 子进程负责实际执行测试。**

## 四、第二步：YAML 配置驱动

### 4.1 为什么需要配置文件？

假设所有测试参数都直接写在 Python 测试函数内部：

```python
engines = ["torch", "ort"]
batch_sizes = [1, 32]
threads = [1, 2]
```

如果未来需要修改 Batch Size、增加测试线程数或调整模型质量阈值，就需要修改 Python 代码。

配置驱动（Configuration-driven）设计将可变的测试参数保存在独立配置文件中，使测试逻辑和测试参数能够分别管理。

### 4.2 项目真实的 YAML 配置

[configs/eon.yaml](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/eon.yaml?utm_source=chatgpt.com) 中，与本节直接相关的内容如下。

```yaml
task: anomaly
dataset: EON1-Cell-U
model: conv1d
version: v1
device: cpu

backends: [torch, ort]
batch_sizes: [1, 32]
suites: [smoke, accuracy, parity, robustness, performance, regression]

baseline: artifacts/baselines/v1.json

policy:
  min_f1: 0.2
  min_recall: 0.15
  max_abs: 0.00001
  atol: 0.00001
  rtol: 0.0001
  min_agreement: 0.999
  max_rss_mb: 1536

benchmark:
  threads: [1, 2]
  warmup: 20
  iterations: 150
  repeats: 3

perturbations:
  missing: [0, 0.01, 0.05, 0.1, 0.2, 0.3]
  block: [4, 24, 96]
  noise: [0.05, 0.2, 0.5]
  drift: [0.25, 1.0]
  extreme: [5, 10]
  length: [0.5, 0.75]
```

这里是源码摘录，省略了 `training` 配置及部分回归门禁字段。实际使用时必须保留完整 YAML，因为配置校验器会检查字段是否齐全。

### 4.3 YAML 中的内容如何对应测试需求？

| 测试需求          | YAML 配置                  |
| ------------- | ------------------------ |
| 验证两个推理后端      | `backends: [torch, ort]` |
| 验证不同批量输入      | `batch_sizes: [1, 32]`   |
| 测量单线程和双线程性能   | `threads: [1, 2]`        |
| 检查模型 F1 是否达标  | `min_f1: 0.2`            |
| 验证跨后端预测一致率    | `min_agreement: 0.999`   |
| 测试不同程度的随机数据缺失 | `missing: [...]`         |
| 重复执行性能实验      | `repeats: 3`             |

因此 YAML 实际上承载了部分测试计划。

测试工程师负责确定需要测试哪些条件、执行哪些测试套件，以及采用什么质量标准。测试框架负责将这些要求转化为实际测试任务。

### 4.4 YAML 如何变成 Python 对象？

真实源码 `config.py`：

```python
def load_config(path: Path) -> dict:
    return validate(yaml.safe_load(path.read_text(encoding="utf8")))
```

将其拆开理解，相当于：

```python
raw = path.read_text(encoding="utf8")
config = yaml.safe_load(raw)
return validate(config)
```

这是等价的教学拆解。

| 函数                 | 输入       | 输出            |
| ------------------ | -------- | ------------- |
| `Path.read_text()` | 文件路径对象   | 文件内容字符串       |
| `yaml.safe_load()` | YAML 字符串 | 对应的 Python 对象 |
| `validate()`       | 配置字典     | 校验通过的配置字典     |

其中 `yaml.safe_load()` 来自第三方库 PyYAML，可以将 YAML 映射转换为 Python 字典、YAML 序列转换为列表等常见对象。

例如：

```yaml
backends: [torch, ort]
batch_sizes: [1, 32]
benchmark:
  threads: [1, 2]
  repeats: 3
```

解析后相当于：

```python
{
    "backends": ["torch", "ort"],
    "batch_sizes": [1, 32],
    "benchmark": {
        "threads": [1, 2],
        "repeats": 3
    }}
```

之后即可使用普通 Python 字典操作访问配置内容。

```python
c["backends"]               # ["torch", "ort"]
c["batch_sizes"]            # [1, 32]
c["benchmark"]["threads"]   # [1, 2]
```

## 五、第三步：配置校验 `validate()`

### 5.1 为什么需要配置校验？

假设有人把 YAML 配置改为：

```yaml
backends: [tensorflow]
batch_sizes: [0]
```

YAML 语法本身完全合法。

但当前项目没有实现 TensorFlow Backend，Batch Size 为0也无法执行正常模型推理。

因此，读取 YAML 成功只代表配置能够被解析。还需要验证其内容是否符合项目支持的能力。

### 5.2 真实源码中的校验规则

`config.py` 中的 `validate()` 首先校验顶层字段：

```python
if not isinstance(c, dict) or set(c) != {
    "task", "dataset", "model", "version", "device",
    "backends", "suites", "batch_sizes", "training",
    "perturbations", "policy", "benchmark", "baseline",}:
    raise ValueError("invalid configuration keys")
```

这里对原有字段列表的排版进行了压缩，逻辑保持不变。

`set(c)` 会取得字典的所有键并转换为集合。

例如：

```python
c = {"task": "anomaly", "device": "cpu"}
set(c)
# {"task", "device"}
```

如果配置缺少键或包含不允许的额外键，就会失败。

接下来检查测试后端与测试套件：

```python
for key, valid in (("backends", {"torch", "ort"}), ("suites", SUITES)):
    vals = c[key]
    if (
        not isinstance(vals, list)
        or not vals
        or len(set(vals)) != len(vals)
        or not set(vals) <= valid
    ):
        raise ValueError(f"invalid {key}")
```

这里有几个重要的 Python 语法。

```python
not vals
```

如果列表为空，会得到 `True`。

```python
len(set(vals)) != len(vals)
```

用于判断列表是否包含重复值。

例如：

```python
vals = ["torch", "torch"]
len(vals)       # 2
len(set(vals))  # 1
```

```python
set(vals) <= valid
```

这里的 `<=` 是集合的子集判断。

```python
{"torch"} <= {"torch", "ort"}        # True
{"tensorflow"} <= {"torch", "ort"}   # False
```

因此该函数可以禁止非法后端、空列表和重复配置。

另外还有一个业务相关的检查：

```python
if "parity" in c["suites"] and len(c["backends"]) != 2:
    raise ValueError("parity requires torch and ort")
```

由于 parity 测试需要比较两个后端，因此只配置一个后端时不能启用 parity 套件。

### 5.3 配置校验的完整职责

| 校验类别  | 实际检查内容                    |
| ----- | ------------------------- |
| 配置结构  | 是否包含正确字段                  |
| 任务与设备 | 当前是否支持该模型、数据集和设备          |
| 后端与套件 | 是否合法、非空、无重复               |
| 质量策略  | 阈值是否有限、范围是否合理             |
| 测试次数  | Batch Size、线程数、迭代次数是否为正整数 |
| 训练参数  | Window、学习率、KPI 等是否合法      |
| 数据扰动  | 扰动类型和程度是否满足约束             |

这样的设计属于 Fail Fast（快速失败）。

在测试启动阶段尽早发现无效配置，可以避免先加载模型、占用资源后，才发现测试任务本身无法执行。

## 六、第四步：`conftest.py` 与 Hook

这是本节最重要的基础概念。

### 6.1 `conftest.py` 是什么？

`conftest.py` 是 Pytest 识别的特殊 Python 文件。

Pytest 会根据测试目录范围自动加载其中定义的 Fixture 和 Hook 实现。

例如，项目根目录下的 `conftest.py` 提供：

```python
def pytest_addoption(parser):
    ...
def pytest_configure(config):
    ...
def pytest_generate_tests(metafunc):
    ...
@pytest.fixture
def cfg(pytestconfig):
    ...
```

测试文件不需要手动编写：

```python
from conftest import cfg
```

Pytest 会负责发现这些扩展功能。

### 6.2 Hook（钩子函数）是什么？

Hook 是框架预先定义的扩展接口。框架会在特定运行阶段主动调用相应的 Hook 实现，从而允许开发者添加自定义功能。

例如，Pytest 完成测试收集后，可以调用：

```python
def pytest_collection_modifyitems(config, items):
    ...
```

项目便能够在这个阶段修改测试项、添加 Marker 或进行筛选。

Pytest 的插件系统通过标准 Hook 规范确定调用时机和参数，项目只需按照规范实现对应函数。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytest.org\&sz=32)

pytest documentation

#### 普通函数与 Hook 调用方式

普通函数：

```python
def load_config(path):
    ...
cfg = load_config(path)
```

开发者主动调用函数。

Hook：

```python
def pytest_configure(config):
    ...
```

开发者实现函数，由 Pytest 在初始化阶段主动调用。

这种设计与 **Inversion of Control（控制反转）** 有关。

框架负责控制整体运行流程，开发者在框架提供的扩展点加入自己的业务逻辑。

### 6.3 六个核心 Hook

| Hook                            | 调用时机          | 项目职责            |
| ------------------------------- | ------------- | --------------- |
| `pytest_addoption`              | 解析命令行前的选项注册阶段 | 扩展命令行参数         |
| `pytest_configure`              | 配置初始化阶段       | 加载 YAML、初始化运行状态 |
| `pytest_generate_tests`         | 每个测试函数的收集阶段   | 动态生成参数组合        |
| `pytest_collection_modifyitems` | 测试项收集完成后      | 添加标记、禁用套件       |
| `pytest_runtest_makereport`     | 各测试阶段生成结果时    | 收集测试结果与失败信息     |
| `pytest_sessionfinish`          | 整个测试会话结束后     | 写入结构化报告         |

### 6.4 Hook 与 Fixture 的区别

| 机制      | 作用范围                 | 用途         |
| ------- | -------------------- | ---------- |
| Hook    | Pytest 的运行事件与生命周期    | 扩展框架行为     |
| Fixture | 某个测试项或其他 Fixture 的依赖 | 准备、提供和清理资源 |

例如，`pytest_configure` 负责在测试开始前加载业务配置。

`cfg` Fixture 负责将该配置提供给具体测试函数。

二者相互协作，但属于不同的框架机制。

## 七、Hook 1：`pytest_addoption`

### 7.1 为什么 Pytest 能识别 `--config`？

前面 `run_tests.py` 构造了：

```bash
python -m pytest --config configs/eon.yaml
```

`--config` 并不是 Pytest 默认提供的通用参数。

项目通过 `pytest_addoption()` 注册了这个选项。

真实源码：

```python
def pytest_addoption(parser):
    parser.addoption("--isolated", action="store_true")
    parser.addoption("--failure-dir", default="reports/failures")
    parser.addoption("--config", default="configs/eon.yaml")
    parser.addoption("--results", default="reports/results.json")
    parser.addoption(
        "--timing-gate", action="store_true",
        help="Enable local relative latency checks"
    )
```

### 7.2 `parser` 是什么对象？

`parser` 是 Pytest 提供的命令行选项解析器，具有 `addoption()` 等方法。

上一节学习的 `argparse.ArgumentParser` 使用：

```python
parser.add_argument(...)
```

而这里的 Pytest Parser 使用：

```python
parser.addoption(...)
```

它们解决相似的命令行选项注册问题，但属于不同的 API。

### 7.3 自定义参数的实际用途

| 参数              | 默认值                    | 用途           |
| --------------- | ---------------------- | ------------ |
| `--config`      | `configs/eon.yaml`     | 指定测试配置       |
| `--isolated`    | False                  | 禁用跨测试资源复用    |
| `--failure-dir` | `reports/failures`     | 指定失败现场保存目录   |
| `--results`     | `reports/results.json` | 指定 JSON 报告文件 |
| `--timing-gate` | False                  | 启用相对延迟回归检查   |

例如：

```bash
python -m pytest --isolated --config configs/eon.yaml
```

Pytest 通过这个 Hook 获得自定义参数定义，然后解析用户输入的具体值。

需要注意，`run_tests.py` 自身只注册了 `--prepare`、`--out` 和 `--smoke`。如果希望直接使用 `--isolated` 或指定其他配置，需要通过 Pytest 命令启动，或者额外扩展外层脚本。

## 八、Hook 2：`pytest_configure`

### 8.1 Config 是什么？

`config` 是 Pytest 提供的 `pytest.Config` 对象。

它保存本次 Pytest 会话中的命令行选项、配置设置以及其他运行信息。

例如：

```python
config.getoption("--config")
```

可以获取用户实际指定的 YAML 文件路径。

假设运行：

```bash
python -m pytest --config configs/eon.yaml
```

返回：

```python
"configs/eon.yaml"
```

### 8.2 真实源码

以下针对 EON 路线进行简化摘录。真实函数还包含 YOLOX detection 配置的专门检查。

```python
def pytest_configure(config):
    config.started = perf_counter()
    path = Path(config.getoption("--config"))    # 此处省略视觉 detection 配置分支
    config.bench = load_config(path)
    config.checksum = digest(path.read_bytes())
    config.rows = {}
    config.counts = Counter()
    config.machine = environment()
```

这是把 Pytest 扩展成项目专用测试平台的重要一步。

### 8.3 逐行理解

#### ① 记录测试开始时间

```python
config.started = perf_counter()
```

`perf_counter()` 来自 Python 标准库 `time`，返回用于测量经过时间的高精度计时值。

结束时：

```python
perf_counter() - config.started
```

就可以得到从初始化开始经过的秒数。

#### ② 获取配置文件路径

```python
path = Path(config.getoption("--config"))
```

假设默认配置：

```python
path = Path("configs/eon.yaml")
```

#### ③ 加载业务测试配置

```python
config.bench = load_config(path)
```

这里的 `bench` 是项目自行添加到 Config 对象的属性。

因此：

```python
config.bench["backends"]
# ["torch", "ort"]
```

需要特别注意命名：

| 表达式            | 对象类型             |
| -------------- | ---------------- |
| `config`       | Pytest Config 对象 |
| `config.bench` | YAML 解析后的业务配置字典  |
| 测试函数中的 `bench` | `Resources` 资源对象 |

两处 `bench` 名称相同，但代表的对象不同。

#### ④ 记录配置文件哈希

```python
config.checksum = digest(path.read_bytes())
```

`path.read_bytes()` 返回文件的原始二进制内容。

真实 `digest()` 函数：

```python
def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
```

因此 `checksum` 是一个 SHA256 十六进制字符串，用于记录本次测试使用的具体配置文件内容。

#### ⑤ 初始化测试结果与计数器

```python
config.rows = {}
config.counts = Counter()
```

`rows` 用于保存每一个测试项的结果。

最终数据结构类似：

```python
{
    "test_id_1": {"status": "PASS", "seconds": 0.12, ...},
    "test_id_2": {"status": "FAIL", "seconds": 0.08, ...}}
```

`Counter` 来自 Python 标准库 `collections`，是一种用于计数的字典子类。

例如：

```python
counts = Counter()
counts["model_loads"] += 1
counts["model_loads"] += 1
counts["model_loads"]
# 2
```

项目用它记录模型加载次数、数据加载次数等资源使用情况。

#### ⑥ 记录执行环境

```python
config.machine = environment()
```

返回包含如下信息的字典：

- 操作系统及 CPU。
- Python 版本。
- PyTorch 版本。
- ONNX Runtime 版本。
- Git Commit。
- 推理设备及精度。

这样即使将来测试结果发生变化，也可以分析软件版本和执行环境是否发生了变化。

## 九、Hook 3：`pytest_generate_tests` 动态生成测试矩阵

**这是整个测试引擎中最需要掌握的代码。**

### 9.1 什么是动态参数化？

上一节学习了静态参数化：

```python
@pytest.mark.parametrize("engine", ["torch", "ort"])
def test_model(engine):
    ...
```

它将参数直接写在测试代码中。

本项目还需要根据外部 YAML 配置生成测试项，因此使用动态参数化机制：

```python
def pytest_generate_tests(metafunc):
    ...
```

Pytest 提供这个 Hook，允许开发者在测试收集阶段读取测试函数需要的参数，并通过 `metafunc.parametrize()` 生成实际测试项。

### 9.2 真实源码

```python
def pytest_generate_tests(metafunc):
    c = metafunc.config.bench
    names = metafunc.fixturenames
    if "engine" in names:
        metafunc.parametrize("engine", c["backends"])
    if "batch" in names:
        metafunc.parametrize("batch", c["batch_sizes"])
    if "threads" in names:
        metafunc.parametrize("threads", c["benchmark"]["threads"])
    if "change" in names:
        cases = [(k, v) for k, levels in c["perturbations"].items() for v in levels]
        metafunc.parametrize("change", cases, ids=[f"{k}-{v}" for k, v in cases])
    if "pair" in names:
        metafunc.parametrize("pair", [("torch", "ort")], ids=["torch-to-ort"])
```

整段代码理解之后，你就能解释这个项目为什么能够生成64个模型测试项。

### 9.3 `metafunc` 是什么？

`metafunc` 是 Pytest 提供的 `pytest.Metafunc` 对象。

它用于描述当前正在收集的测试函数及其参数化信息。

| 属性或方法                    | 含义                      |
| ------------------------ | ----------------------- |
| `metafunc.function`      | 当前正在收集的 Python 测试函数     |
| `metafunc.config`        | 本次 Pytest 会话的 Config 对象 |
| `metafunc.fixturenames`  | 测试所需的参数及 Fixture 依赖名称   |
| `metafunc.parametrize()` | 为指定参数生成多个测试值            |

`fixturenames` 除了直接出现在测试函数签名中的名称，还可能包含间接 Fixture 依赖。

### 9.4 以 `test_contract()` 为例

真实测试函数：

```python
@pytest.mark.smoke
def test_contract(bench, engine, batch, record):
    s = bench.session(engine)
    x = {k: v[:batch] for k, v in bench.x.items()}
    out = s.infer(x)
    ...
```

此处省略后续输出一致性断言，本节重点关注测试参数的来源。

Pytest 收集到这个测试函数时，发现它需要：

```python
benchenginebatchrecord
```

因此 `pytest_generate_tests()` 会检查到 `engine` 与 `batch`。

第一次：

```python
metafunc.parametrize("engine", c["backends"])
```

相当于：

```python
metafunc.parametrize("engine", ["torch", "ort"])
```

第二次：

```python
metafunc.parametrize("batch", c["batch_sizes"])
```

相当于：

```python
metafunc.parametrize("batch", [1, 32])
```

对不同参数名称连续进行参数化时，Pytest 会组合此前生成的参数值，形成新的测试项。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytest.org\&sz=32)

pytest documentation

最终产生：

| 测试项 | engine | batch |
| --- | ------ | ----- |
| 1   | torch  | 1     |
| 2   | torch  | 32    |
| 3   | ort    | 1     |
| 4   | ort    | 32    |

数学上，这称为 **Cartesian Product（笛卡尔积）**。

$$
N_{\text{cases}} = N_{\text{engines}}\times N_{\text{batches}} = 2\times2=4
$$

### 9.5 为什么 `bench` 和 `record` 没有参数化？

因为它们是通过 Fixture 提供的依赖对象。

| 参数       | 获取方式                     |
| -------- | ------------------------ |
| `engine` | `metafunc.parametrize()` |
| `batch`  | `metafunc.parametrize()` |
| `bench`  | Fixture                  |
| `record` | Fixture                  |

Pytest 能够同时处理动态参数化和 Fixture 依赖注入。

## 十、核心实战：性能测试如何生成八个测试项？

这是理解测试矩阵最典型的例子。

### 10.1 真实测试源码

`tests/model/test_validation.py`：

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

### 10.2 参数如何生成？

这个测试函数声明了三个需要动态参数化的参数：

```python
enginebatchthreads
```

对应 YAML：

```yaml
backends: [torch, ort]
batch_sizes: [1, 32]
benchmark:
  threads: [1, 2]
```

参数组合总数为：

$$
2\times2\times2=8
$$

| 测试项 | engine | batch | threads |
| --- | ------ | ----- | ------- |
| 1   | torch  | 1     | 1       |
| 2   | torch  | 1     | 2       |
| 3   | torch  | 32    | 1       |
| 4   | torch  | 32    | 2       |
| 5   | ort    | 1     | 1       |
| 6   | ort    | 1     | 2       |
| 7   | ort    | 32    | 1       |
| 8   | ort    | 32    | 2       |

每个组合都对应一个独立的 Pytest 测试项，具有自己的测试名称、状态和报告记录。

### 10.3 从配置到具体函数调用

以第8项为例：

```python
engine = "ort"
batch = 32
threads = 2
```

Pytest 会准备对应的 Fixture，并执行该测试项。

测试内部：

```python
runs = performance(reg, task, raw, "ort", 2, 32)
```

继续进入真实 `evaluation.py`：

```python
def performance(
    reg: Registry, task: AnomalyDetectionTask,
    raw: np.ndarray, name: str, threads: int, batch: int) -> list:
    settings = reg.cfg["benchmark"]
    return [
        measure(lambda: backend(name, reg, threads),
                task, raw[: task.w + batch - 1], settings)
        for _ in range(settings["repeats"])
    ]
```

几个需要掌握的细节：

第一，`name`、`threads`、`batch` 来自当前参数化测试项。

第二：

```python
raw[: task.w + batch - 1]
```

默认窗口长度为96，Batch Size 为32，所以原始时间序列长度为：

$$
96+32-1=127
$$

经过滑动窗口处理，恰好生成32个96点窗口。

第三：

```python
for _ in range(settings["repeats"])
```

根据 YAML：

```python
repeats: 3
```

同一测试项内部执行三次 benchmark 测量。

因此需要区别两个数量。

| 概念                     | 数量 |
| ---------------------- | -- |
| Pytest 独立性能测试项         | 8  |
| 八项性能测试内部的 benchmark 测量 | 24 |

三次重复测量发生在同一个 Pytest 测试项内部，因此不会把八项测试变成24个 Pytest 测试项。

Benchmark 的具体计时原理将在第11课学习。

## 十一、八个模型测试函数如何产生64项测试？

### 11.1 完整测试矩阵

结合 `test_validation.py`、`conftest.py` 和 `configs/eon.yaml`，可以得到以下准确的测试项数量。

| 测试函数                | 参数化维度                    | 数量      |
| ------------------- | ------------------------ | ------- |
| `test_data_quality` | 无                        | 1       |
| `test_contract`     | engine × batch           | 2×2=4   |
| `test_invalid`      | engine × bad             | 2×5=10  |
| `test_accuracy`     | engine                   | 2       |
| `test_parity`       | pair                     | 1       |
| `test_robustness`   | engine × change          | 2×18=36 |
| `test_performance`  | engine × batch × threads | 2×2×2=8 |
| `test_regression`   | engine                   | 2       |
| **合计**              |                          | **64**  |

### 11.2 `test_invalid` 如何混合静态与动态参数化？

真实代码：

```python
@pytest.mark.smoke
@pytest.mark.parametrize("bad", ["nan", "empty", "name", "rank", "dtype"])
def test_invalid(bench, engine, bad):
    ...
```

其中：

```python
@pytest.mark.parametrize("bad", [...])
```

负责生成五类非法输入。

`pytest_generate_tests()` 负责生成两个后端。

两种参数化机制可以共同作用于同一个测试函数。

$$
5\times2=10
$$

### 11.3 `test_robustness` 为什么生成36项？

首先来看真实配置：

```yaml
perturbations:
  missing: [0, 0.01, 0.05, 0.1, 0.2, 0.3]
  block: [4, 24, 96]
  noise: [0.05, 0.2, 0.5]
  drift: [0.25, 1.0]
  extreme: [5, 10]
  length: [0.5, 0.75]
```

扰动组合数量为：

| 扰动类型          | 参数数量   |
| ------------- | ------ |
| missing 随机缺失  | 6      |
| block 连续缺失    | 3      |
| noise 噪声      | 3      |
| drift 漂移      | 2      |
| extreme 极端值   | 2      |
| length 序列长度变化 | 2      |
| **合计**        | **18** |

真实 Hook：

```python
cases = [(k, v) for k, levels in c["perturbations"].items() for v in levels]
```

这是包含两层循环的列表推导式。

等价于：

```python
cases = []
for k, levels in c["perturbations"].items():
    for v in levels:
        cases.append((k, v))
```

其中：

```python
k = "missing"
levels = [0, 0.01, 0.05, 0.1, 0.2, 0.3]
```

内层循环将每个扰动类型与对应强度组合为一个元组。

最终得到：

```python
[
    ("missing", 0),
    ("missing", 0.01),
    ("missing", 0.05),
    ...
    ("block", 4),
    ("noise", 0.05),
    ...
    ("length", 0.75)]
```

这是一个包含18个元组的列表。

之后：

```python
metafunc.parametrize(
    "change",
    cases,
    ids=[f"{k}-{v}" for k, v in cases])
```

`ids` 参数为每个测试场景生成便于理解的名称，例如：

```text
missing-0.1
block-24
noise-0.05
```

真实测试函数：

```python
@pytest.mark.robustness
def test_robustness(bench, engine, change, record):
    kind, level = change
    ...
```

通过元组解包获得：

```python
change = ("missing", 0.1)
kind = "missing"
level = 0.1
```

最后由两个后端和18种扰动组合生成：

$$
2\times18=36
$$

### 11.4 为什么 parity 测试只有1项？

真实源码：

```python
if "pair" in names:
    metafunc.parametrize("pair", [("torch", "ort")], ids=["torch-to-ort"])
```

这段代码只有一个参数值。

```python
pair = ("torch", "ort")
```

测试函数在同一次测试内分别调用两个后端：

```python
a, x, p = bench.evaluate(pair[0])
b, y, q = bench.evaluate(pair[1])
```

因此一次 parity 测试就包含两个后端的推理与比较。

还要注意，当前 `pair` 在 Hook 中直接固定为 PyTorch 与 ORT 的组合。它没有根据 YAML 自动生成任意数量后端之间的全部两两比较。

## 十二、Hook 4：`pytest_collection_modifyitems`

### 12.1 测试收集阶段发生了什么？

前面的 `pytest_generate_tests()` 已经将测试函数转换成独立测试项。

Pytest 的收集过程可以理解为：

```mermaid
flowchart TD
  A["查找测试文件"]
  B["发现测试函数"]
  C["调用 pytest_generate_tests"]
  D["生成参数化测试项"]
  E["得到全部 Item"]
  F["调用pytest_collection_modifyitems"]
  G["准备执行筛选后的测试"]
  A --> B --> C --> D --> E --> F --> G
```

`pytest_collection_modifyitems` 是 Pytest 在完成收集后提供的测试项调整扩展点。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytest.org\&sz=32)

pytest documentation

### 12.2 `item` 是什么？

一个 `item` 表示一个具体的测试执行项。

例如测试函数：

```python
def test_performance(cfg, engine, batch, threads, record):
    ...
```

生成的一个 Item 可能对应：

```text
tests/model/test_validation.py::test_performance[ort-32-2]
```

这是根据源码参数生成规则举出的测试 ID 示例。

Item 包含当前测试项的身份信息和执行信息。

| 属性或方法                  | 含义                 |
| ---------------------- | ------------------ |
| `item.name`            | 测试项名称              |
| `item.nodeid`          | 唯一测试标识             |
| `item.path`            | 测试文件路径             |
| `item.config`          | Pytest Config 对象   |
| `item.obj`             | 对应的 Python 测试函数等对象 |
| `item.iter_markers()`  | 遍历测试项上的标记          |
| `item.add_marker()`    | 添加新的标记             |
| `item.callspec.params` | 参数化测试的参数字典         |

这里需要区分 `Metafunc` 和 `Item`。

`Metafunc` 描述正在收集的原始测试函数，为其生成参数组合。`Item` 则代表已经生成的一个具体测试执行项。

### 12.3 真实源码

```python
def pytest_collection_modifyitems(config, items):
    for item in items:
        marks = {m.name for m in item.iter_markers()}
        if ("vision_tests" in item.path.parts) != (config.bench["task"] == "detection"):
            raise pytest.UsageError(
                "use vision_tests --config configs/yolox.yaml for detection, tests --config configs/eon.yaml for EON"
            )
        if "model" in item.path.parts:
            item.add_marker(pytest.mark.full)
            if marks & SUITES and not marks.intersection(config.bench["suites"]):
                item.add_marker(pytest.mark.skip(reason="suite disabled by YAML"))
```

### 12.4 第一个功能：防止配置与测试目录不匹配

```python
if ("vision_tests" in item.path.parts) != (config.bench["task"] == "detection"):
```

这是两个布尔表达式之间的比较。

| 是否在视觉测试目录 | 是否为 detection 任务 | 结果 |
| --------- | ---------------- | -- |
| False     | False            | 允许 |
| True      | True             | 允许 |
| True      | False            | 报错 |
| False     | True             | 报错 |

防止误用 EON 配置执行 YOLOX 测试，或者使用 YOLOX 配置执行 EON 测试。

### 12.5 第二个功能：添加 `full` 标记

```python
if "model" in item.path.parts:
    item.add_marker(pytest.mark.full)
```

例如：

```python
item.path.parts
```

可能包含：

```python
("tests", "model", "test_validation.py")
```

只要路径中包含 `model` 目录，就给该测试项增加 `full` Marker。

因此，可以通过：

```bash
python -m pytest -m full
```

选择带有该标记的测试。

### 12.6 第三个功能：根据 YAML 启用测试套件

关键代码：

```python
if marks & SUITES and not marks.intersection(config.bench["suites"]):
    item.add_marker(pytest.mark.skip(reason="suite disabled by YAML"))
```

首先来看：

```python
marks = {m.name for m in item.iter_markers()}
```

假设当前测试为：

```python
@pytest.mark.performance
def test_performance(...):
    ...
```

则原始 Marker 集合可能为：

```python
marks = {"performance"}
```

`SUITES` 是项目的常量：

```python
SUITES = {
    "smoke", "accuracy", "parity",
    "performance", "regression", "robustness"}
```

`marks & SUITES` 是集合交集。

```python
{"performance"} & SUITES  # {"performance"}
```

说明这个测试属于项目定义的模型测试套件。

假设 YAML 修改为：

```python
suites: [smoke, accuracy]
```

则：

```python
marks.intersection(config.bench["suites"])
# set()
```

没有任何交集，所以框架添加：

```python
pytest.mark.skip(reason="suite disabled by YAML")
```

本项目采用的是 **Skip（跳过测试）**。

该测试项已经完成参数化和收集，只是在运行时被跳过。

### 12.7 YAML 与 `-m` 的筛选区别

| 方法            | 示例                  | 行为                      |
| ------------- | ------------------- | ----------------------- |
| YAML `suites` | `[smoke, accuracy]` | 为未启用的模型测试添加 skip 标记     |
| Pytest `-m`   | `-m smoke`          | 将不匹配的测试项取消选择，即 deselect |

因此，修改 YAML 的 `suites` 字段通常不会减少初始生成的参数组合数量。它会改变哪些模型测试需要实际执行。

而 `-m smoke` 可以让其他测试项退出本次执行范围。

还需要注意，当前自定义 YAML 套件筛选只针对 `model` 路径下的测试项。单元测试、集成测试及故障测试具有各自的收集规则。

## 十三、第五步：Fixture 准备测试资源

这部分在第9课会详细学习，本节先理解其调用关系。

真实源码：

```python
@pytest.fixture
def cfg(pytestconfig):
    return deepcopy(pytestconfig.bench)
@pytest.fixture(scope="session")
def pool(pytestconfig):
    resource_pool = Pool(pytestconfig.counts)
    yield resource_pool
    resource_pool.close()
@pytest.fixture
def bench(cfg, pytestconfig, pool):
    with pool.use(cfg, not pytestconfig.getoption("--isolated")) as resource:
        yield resource
```

前面的 `pytest_configure()` 已经将配置加载至：

```python
config.bench
```

因此 `cfg` Fixture 可以取得该配置并创建深拷贝。

整个依赖关系如下。

```mermaid
flowchart TD
  A["pytestconfig"]
  B["cfg 配置副本"]
  C["pool 资源池"]
  D["bench"]
  E["test_contract 等测试"]
  A --> B
  A & B & C --> D --> E
```

一个测试函数例如：

```python
def test_accuracy(bench, engine, record):
    ...
```

在开始执行时，Pytest 会根据 Fixture 依赖关系提供 `bench` 和 `record`，根据参数化结果提供 `engine`。

注意，`test_performance()` 使用的是 `cfg` Fixture，并在测试内创建 Registry 和性能测量所需会话。它没有直接使用 `bench` Fixture 的资源复用流程。

这是项目资源管理与性能实验设计中的一个重要区别，第9课和第11课会进一步讨论。

## 十四、`record` Fixture 如何记录测试结果？

这是连接测试函数与报告模块的重要设计。

### 14.1 为什么需要独立的 `record`？

除了测试是否通过，AI 模型测试还需要保存：

- F1、Recall、Precision。
- 推理延迟。
- 内存占用。
- 测试输入 Shape。
- 后端 Provider。
- 扰动参数。

所以项目实现了一个专门用于记录测试测量值的 Fixture。

真实源码：

```python
@pytest.fixture
def record(request):
    def attach(**values):
        request.node.details = values
    return attach
```

### 14.2 `request` 是什么？

`request` 是 Pytest 提供的内置 Fixture，对应 `FixtureRequest` 对象，用于访问当前 Fixture 请求以及当前测试的相关信息。

其中：

```python
request.node
```

在这里指向当前正在执行的测试 Item。

### 14.3 返回一个函数是什么意思？

Python 函数可以作为对象返回。

例如：

```python
def outer():
    def inner():
        return 123
    return inner
```

执行：

```python
f = outer()
f()
# 123
```

项目的 `record()` Fixture 使用了相同的思想。

```python
return attach
```

因此测试函数收到的 `record` 参数本质上是一个可调用函数。

### 14.4 `values` 如何接收数据？

例如模型准确性测试：

```python
@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])
```

假设模型指标为以下教学示例数据：

```python
m = {"f1": 0.42, "recall": 0.75, "precision": 0.29}
```

执行：

```python
record(**m)
```

相当于：

```python
record(f1=0.42, recall=0.75, precision=0.29)
```

而 `attach(**values)` 会将这些关键字参数重新组织为字典：

```python
values = {"f1": 0.42, "recall": 0.75, "precision": 0.29}
```

最终：

```python
request.node.details = values
```

将指标附加到当前测试 Item 上。

后面的报告 Hook 就可以读取：

```python
item.details
```

完整数据流：

```mermaid
flowchart TD
  A["模型指标"]
  B["record(**m)"]
  C["item.details"]
  D["报告 Hook"]
  E["JSON 报告"]
  A --> B --> C --> D --> E
```

这里的 `details` 也是项目自行添加的属性。

当前 `record` 每次调用会直接替换 `details` 字典。如果同一个测试中多次调用 `record()`，后一次记录可能覆盖前一次记录，需要使用者注意。

## 十五、Hook 5：`pytest_runtest_makereport`

**这一部分是项目自动化结果分析与故障诊断的重要基础。**

### 15.1 Pytest 测试执行的三个阶段

一个测试项通常包括：

| 阶段  | 英文       | 主要行为            |
| --- | -------- | --------------- |
| 初始化 | setup    | 准备测试依赖与 Fixture |
| 执行  | call     | 执行测试函数          |
| 清理  | teardown | 执行 Fixture 清理   |

例如：

```python
def test_accuracy(bench, engine, record):
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])
```

对应：

- setup 阶段准备 `bench`、`record` 等。
- call 阶段进行模型推理、指标计算和质量判断。
- teardown 阶段清理相应作用域的测试资源。

Pytest 会为实际执行的测试阶段生成 `TestReport`。

项目通过 `pytest_runtest_makereport()` Hook 拿到这些报告，并将其整理为统一的业务数据结构。

### 15.2 为什么这里有 `yield`？

真实源码开头：

```python
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
```

必须重点理解。

`@pytest.hookimpl(hookwrapper=True)` 将这个函数声明为旧式 Hook Wrapper（钩子包装器）。

Hook Wrapper 可以在其他 Hook 实现前后执行代码。这里的 `yield` 会先交出控制权，让 Pytest 原有的报告生成逻辑执行，然后取得 Hook 执行结果。

当前写法使用 Pluggy 的 Result 对象及其 `get_result()` API。

[image](https://www.google.com/s2/favicons?domain=https://pluggy.readthedocs.io\&sz=32)

pluggy.readthedocs.io

下面是等价的拆解：

```python
outcome = yieldreport = outcome.get_result()
```

其中：

- `outcome` 是 Pluggy 用于封装 Hook 调用结果的对象。
- `report` 是 Pytest 生成的 `TestReport` 对象。

```mermaid
flowchart TD
  A["Pytest"]
  B["调用 Hook"]
  C["项目 Hook Wrapper"]
  D["yield 交出控制权"]
  E["原有报告生成逻辑"]
  F["返回报告结果"]
  G["get_result 取得 TestReport"]
  H["完成自定义结果记录"]
  A --> B --> C --> D --> E --> F --> G --> H
```

这一过程中，测试函数已经由 Pytest 的测试执行流程负责调用，报告 Hook 主要处理对应阶段的执行结果。

### 15.3 `item`、`call`、`report` 分别是什么？

| 对象       | 类型或含义       | 主要内容             |
| -------- | ----------- | ---------------- |
| `item`   | Pytest Item | 当前是哪个测试项         |
| `call`   | CallInfo    | 当前阶段的执行信息、异常     |
| `report` | TestReport  | Pytest 对该阶段生成的报告 |

例如：

```python
report.when  # "setup"、"call" 或 "teardown"
report.outcome  # "passed"、"failed" 或 "skipped"
report.duration  # 当前阶段的执行时间，单位为秒
```

`call.excinfo` 则可以提供执行异常的详细信息。

### 15.4 收集测试参数与分类信息

真实源码：

```python
config = item.configc = config.benchparams = getattr(getattr(item, "callspec", None), "params", {})
group = item.path.parent.name
```

重点理解双层 `getattr()`。

```python
getattr(obj, "attribute", default)
```

获取对象属性，如果该属性不存在，就返回默认值。

对于参数化测试：

```python
item.callspec.params
```

可能为：

```python
{"engine": "ort", "batch": 32, "threads": 2}
```

但没有参数化的测试项可能不存在 `callspec` 属性。

因此：

```python
getattr(item, "callspec", None)
```

避免直接访问不存在的属性。

第二层 `getattr()` 则尝试取得参数字典。

最终：

```python
params = {}
```

或者：

```python
params = {"engine": "ort", "batch": 32, "threads": 2}
```

`group` 则通过测试文件的父目录获取测试分类，例如 `model`、`unit`、`integration`。

### 15.5 如何将 Pytest 结果转换为业务状态？

真实源码：

```python
status = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[report.outcome]
if hasattr(report, "wasxfail"):
    status = "XFAIL" if report.skipped else "XPASS"
elif report.failed and report.when != "call":
    status = "ERROR"
```

项目将 Pytest 的结果转换为以下报告状态。

| 状态    | 含义          |
| ----- | ----------- |
| PASS  | 测试通过        |
| FAIL  | 测试执行阶段失败    |
| SKIP  | 测试已跳过       |
| ERROR | 初始化或清理阶段失败  |
| XFAIL | 测试符合预期失败    |
| XPASS | 预期失败的测试意外通过 |

其中 `XFAIL` 和 `XPASS` 与 Pytest 的 `xfail` 标记有关。

例如一个已知缺陷尚未修复，可以标记测试为预期失败：

```python
@pytest.mark.xfail(reason="known bug")
def test_known_bug():
    ...
```

如果该测试意外通过，通常需要进一步检查缺陷是否已经修复。

严格模式下的 XPASS 等特殊情况仍需要根据 Pytest 实际生成的报告具体处理。

### 15.6 如何记录阶段耗时？

真实代码：

```python
current = config.rows.get(item.nodeid)
if current:
    current["seconds"] += report.duration
```

以及函数末尾：

```python
if report.when == "setup":
    item.setup_s = report.duration
```

当 setup 正常完成后，项目先将初始化耗时保存到 Item：

```python
item.setup_s
```

当 call 阶段结束时，创建测试结果行并记录：

```python
seconds = getattr(item, "setup_s", 0) + report.duration
```

当 teardown 正常完成时，再将清理阶段耗时累计到已有结果行中。

假设某个测试项执行时间为：

| 阶段       | 示例耗时  |
| -------- | ----- |
| setup    | 0.10s |
| call     | 0.50s |
| teardown | 0.02s |
| 合计       | 0.62s |

这里是正常执行路径下的时间累计方式。当前实现对于 teardown 失败等异常路径，有覆盖原结果行的可能，阶段耗时和状态保留仍可以进一步完善。

### 15.7 生成结构化结果行

以下摘取真实源码中的主要字段，省略部分实验追溯、种子和运行状态字段。

```python
if report.when == "call" or report.failed or report.skipped:
    category = next((m.name for m in item.iter_markers() if m.name in SUITES), group)
    config.rows[item.nodeid] = dict(
        test_id=item.nodeid,
        category=category,
        group=group,
        model=c["model"],
        version=c["version"],
        backend=params.get("engine", params.get("pair")),
        config_sha=config.checksum,
        expected=item.obj.__doc__ or item.name,
        actual=getattr(item, "details", {}),
        thresholds=c["policy"],
        status=status,
        seconds=getattr(item, "setup_s", 0) + report.duration,
        stage=report.when if report.failed else None,
        reason=str(call.excinfo.value) if call.excinfo else None,
        traceback=report.longreprtext if report.failed else None,
        parametrized=hasattr(item, "callspec"),
    )
```

这些字段非常有价值。

| 字段                | 含义                              |
| ----------------- | ------------------------------- |
| `test_id`         | 唯一测试项标识                         |
| `category`        | accuracy、parity、performance 等类别 |
| `group`           | model、unit、integration 等目录分类    |
| `model`、`version` | 模型及版本                           |
| `backend`         | 当前推理后端或比较后端组合                   |
| `config_sha`      | 测试配置哈希                          |
| `expected`        | 测试函数文档字符串或名称                    |
| `actual`          | `record()` 记录的真实测试数据            |
| `thresholds`      | 质量策略与阈值                         |
| `status`          | 测试状态                            |
| `seconds`         | 测试耗时                            |
| `stage`           | 失败发生的阶段                         |
| `reason`          | 异常原因                            |
| `traceback`       | 详细错误追踪                          |
| `parametrized`    | 是否属于参数化测试                       |

其中，`expected` 是可读的测试目标描述，真正的自动化判定通常由测试函数中的断言和 Quality Gate 完成。

在普通模型准确性测试中，结果行可能具有以下结构。

```json
{
  "test_id": "tests/model/test_validation.py::test_accuracy[ort]",
  "category": "accuracy",
  "group": "model",
  "model": "conv1d",
  "version": "v1",
  "backend": "ort",
  "expected": "Point F1 and recall exceed policy floors.",
  "actual": {
    "f1": 0.42,
    "recall": 0.75
  },
  "status": "PASS",
  "parametrized": true
}
```

这是用于解释数据结构的简化示例，指标数值为教学示意。

## 十六、测试失败后如何保存现场？

当某项测试失败后，项目还会自动执行失败信息保存逻辑。

真实源码：

```python
if report.failed:
    folder = Path(config.getoption("--failure-dir")) / digest(item.nodeid.encode())[:16]
    row = config.rows[item.nodeid]
    folder.mkdir(parents=True, exist_ok=True)
    resource = item.funcargs.get("bench")
    if resource:
        np.savez_compressed(folder / "clean.npz", **resource.x)
        row["clean_input"] = str(folder / "clean.npz")
    if config.getoption("--timing-gate"):
        row["reproduce"] += " --timing-gate"
    dump(folder / "failure.json",
         dict(event=row, configuration=c, environment=config.machine))
```

### 16.1 为什么需要失败现场？

假设测试套件执行了142个测试，其中某一项失败。

仅知道：

```python
FAILED
```

对于后续定位问题的信息量非常有限。

通常还需要知道：

- 哪一个模型版本失败？
- 哪一个后端失败？
- 使用什么输入数据和配置？
- 发生了什么异常？
- 如何重新运行该测试？

因此项目实现了 Failure Artifact（失败制品）保存机制。

### 16.2 如何生成失败目录？

```python
digest(item.nodeid.encode())[:16]
```

处理过程为：

1. 将测试项标识字符串转换为 bytes。
2. 计算 SHA256 哈希。
3. 取前16个字符作为目录名。

能够为不同测试项生成简洁、可重复计算的目录名称。

### 16.3 `item.funcargs` 是什么？

`item.funcargs` 是当前测试项已经准备好的函数参数和 Fixture 值。

例如：

```python
{
    "bench": Resources(...),
    "engine": "ort",
    "record": attach}
```

因此：

```python
resource = item.funcargs.get("bench")
```

尝试取得当前测试使用的 `Resources`。

如果存在资源对象，则执行：

```python
np.savez_compressed(folder / "clean.npz", **resource.x)
```

将干净的模型输入 TensorDict 保存为压缩 NumPy 文件。

需要说明，这里保存的是 `resource.x` 的干净输入。对于某些扰动或非法输入测试，它不一定包含导致失败的那个确切输入，需要结合参数、配置和复现命令重新构造。

### 16.4 复现命令

项目在结果行中还生成：

```python
reproduce = f'python -m pytest --config "{config.getoption("--config")}" "{item.nodeid}"'
```

例如可能得到：

```bash
python -m pytest --config "configs/eon.yaml" \
  "tests/model/test_validation.py::test_accuracy[ort]"
```

这样可以直接重新执行某一个具体测试项。

当前复现命令保存了配置路径、测试 ID，并在需要时附加 `--timing-gate`。它没有完整保存所有可能影响执行的命令行选项，例如 `--isolated`。

Failure Artifact、故障注入与自动复现将在第13课继续深入。

## 十七、Hook 6：`pytest_sessionfinish`

### 17.1 Session 是什么？

`session` 是 Pytest 的 `Session` 对象，用于表示一次完整的测试会话。

例如一次：

```bash
python -m pytest
```

通常对应一个测试会话。

这个对象包含当前测试运行相关的信息。

```python
session.config
```

可以获取我们之前学习过的 Config 对象。

### 17.2 真实源码

```python
def pytest_sessionfinish(session, exitstatus):
    c = session.config
    write_report(
        Path(c.getoption("--results")),
        list(c.rows.values()),
        dict(c.counts),
        c.machine,
        c.bench,
        perf_counter() - c.started,
    )
```

Pytest 在整个运行结束并准备返回系统退出状态前调用该 Hook。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytest.org\&sz=32)

pytest documentation

`exitstatus` 表示 Pytest 本次运行的退出状态。

例如测试成功、测试失败、运行中断等情况具有不同退出码。当前项目虽然在函数签名中接收了 `exitstatus`，但没有将其直接写入自定义报告。

### 17.3 传入 `write_report()` 的对象

| 参数       | 数据类型  | 内容           |
| -------- | ----- | ------------ |
| path     | Path  | 结果文件路径       |
| rows     | list  | 所有测试结果行      |
| counters | dict  | 模型加载等资源计数    |
| env      | dict  | 运行环境信息       |
| cfg      | dict  | YAML 配置      |
| elapsed  | float | 从配置初始化开始的总耗时 |

其中：

```python
list(c.rows.values())
```

将测试结果字典的所有 value 转换成列表。

例如：

```python
rows = {
    "test_1": {"status": "PASS"},
    "test_2": {"status": "FAIL"}}
```

转换之后：

```python
[
    {"status": "PASS"},
    {"status": "FAIL"}]
```

这样更适合写入 JSON 报告。

### 17.4 `write_report()` 的实现

真实源码 [report.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/report.py?utm_source=chatgpt.com)：

```python
def write_report(
    path: Path, rows: list, counters: dict,
    env: dict, cfg: dict, elapsed: float) -> None:
    statuses = Counter(row["status"] for row in rows)
    info = psutil.Process(os.getpid()).memory_info()
    dump(
        path,
        dict(
            summary={k: statuses[k] for k in ["PASS", "FAIL", "SKIP", "ERROR", "XFAIL", "XPASS"]},
            counters=counters,
            environment=env,
            configuration=cfg,
            elapsed_s=elapsed,
            peak_rss_mb=getattr(info, "peak_wset", info.rss) / 2**20,
            tests=rows,
        ),
    )
```

#### Counter 自动统计状态

```python
statuses = Counter(row["status"] for row in rows)
```

假设有：

```python
rows = [
    {"status": "PASS"},
    {"status": "PASS"},
    {"status": "FAIL"},]
```

那么：

```python
statuses  # Counter({"PASS": 2, "FAIL": 1})
```

最终输出统一的状态统计。

#### dump 将 Python 对象写入 JSON

真实源码 `io_utils.py`：

```python
def dump(path: Path, obj: object) -> None:
    raw = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw + "\n", encoding="utf8")
```

其中：

- `json.dumps()` 将 Python 对象序列化为 JSON 字符串。
- `indent=2` 使 JSON 具有缩进。
- `ensure_ascii=False` 保留可读的中文字符。
- `allow_nan=False` 禁止生成包含 NaN、Infinity 等非标准 JSON 数值的文件。
- `write_text()` 将字符串写入文件。

至此，项目完成了从 Pytest 原始报告到业务测试报告的完整转换。

另外，报告中的 `peak_rss_mb` 在没有 `peak_wset` 的平台上退回到报告生成时的 RSS。因此该字段在所有平台上未必都代表严格测量的进程峰值内存。

## 十八、最后一步：生成 `summary.json`

Pytest 子进程结束后，控制权返回 `scripts/run_tests.py`。

真实源码：

```python
if not args.smoke:
    report = read(target / "results.json")
    cov = read(target / "coverage.json")["totals"]
    from collections import Counter
    dump(
        target / "summary.json",
        dict(
            statuses=report["summary"],
            groups=dict(Counter(r["group"] for r in report["tests"])),
            parametrized=sum(r["parametrized"] for r in report["tests"]),
            lines=cov["covered_lines"] / cov["num_statements"],
            branches=cov["covered_branches"] / cov["num_branches"],
            commit=report["environment"]["commit"],
        ),
    )
```

读取 `results.json` 与 `coverage.json`，生成方便查看的汇总报告。

| 汇总字段           | 计算方式               |
| -------------- | ------------------ |
| `statuses`     | 直接取得 PASS、FAIL 等统计 |
| `groups`       | 按测试目录统计测试项数量       |
| `parametrized` | 统计参数化测试项           |
| `lines`        | 行覆盖率               |
| `branches`     | 分支覆盖率              |
| `commit`       | 测试对应的 Git Commit   |

其中：

```python
sum(r["parametrized"] for r in report["tests"])
```

利用了 Python 中布尔值的数值特性：

```python
int(True)   # 1
int(False)  # 0
```

因此能够统计 `parametrized=True` 的测试项数量。

根据仓库实际的 [历史验收报告](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/acceptance/summary.json?utm_source=chatgpt.com)：

| 验收指标   | 历史结果   |
| ------ | ------ |
| PASS   | 142    |
| FAIL   | 0      |
| ERROR  | 0      |
| 参数化测试项 | 127    |
| 行覆盖率   | 97.82% |
| 分支覆盖率  | 93.69% |

这些数字来自仓库已经存在的实验记录，并非本节重新执行实验得到的结果。

还需注意 `subprocess.run(..., check=True)` 的行为。如果 Pytest 子进程返回非零退出码，外层脚本会抛出异常，后面的 `summary.json` 汇总步骤可能不会执行。不过 Pytest 会话正常进入结束阶段时，自己的报告 Hook 仍可写出 `results.json`。

## 十九、完整生命周期：从启动到报告生成

现在将整个流程完整串联。

```mermaid
flowchart TD
  A["python scripts/run_tests.py"]
  B["argparse 解析外层参数"]
  C["准备数据和模型制品"]
  D["subprocess.run 启动 Pytest"]
  E["pytest_addoption注册自定义选项"]
  F["pytest_configure 加载配置"]
  G["发现测试函数"]
  H["pytest_generate_tests 生成参数"]
  I["pytest_collection_modifyitems调整测试项"]
  J["执行测试项"]
  K["Fixture 初始化"]
  L["执行测试函数"]
  M["断言与质量门禁"]
  N["Fixture 清理"]
  O["是否还有测试"]
  P["pytest_sessionfinish生成 results.json"]
  Q["返回外层脚本"]
  R["生成 summary.json"]
  A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M --> N --> O
  O -->|有| J
  O -->|无| P --> Q --> R
```

其中，对每一个测试项的 setup、call 和 teardown 阶段，Pytest 都会在相应阶段执行后通过报告 Hook 生成和收集阶段结果。

### 19.1 各个对象的关系

这是本节最容易混淆的部分。

| 对象          | 属于谁    | 什么时候使用     | 负责什么               |
| ----------- | ------ | ---------- | ------------------ |
| `parser`    | Pytest | 启动阶段       | 注册命令行选项            |
| `config`    | Pytest | 整个会话       | 保存全局运行配置           |
| `metafunc`  | Pytest | 测试函数收集阶段   | 为函数生成参数组合          |
| `item`      | Pytest | 测试项收集和执行阶段 | 表示具体测试项            |
| `request`   | Pytest | Fixture 阶段 | 获取当前 Fixture 与测试信息 |
| `call`      | Pytest | 测试阶段执行完成时  | 保存阶段执行信息及异常        |
| `report`    | Pytest | 报告生成阶段     | 保存某个执行阶段的结果        |
| `session`   | Pytest | 整体测试会话     | 管理本次完整测试运行         |
| `Resources` | 本项目    | 具体模型测试执行阶段 | 管理数据、模型与推理资源       |

可以从不同粒度理解这些对象：

- 一次 Pytest 运行对应一个 Session。
- Session 持有 Config。
- 每个待收集的测试函数具有 Metafunc 参数化信息。
- 参数化后形成多个 Item。
- Fixture 通过 Request 获得当前测试信息。
- 每个执行阶段产生 CallInfo 和相应的 TestReport。

## 二十、独立实战练习

### 练习一：观察真实测试矩阵（P0）

**问题**

如何验证 `test_performance()` 确实会生成八个测试项，同时避免真正执行耗时的性能实验？

**参考答案**

在项目根目录执行：

```bash
python -m pytest tests/model/test_validation.py::test_performance --collect-only -v --results reports/lesson08/collection.json
```

`--collect-only` 仅执行测试收集，展示生成的测试项。

预期可以看到以下八种参数组合：

```text
torch-1-1
torch-1-2
torch-32-1
torch-32-2
ort-1-1
ort-1-2
ort-32-1
ort-32-2
```

具体完整 node ID 可通过实际收集输出确认。

这里额外指定 `--results`，避免项目的会话结束 Hook 将收集阶段生成的空报告覆盖到默认结果文件。

### 练习二：扩大测试矩阵（P0）

**问题**

如果将 Batch Size 修改为：

```python
batch_sizes: [1, 8, 32]
```

性能测试有多少项？64个模型测试项将变成多少项？

**参考答案**

新的性能测试数量：

$$
2\times3\times2=12
$$

契约测试数量：

$$
2\times3=6
$$

其他模型测试项数量保持不变。因此：

$$
64+(12-8)+(6-4)=70
$$

新的模型测试总项数为70项。

这是根据当前源码生成规则计算出的预期数量。修改后的配置还需满足项目的其他约束并实际收集验证。

### 练习三：为项目新增动态线程参数测试（P0）

**问题**

能否利用现有框架新增一个测试，验证 YAML 提供的后端和线程数能够正确创建 Backend 对象？

**参考答案**

以下是新增测试示例，可放在 `tests/unit/` 下的测试文件中。

```python
from ai_model_testbench.backends import backend
from ai_model_testbench.registry import Registry
def test_backend_threads(cfg, engine, threads):
    runner = backend(engine, Registry(cfg), threads)
    assert runner.threads == threads
```

由于现有 `pytest_generate_tests()` 已经支持 `engine` 和 `threads`，不需要重新编写参数化装饰器。

它会自动生成：

$$
2\times2=4
$$

个测试项。

这个测试验证线程参数是否正确传给 Backend 对象。若要验证推理引擎实际上采用相应线程数，还需要进一步检查具体 Backend 加载与运行行为。

该练习属于基于真实项目 API 的新增测试建议，尚未写入仓库或执行。

## 二十一、综合技术问答

#### Q1. 如何解释项目中的 Test Engine？

项目基于 Pytest 构建测试执行引擎，通过 YAML 定义测试需求、测试参数及质量策略，通过 `conftest.py` 中的 Hook 扩展测试收集、动态参数化、测试筛选和报告生成，并使用 Fixture 管理模型推理所需的资源。

具体测试函数负责执行数据质量、模型契约、准确性、鲁棒性、一致性、性能和版本回归验证。

#### Q2. 什么是配置驱动测试？

将测试过程中可变化的参数和业务要求保存在外部配置文件中，框架读取配置并动态生成、执行相应测试项。

在本项目中，后端类型、Batch Size、线程数、扰动参数和质量阈值都可以通过 YAML 定义。

这种设计能够减少测试代码重复，并增强测试框架的可维护性和可扩展性。

#### Q3. 为什么使用 Hook？

Hook 允许项目在 Pytest 的不同生命周期阶段添加业务逻辑，复用 Pytest 已经实现的测试调度、执行与异常处理能力。

例如，`pytest_generate_tests()` 负责根据配置生成测试矩阵，`pytest_runtest_makereport()` 负责收集每项测试的结果。

#### Q4. `pytest_generate_tests` 与 `pytest_collection_modifyitems` 有什么区别？

`pytest_generate_tests` 在测试函数收集过程中执行，负责为原始测试函数生成参数组合。

`pytest_collection_modifyitems` 在测试项收集完成后执行，用于调整已存在的测试项，例如添加 Marker 或根据 YAML 禁用特定套件。

#### Q5. 为什么一个性能测试函数能生成八个测试项？

因为测试函数声明了 `engine`、`batch` 和 `threads` 三个参数。项目中的 Hook 分别从 YAML 获取两个后端、两个 Batch Size 和两个线程数，并通过 `metafunc.parametrize()` 生成笛卡尔积，因此产生八个独立测试项。

#### Q6. 项目如何自动生成测试报告？

测试函数通过 `record` Fixture 将指标保存至当前 Item。

`pytest_runtest_makereport()` 获取各测试阶段的原始报告，提取测试 ID、状态、耗时、模型信息、质量策略及异常信息，并保存到 `config.rows`。

所有测试结束后，`pytest_sessionfinish()` 调用 `write_report()` 写入结构化 JSON 报告。

#### Q7. 测试失败时，项目如何支持问题定位？

通过报告 Hook 记录失败阶段、异常信息、Traceback、配置哈希及运行环境，同时保存干净输入、配置和单项测试复现命令。

这些信息能够帮助重新构造失败场景并执行针对性调试。

## 二十二、本节速记

### 22.1 六大 Hook

| Hook                            | 核心职责       |
| ------------------------------- | ---------- |
| `pytest_addoption`              | 注册命令行选项    |
| `pytest_configure`              | 初始化配置与运行状态 |
| `pytest_generate_tests`         | 生成测试矩阵     |
| `pytest_collection_modifyitems` | 调整测试项与筛选   |
| `pytest_runtest_makereport`     | 收集测试结果     |
| `pytest_sessionfinish`          | 写入最终报告     |

### 22.2 最重要的三大机制

| 机制          | 核心知识            |
| ----------- | --------------- |
| Parametrize | 决定测试哪些参数组合      |
| Fixture     | 决定测试需要哪些资源      |
| Hook        | 决定在哪个框架运行阶段扩展逻辑 |

### 22.3 最重要的真实代码

必须能够独立理解并编写以下代码：

```python
def pytest_generate_tests(metafunc):
    c = metafunc.config.bench
    names = metafunc.fixturenames
    if "engine" in names:
        metafunc.parametrize("engine", c["backends"])
    if "batch" in names:
        metafunc.parametrize("batch", c["batch_sizes"])
    if "threads" in names:
        metafunc.parametrize("threads", c["benchmark"]["threads"])
```

整个项目的配置驱动测试矩阵，就是建立在这一机制之上的。

### 22.4 自身掌握程度检查

完成本节后，应当能够独立回答以下问题。

- 如何从 YAML 加载测试配置？
- Hook 是谁调用的？何时调用？
- 一个测试函数如何生成多个测试项？
- Fixture 与 Hook 如何协作？
- Marker 如何筛选测试套件？
- 测试状态与模型指标如何进入最终报告？
- 如何只运行一个失败的测试项？

**下一节课为第9课《Fixture、缓存与资源复用》。**

它是本项目最重要的工程优化之一。我们将详细阅读 `Pool`、`Resources`、`fingerprint()` 和资源隔离机制，解释为什么54项功能测试中的模型加载次数能够从54次降低到2次，CSV 解析次数从54次降低到1次，同时避免资源复用破坏测试独立性。
