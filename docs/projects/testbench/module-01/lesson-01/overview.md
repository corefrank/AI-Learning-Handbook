---
title: 模块一 · 第1课：项目整体认知与端到端 Pipeline
label: 项目整体认知与端到端 Pipeline
order: 0
tags:
  - TestBench
  - AI Testing
  - Pytest
  - Architecture
archive: assets/overview.html.txt
---
# 模块一 · 第1课：项目整体认知与端到端 Pipeline

| 课程信息 | 内容 |
|---|---|
| 学习时间 | 45 分钟 |
| 优先级 | P0，必须掌握 |
| 课程定位 | 全项目基础，为后续14节课服务 |
| 核心源码 | `scripts/run_tests.py`、`conftest.py`、`configs/eon.yaml` |
| 面试目标 | 能够独立讲清项目背景、架构、技术选型和完整运行流程 |

这一节暂时不深入 CNN、Pytest Fixture 或 ONNX Runtime 的具体实现。我们首先建立对整个项目的认识，否则后面学习各个模块时，很容易只见树木、不见森林。

## 1. 项目背景：我们究竟在解决什么问题？

### 1.1 什么是通信网络 KPI？

KPI（Key Performance Indicator，关键性能指标）是用于衡量系统运行状态的指标。

例如，一个通信基站在运行过程中可能持续产生以下监控数据：

| KPI | 含义 |
|---|---|
| Throughput | 数据传输吞吐量 |
| Latency | 通信延迟 |
| Packet Loss Rate | 丢包率 |
| CPU Utilization | CPU 利用率 |
| Connection Success Rate | 连接成功率 |
| Traffic Volume | 网络流量 |

通信企业需要持续监控这些指标，及时发现异常。

![通信网络 KPI 异常检测示意](assets/kpi.svg)

原理示意图，并非项目实际数据。

你的项目采用的是 Ericsson Research 公开的 [EON 数据集](https://github.com/EricssonResearch/eon)。

具体使用：

- 数据集：EON1-Cell-U。
- 数据规模：8544 行、21 列。
- 采样间隔：15 分钟。
- KPI：A 至 J 共10项，分别具有异常标签。
- 当前项目只使用 KPI A。
- 模型：遮挡式 1D-CNN Autoencoder。

注意：EON 是具有通信业务语义的**合成数据集**，不能将 KPI A 擅自解释为具体的网络流量、吞吐量或者真实基站指标。

### 1.2 为什么需要 AI 模型测试平台？

假设爱立信的一名算法工程师开发了一个用于通信网络异常检测的 PyTorch 模型。

模型训练完成后，准备交给部署工程师，将其转换成 ONNX 模型，在其他环境中运行。

这时候就产生了一系列工程问题。

| 工程阶段 | 可能出现的问题 |
|---|---|
| 数据准备 | 数据缺失、时间戳乱序、重复数据 |
| 数据预处理 | 标准化参数错误 |
| 模型加载 | 权重损坏、网络结构不匹配 |
| 模型转换 | ONNX 输出与 PyTorch 不一致 |
| 模型推理 | 输入 Shape、Dtype 错误 |
| 模型评估 | 漏报、误报过多 |
| 实际运行 | 噪声、数据缺失导致性能下降 |
| 性能验证 | 推理延迟过高 |
| 版本更新 | 新模型性能不如旧模型 |
| 故障排查 | 无法复现之前的错误 |

如果所有这些问题都依靠人工测试，每一次模型更新都要重新执行大量操作。

因此，需要一个平台自动完成这些工作。

**这就是你的项目存在的意义。**

## 2. 理解项目的真正定位

这里一定要区分三个不同的工程方向。

**AI 算法工程师**：负责设计和训练模型，关注模型预测得准不准。

**AI 模型部署工程师**：负责模型转换、推理部署、性能优化，关注模型能否高效运行。

**AI 测试平台开发工程师**：负责建立自动化验证体系，确保模型正确、可靠、高效地运行。

你的项目涉及以上三个方向，但核心是第三个。

因此，面试的时候不要过度强调：

> 我使用 CNN Autoencoder 实现了通信网络异常检测。

而应该强调：

> 我构建了一套面向 AI 模型的自动化测试与推理验证平台，以通信网络异常检测模型为主要被测对象，实现了数据质量验证、模型契约测试、跨后端一致性验证、鲁棒性测试、性能回归以及故障诊断与复现。

前者是算法项目，后者才是爱立信招聘的岗位所需要的工程项目。

### 2.1 AI 测试与传统软件测试有什么区别？

传统软件通常具有明确的输入和预期输出，而 AI 模型具有统计性，其输出很难仅用一个确定答案来验证。

| 比较维度 | 传统软件测试 | AI 模型测试 |
|---|---|---|
| 功能正确性 | 输出是否符合预期 | 输出是否满足契约与业务要求 |
| 输出比较 | 通常可以精确比较 | 浮点数需要允许一定误差 |
| 准确性 | 业务逻辑是否正确 | F1、Recall、mAP 等统计指标 |
| 输入异常 | 非法参数、边界值 | 还包括噪声、缺失、分布漂移 |
| 版本回归 | 功能是否被破坏 | 精度、性能、鲁棒性是否退化 |
| 性能 | 响应时间、吞吐量 | 还包括推理后端、Batch、精度模式 |

例如，PyTorch 和 ONNX Runtime 对同一个输入可能分别输出：

```python
torch_output = 0.12345678
ort_output   = 0.12345679
```

两个结果并不完全相等，但不能因此认定模型转换失败。

这就是为什么项目使用 `np.allclose()`，以及 `atol`、`rtol` 等数值误差容忍机制。

后面会详细学习这些知识。

## 3. 项目目录结构

这是根据你 GitHub 仓库的实际目录整理出的核心结构，省略了部分辅助文件。

```text
AI-Model-TestBench/
├── configs/
│   ├── eon.yaml                 # 通信模型测试配置
│   └── yolox.yaml               # 视觉模型测试配置
├── conftest.py                  # Pytest 测试编排核心
├── pyproject.toml               # 依赖与测试配置
├── src/
│   ├── ai_model_testbench/
│   │   ├── config.py            # 配置解析与校验
│   │   ├── eon.py               # EON 数据与指标
│   │   ├── training.py          # 模型训练
│   │   ├── registry.py          # 模型结构、管理、导出
│   │   ├── tasks.py             # 任务适配器
│   │   ├── backends.py          # 统一推理后端
│   │   ├── resources.py         # 数据与模型资源管理
│   │   ├── cache.py             # 缓存与资源复用
│   │   ├── compare.py           # 数值一致性比较
│   │   ├── perturb.py           # 数据扰动
│   │   ├── benchmark.py         # 性能测试
│   │   ├── evaluation.py        # 模型评估与版本回归
│   │   ├── quality.py           # 质量门禁
│   │   ├── faults.py            # 缺陷注入
│   │   ├── diagnostics.py       # 故障分类与复现
│   │   ├── report.py            # 测试报告
│   │   ├── io_utils.py          # 文件读写与哈希
│   │   └── cli.py               # 命令行配置
│   └── testbench_vision/        # YOLOX 视觉扩展
├── tests/
│   ├── unit/                    # 单元测试
│   ├── integration/             # 集成测试
│   ├── model/                   # AI 模型测试
│   └── faults/                  # 故障检测与复现测试
├── scripts/                     # 项目运行入口
├── experiments/                 # 实验原始数据与结果
├── artifacts/                   # 本地模型及基线制品
├── reports/                     # 本地测试报告
├── docs/                        # 项目文档
├── cpp/                         # C++ 推理扩展
├── cpp_tests/
├── vision_tests/
└── .github/workflows/ci.yml     # 持续集成
```

现在不要试图记住所有文件。只需要先记住三个区域。

| 区域 | 作用 |
|---|---|
| `src/` | 实现平台能够做什么 |
| `tests/` | 定义平台需要验证什么 |
| `scripts/` | 定义如何启动整个流程 |

根目录 `conftest.py` 则负责将它们组织起来。

## 4. 完整端到端 Pipeline

这是第一节课最重要的部分。

整个项目实际上存在两套不同的运行流程。

### 4.1 Pipeline A：模型与数据准备

```mermaid
flowchart TD
 A[下载 EON 数据：scripts/download_data.py] --> B[数据校验、切分与标准化：eon.py]
 B --> C[训练 CNN Autoencoder：training.py]
 C --> D[保存 PyTorch 权重与模型清单：registry.py / weights.pt + manifest.json]
 D --> E[导出 ONNX 模型：registry.py / model.onnx]
 E --> F[执行评估并冻结基线：evaluation.py / baseline JSON + NPZ]
```

这条 Pipeline 的作用是准备好测试平台所需要的模型、数据和参考结果。

在项目中，主要产生以下制品：

| 制品 | 内容 |
|---|---|
| `weights.pt` | PyTorch 模型权重 |
| `model.onnx` | ONNX 计算图及参数 |
| `manifest.json` | 模型版本、输入输出规格、标准化参数、阈值、SHA256 |
| `v1.json` | 冻结的模型指标与基线信息 |
| `v1.torch.npz` | PyTorch 基线输出 |
| `v1.ort.npz` | ONNX Runtime 基线输出 |

Artifact（制品）是软件工程和 AI 工程中常见的术语，指训练、构建、测试等过程产生的、能够被保存和后续使用的文件。

### 4.2 Pipeline B：自动化测试平台

这是爱立信岗位最核心的 Pipeline。

```mermaid
flowchart TD
 A[YAML 测试需求：configs/eon.yaml] --> B[配置解析与校验：config.py]
 B --> C[Pytest 动态生成测试组合：conftest.py]
 C --> D[加载并复用数据与模型资源：cache.py + resources.py]
 D --> E[Task Adapter 预处理：tasks.py + eon.py]
 E --> F[PyTorchBackend：weights.pt]
 E --> G[ONNXRuntimeBackend：model.onnx]
 F --> H[Task Adapter 后处理与指标计算：tasks.py + eon.py]
 G --> H
 H --> I[自动化测试套件：数据质量、模型契约、准确性、跨后端一致性、鲁棒性、性能测试、版本回归、缺陷注入]
 I --> J[质量门禁 / 故障分析：quality.py + diagnostics.py]
 J --> K[测试结果与报告：HTML / JSON / JUnit XML / Coverage]
```

为什么要将两套 Pipeline 分开？

假设我们已经训练好了一个模型，现在希望执行142项自动化测试。如果每次测试都重新训练模型，不但耗时，而且可能改变被测试的对象，使不同版本的测试结果无法公平比较。

因此，项目采用冻结模型、数据版本和参考基线的方式，让日常测试基于固定制品运行。

**训练负责产生模型，测试负责验证模型。两者不能混淆。**

## 5. 开始阅读真实源码：程序从哪里启动？

打开你的项目：

[scripts/run_tests.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_tests.py)

这是我们第一节课重点阅读的入口文件。

### 5.1 首先看实际运行命令

```powershell
.\.venv\Scripts\python.exe scripts/run_tests.py
```

这条命令会执行完整的 P0 自动化测试。

如果是首次使用，还没有准备好模型和数据，可以执行：

```powershell
.\.venv\Scripts\python.exe scripts/run_tests.py --prepare
```

`--prepare` 会触发制品准备流程。

已有冻结制品时，日常测试不需要加 `--prepare`。

### 5.2 main() 的入口参数

真实源码节选：

```python
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(Path("configs/eon.yaml"))
```

上面省略了 `--prepare` 参数的帮助文字，不影响实际逻辑。

这里涉及几个 Python 基础知识。

| API | 来源与作用 |
|---|---|
| `argparse` | Python 标准库，用于解析命令行参数 |
| `ArgumentParser()` | 创建参数解析器对象 |
| `add_argument()` | 声明允许传入的命令行参数 |
| `store_true` | 参数出现时为 True，否则为 False |
| `parse_args()` | 返回包含解析结果的 Namespace 对象 |
| `Path()` | pathlib 标准库的路径对象 |
| `load_config()` | 你项目自定义的配置加载函数 |

例如，执行：

```powershell
python scripts/run_tests.py --smoke --out reports/demo
```

那么 `args` 对象中的主要属性为：

```python
args.prepare  # False
args.smoke    # True
args.out      # Path("reports/demo")
```

`cfg` 则是从 `configs/eon.yaml` 中读取并校验后的 Python 字典。

### 5.3 首次模型制品准备

继续阅读真实源码：

```python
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

这段代码就是 Pipeline A 的编排入口。

它先执行数据下载或准备脚本，再判断模型清单是否存在、清单中是否记录 ONNX 制品，以及基线是否已经存在，从而决定是否调用训练、导出和冻结脚本。

其中 `run()` 是你项目自己定义的函数：

```python
def run(*args: str) -> None:
    print("python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)
```

重点理解：

- `*args`：将传入的多个位置参数收集为 tuple。
- `sys.executable`：当前 Python 解释器的实际路径。
- `subprocess.run()`：启动一个子进程并等待执行完成。
- `check=True`：子进程返回非零退出码时抛出异常。

例如：

```python
run("scripts/train_autoencoder.py")
```

本质上相当于使用当前虚拟环境中的 Python 执行：

```powershell
.\.venv\Scripts\python.exe scripts/train_autoencoder.py
```

**工程小巧思：** 使用 `sys.executable` 而不是硬编码 `"python"`，可以避免子进程意外使用其他 Python 环境，导致依赖版本不一致。

使用 `check=True` 则可以避免训练已经失败，但后续程序仍然继续导出和测试。

### 5.4 启动 Pytest

下面是 `run_tests.py` 中组织测试命令的核心部分：

```python
options = [
    "-m", "pytest",
    "-q",
    "--config", "configs/eon.yaml",
    "--results", str(target / "results.json"),
    f"--html={target / 'eon.html'}",
    "--self-contained-html",
    f"--junitxml={target / 'eon.xml'}",
]

# 中间根据 smoke 模式添加测试及覆盖率参数
run(*options)
```

这里的 `options` 是一个 Python List，其中每个字符串对应一个命令行参数。

执行 `run(*options)` 时，Python 会将列表中的元素展开为多个位置参数。

最终相当于运行：

```powershell
python -m pytest -q --config configs/eon.yaml --results reports/results.json --html=reports/eon.html --self-contained-html --junitxml=reports/eon.xml
```

| 参数 | 含义 |
|---|---|
| `-m pytest` | 通过 Python 运行 pytest 模块 |
| `-q` | 减少终端输出 |
| `--config` | 指定测试需求配置 |
| `--results` | 指定结构化 JSON 结果路径 |
| `--html` | 生成可阅读的 HTML 报告 |
| `--self-contained-html` | 将报告相关资源嵌入 HTML |
| `--junitxml` | 生成供 CI 等系统读取的 XML 报告 |

其中 `--config` 和 `--results` 是本项目在 `conftest.py` 中自行注册的参数，并不是 Pytest 默认就拥有的功能。

完整模式还会添加 pytest-cov 参数，统计行覆盖率与分支覆盖率。

## 6. 测试需求如何转化为自动化测试？

这一部分对应爱立信 JD 中非常重要的一句话：

> Transform requirements into reliable and efficient test environments.

将测试需求转化为可靠、高效的测试环境。

你的项目通过 YAML 和 Pytest 实现这件事。

打开 [configs/eon.yaml](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/eon.yaml)。

真实配置节选：

```yaml
task: anomaly
dataset: EON1-Cell-U
model: conv1d
version: v1
device: cpu
backends: [torch, ort]
batch_sizes: [1, 32]

suites: [smoke, accuracy, parity, robustness, performance, regression]

benchmark:
  threads: [1, 2]
  warmup: 20
  iterations: 150
  repeats: 3
```

假设测试人员提出需求：同一个模型需要在不同推理后端、不同 Batch Size、不同线程数下进行性能验证。

如果手动编写测试，就需要重复编写多个相似的用例。

而项目通过 `conftest.py` 中的 `pytest_generate_tests()` 自动生成测试组合。

### 动手理解：动态测试矩阵

改变测试需求，观察自动生成的性能测试组合。打开本课独立 HTML 中的「动态测试矩阵」演示（见文末附件入口）。

默认 Backend 为 torch、ort，Batch Size 为 1、32，CPU 线程数为 1、2。

| Backend | Batch | Threads |
|---|---:|---:|
| torch | 1 | 1 |
| torch | 1 | 2 |
| torch | 32 | 1 |
| torch | 32 | 2 |
| ort | 1 | 1 |
| ort | 1 | 2 |
| ort | 32 | 1 |
| ort | 32 | 2 |

每项性能测试内部再执行3轮实验。新增 Batch 64 和4线程仅用于教学演示。

这就是 Configuration-driven Testing（配置驱动测试）。

项目默认配置下，性能测试会产生8项用例。每项执行3轮 Benchmark，一共进行24轮性能测量。

这部分是第8课的核心内容，现在只需要理解它的作用。

## 7. 为什么要设计 Task、Backend、Test Engine 三层架构？

这是第一节课另一个必须掌握的面试知识点。

假设你的项目没有任何抽象，而是直接将数据处理、模型推理、评估指标和测试全部写在一个函数里面。

那么，当你把异常检测模型替换成 YOLOX 时，可能需要重写大量代码。

因为两类任务存在很大的区别。

| 环节 | EON 异常检测 | YOLOX 目标检测 |
|---|---|---|
| 原始输入 | KPI 时间序列 | 图像 |
| 预处理 | 标准化、滑动窗口 | Resize、Padding |
| 模型输入 | `[B,1,96]` | `[1,3,416,416]` |
| 模型输出 | `[B,1,96]` | `[1,3549,85]` |
| 后处理 | 重构误差、阈值判断 | 解码、NMS、坐标恢复 |
| 评估指标 | F1、Recall | mAP |

但是，它们使用的 PyTorch 和 ONNX Runtime 推理机制并没有本质区别。

因此，你的项目将这些功能分为三层。

```mermaid
flowchart TD
 subgraph E["Test Engine：如何组织测试？"]
  T[Pytest / Hooks / Fixtures / Reports]
 end
 subgraph A["Task Adapter：数据意味着什么？"]
  X[AnomalyDetectionTask：时间序列异常检测]
  Y[ObjectDetectionTask：视觉目标检测]
 end
 subgraph B["Backend：模型如何执行？"]
  P[PyTorchBackend]
  O[ONNXRuntimeBackend]
 end
 E --> A --> B
```

### 7.1 Task Adapter：负责业务语义

源码：`tasks.py`

知道输入是什么、应该怎么预处理、模型输出代表什么，以及应该如何计算业务指标。

它不需要关心具体使用哪个推理框架。

### 7.2 Backend：负责模型执行

源码：`backends.py`

负责加载模型、校验输入输出张量、执行模型推理、管理模型资源。

它不需要知道 KPI A 的业务含义，也不需要理解异常检测阈值或目标检测框的含义。

它们之间通过统一的数据协议交互：

```python
TensorDict = dict[str, np.ndarray]
```

例如：

```python
# EON 模型的输入
{"kpi": ndarray(shape=(2785, 1, 96))}

# YOLOX 模型的输入
{"images": ndarray(shape=(1, 3, 416, 416))}
```

这里的 `ndarray(shape=...)` 是数据结构示意，不是实际可直接执行的数组构造代码。

两种任务虽然数据形状不同，但 Backend 接收到的都是一个命名张量字典。

### 7.3 Test Engine：负责测试组织

源码：`conftest.py`、`tests/`

负责读取测试需求、生成测试用例、准备测试资源、执行测试、收集测试结果。

通过这三层解耦，项目能够复用推理、计时、结果比较和测试编排机制。

这也解释了为什么后续接入 YOLOX 时，没有修改原来 `src/ai_model_testbench/` 和 `tests/` 下的文件，而是新增任务模块与专用测试，并修改共享测试入口。

当然，目前项目并没有实现完全通用的任务插件机制，新增任务仍需要适配工作。这一点面试时也应该如实说明。

## 8. 为什么没有直接使用原来的开源项目？

根据仓库中的 [source_review.md](https://github.com/corefrank/AI-Model-TestBench/blob/main/docs/source_review.md)，项目实际参考了三个主要开源框架。

| 开源项目 | 借鉴的设计 |
|---|---|
| [mini-ai-deploy-pipeline](https://github.com/JafarBanar/mini-ai-deploy-pipeline) | 多后端、模型导出、Benchmark、回归门禁 |
| [pytest-torch](https://github.com/AKJ7/pytest-torch) | 模型契约、自动化测试、Fixtures、Hooks |
| [NVIDIA Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) | 统一推理接口、命名张量、资源生命周期、跨后端比较 |

按照项目中记录的上游版本调研结果，原始 mini-ai-deploy-pipeline 存在以下局限：

| 原项目的局限 | 当前项目的改进 |
|---|---|
| TinyCNN 与图像分类逻辑耦合 | Task Adapter |
| 主要依赖单输入模型 | 命名张量字典与动态维度校验 |
| 权重缺失时可能随机初始化 | 固定模型制品与完整性校验 |
| 基线缺失可能通过门禁 | 缺少基线时拒绝通过 |
| 缺少系统化的数据鲁棒性测试 | Perturbation 与测试矩阵 |
| 缺少结构化故障复现机制 | Fault Injection 与 Replay |

需要注意，你的 P0 项目是参考这些设计思想后重新实现的，而不是直接 Fork 原项目再修改几个参数。以上上游局限来自仓库中的源码调研记录，本课没有独立重新审计这些上游版本。

## 9. 与爱立信 JD 的对应关系

现在我们已经能够建立项目与岗位之间的联系。

| 爱立信岗位要求 | 你的项目对应内容 |
|---|---|
| 理解 AI 算法及模型 | EON、CNN Autoencoder |
| 设计 AI 测试平台 | Task、Backend、Test Engine |
| 自动化数据预处理 | `eon.py`、`tasks.py` |
| 自动化模型加载 | `registry.py`、`resources.py` |
| 编写自动化测试用例 | Pytest、参数化测试 |
| 收集与分析测试结果 | Hooks、Report、Metrics |
| 验证准确性及性能 | Accuracy、Parity、Benchmark |
| 优化测试平台 | Fixture、Pool、Cache |
| 解决技术问题 | Fault Injection、Diagnostics |
| 持续改进测试方法 | Baseline、Regression、CI |

所以这个项目的关键优势不在于单独使用了 PyTorch、ONNX Runtime 或 Pytest，而在于将这些技术组织成了一套完整的 AI 质量验证流程。

## 10. 本节动手实践

建议你现在打开 VS Code，在项目根目录依次执行下面三个任务。

### 实验一：查看 Pytest 收集的测试用例

```powershell
.\.venv\Scripts\python.exe -m pytest --collect-only -q
```

`--collect-only` 表示仅收集测试用例，不实际执行测试函数。

根据当前仓库验收记录，默认 P0 测试共142项：

![142项测试的构成](assets/test-counts.svg)

| 类型 | 数量 |
|---|---:|
| 模型测试 | 64 |
| 缺陷测试 | 40 |
| 单元测试 | 31 |
| 集成测试 | 7 |
| 合计 | 142 |

重点观察是否存在这样的参数化用例：

```text
test_contract[torch-1]
test_contract[torch-32]
test_contract[ort-1]
test_contract[ort-32]
```

它们来自同一个测试函数，而不是四个独立编写的函数。

### 实验二：执行冒烟测试

```powershell
.\.venv\Scripts\python.exe scripts/run_tests.py --smoke --out reports/lesson1
```

Smoke Test（冒烟测试）是为了快速验证系统基本功能是否正常，而不是完整地验证所有性能与业务场景。

本次指定新的报告目录，避免覆盖之前保存的实验结果。

### 实验三：查看测试报告

打开：

```text
reports/lesson1/eon.html
reports/lesson1/results.json
reports/lesson1/eon.xml
```

观察测试名称、测试状态、实际执行时间、模型信息以及测试输出。

本节不要求你理解报告生成源码，只需要亲眼看到整个流程确实能够运行。

## 11. 面试问题与参考回答

> [!question]- Q1：请介绍一下你的项目。
> 这是整个项目最重要的面试题。
>
> **推荐回答（约90秒）：**
>
> 我开展了一个面向 AI 模型的自动化测试与推理性能验证平台项目，主要解决模型在训练、转换和部署过程中，如何系统化验证其正确性、准确性、鲁棒性以及运行性能的问题。
>
> 项目以 Ericsson Research 的 EON 通信网络合成 KPI 数据集为主要业务场景，使用轻量级 CNN Autoencoder 作为被测模型，并支持 PyTorch 和 ONNX Runtime 两种推理后端。
>
> 在架构上，项目将任务适配器、推理后端和测试引擎进行解耦，使用 YAML 描述测试需求，通过 Pytest Hooks 和 Fixtures 实现数据准备、模型加载、测试组合生成和结果收集的自动化。
>
> 在测试能力方面，平台覆盖数据质量、模型契约、准确性、跨后端一致性、鲁棒性、性能以及版本回归，并通过缺陷注入和结构化故障复现验证测试平台的检出能力。
>
> 现有实验中，针对18种预定义独立缺陷，完整平台的检出率由基础方案的55.56%提升至100%；通过 Fixture 和资源缓存机制，在相同54项功能测试条件下，模型加载次数由54次减少到2次，完整测试进程耗时降低14.10%。
>
> 项目采用了 AI 辅助开发，目前我重点进行源码学习、实验复现和独立扩展。

> [!question]- Q2：为什么选择通信网络异常检测作为被测模型？
> 因为通信网络需要持续监控 KPI，异常检测具有明确的通信业务背景，同时可以自然地构造数据缺失、时间戳错误、噪声、分布漂移等测试场景。
>
> EON 提供了公开、可复现的带标签合成数据，因此适合用于验证 AI 测试平台的功能。
>
> 选择轻量级模型则是为了降低训练与测试成本，让平台能够在普通 CPU 环境下反复运行。

> [!question]- Q3：你的项目为什么叫测试平台，而不是一个测试脚本？
> 单一测试脚本通常针对某个具体模型和场景执行固定检查。
>
> 这个项目通过统一推理接口、任务适配器、配置驱动的测试矩阵、资源生命周期管理、质量门禁以及结构化报告，将可复用的测试能力与具体业务模型分离。
>
> 因此，它能够较低成本地扩展到新的模型和测试场景，而不是每次重新编写完整的测试流程。

> [!question]- Q4：为什么需要同时测试 PyTorch 和 ONNX Runtime？
> 模型从训练框架转换到部署框架的过程中，计算图、算子实现和浮点运算方式都可能发生变化。
>
> 因此，除了验证 ONNX 模型能够正常加载，还需要在相同输入条件下比较原始输出、最终预测和业务指标，同时测试推理性能，确认模型转换没有引入不可接受的精度损失或性能退化。

---

## 12. 本节课验收

第一节课掌握情况（0–8项；独立 HTML 中提供动态进度）。

- [ ] 能解释项目的业务背景和通信 KPI
- [ ] 能区分 AI 算法、部署与测试平台开发
- [ ] 能解释训练 Pipeline 与测试 Pipeline 的区别
- [ ] 能画出项目完整的端到端调用流程
- [ ] 能解释 Task、Backend、Test Engine 三层分工
- [ ] 能理解 run_tests.py 如何启动 Pytest
- [ ] 能解释为什么使用 YAML 动态生成测试矩阵
- [ ] 能够脱离材料完成90秒项目介绍

### 考前速记

如果这一节课的内容太多，至少记住下面六句话。

| 关键词 | 必须记住的内容 |
|---|---|
| 项目定位 | AI 模型自动化测试与推理验证平台 |
| 被测对象 | EON 通信异常检测模型、YOLOX-Nano |
| 核心架构 | Task、Backend、Test Engine 解耦 |
| 自动化机制 | YAML + Pytest + Hooks + Fixtures |
| 工程亮点 | 资源复用、缺陷检出、质量门禁、故障复现 |
| 最终目的 | 保证模型正确、可靠、高效地运行 |

本课基于已经读取的实际仓库源码及实验记录，尚未独立重新执行实验。

**下一节课：EON 数据处理与数据质量测试。** 我们将正式进入 `eon.py` 和 `tasks.py` 的源码学习，从原始的8544行 CSV 数据开始，逐步弄懂数据如何变成 `[2785, 1, 96]` 的模型输入，以及如何防止数据泄漏、完成标签对齐和数据质量验证。
