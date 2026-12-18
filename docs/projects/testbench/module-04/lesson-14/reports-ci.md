---
title: 模块四 · 第14课：测试报告、实验设计、CI 与工程贡献
label: 测试报告、实验设计、CI 与工程贡献
order: 1
---
# 模块四 · 第14课：测试报告、实验设计、CI 与工程贡献

这是模块四的最后一课。前面已经学习了如何设计测试、运行模型、检测故障和验证性能，现在需要将这些能力组织成一套可持续运行、可追溯、可验证的工程系统。

已实际读取项目的报告模块、实验脚本、CI 工作流及验收记录。**本次还查询了远程 GitHub Actions，确认最新查询到的 Push 对应的 CPU validation 工作流成功完成。这是对之前“远程 CI 尚未验证”状态的更新。**

| 优先级   | 学习内容                    |
| ----- | ----------------------- |
| P0 核心 | 实验对照设计、自动化测试报告、贡献证明     |
| P1 补充 | GitHub Actions、CI、代码覆盖率 |
| P2 暂缓 | 持续部署、分布式测试平台、生产监控       |

建议学习时间：60～90分钟。

## 1. 项目如何形成完整的自动化测试体系？

首先区分三个关键脚本：

| 脚本                                                                                                                                  | 主要职责                   |
| ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| [`run_tests.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_tests.py?utm_source=chatgpt.com)             | 一键执行测试并生成测试报告          |
| [`run_experiments.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_experiments.py?utm_source=chatgpt.com) | 开展对照实验、重复测量与结果验证       |
| [`summarize.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/summarize.py?utm_source=chatgpt.com)             | 从已有实验结果中生成 CSV、统计指标及图表 |

三者并不是简单的顺序调用关系。

```text
run_tests.py                 run_experiments.py
     │                              │
     │                        多轮对照实验
     │                              │
     └─────────→ Pytest ←───────────┘
                   │                │
             测试报告          原始实验记录
                                    │
                              summarize.py
                                    │
                              CSV、统计、图表
```

其中，`run_tests.py` 面向日常测试；`run_experiments.py` 面向研究和工程对照实验。

例如，当你更新了一段 Backend 代码：

- 想知道修改是否引入错误：运行测试套件。
- 想证明修改是否改善性能：运行对照实验。
- 想展示实验结论：对实验记录进行统计分析。

这三种工作分别回答不同的问题。

## 2. 测试报告是如何生成的？

### 2.1 为什么需要四种不同的报告？

`scripts/run_tests.py` 会执行带有以下参数的 Pytest 命令：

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
```

完整测试还会添加 Coverage（覆盖率）相关参数：

```python
options += [
    "--cov=ai_model_testbench",
    "--cov-branch",
    f"--cov-report=html:{target / 'coverage'}",
    f"--cov-report=json:{target / 'coverage.json'}",
    "--cov-report=term",
]
```

运行后，各种文件承担不同的职责：

| 报告                    | 用途                         |
| --------------------- | -------------------------- |
| `results.json`        | 自定义测试数据、模型指标、实验统计          |
| `eon.html`            | 浏览器查看测试结果                  |
| `eon.xml`             | JUnit XML，供 CI 平台及其他测试工具读取 |
| `coverage.json`       | 程序化分析代码覆盖率                 |
| `coverage/index.html` | 查看每个源码文件哪些代码未被测试覆盖         |
| `summary.json`        | 汇总测试数量、覆盖率等指标              |
| `command.json`        | 保存实际执行的命令                  |

其中 HTML 报告使用 `pytest-html`，覆盖率由 `pytest-cov` 生成，而 `results.json` 是项目自行设计的数据结构。

### 2.2 从测试函数到报告的真实过程

模块三已经学习过这个 Fixture：

```python
@pytest.fixture
def record(request):
    def attach(**values):
        request.node.details = values
    return attach
```

例如准确性测试：

```python
@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])
```

`record()` 将模型的实际指标附加到 Pytest 当前测试节点。

随后，`conftest.py` 中的 `pytest_runtest_makereport()` Hook 会读取这些指标，构建一条测试记录。

以下是从真实验收报告中提取并精简的记录：

```json
{
  "test_id": "tests/model/test_validation.py::test_accuracy[torch]",
  "category": "accuracy",
  "model": "conv1d",
  "version": "v1",
  "backend": "torch",
  "actual": {
    "n": 2785,
    "positives": 33,
    "precision": 0.2976190476,
    "recall": 0.7575757576,
    "f1": 0.4273504274
  },
  "status": "PASS",
  "seconds": 0.1040405
}
```

此外还有 `data_version`、`config_sha`、`thresholds`、`traceback` 和 `reproduce` 等字段。

这就是 Traceability（可追溯性）。

当你看到一个测试结果时，可以进一步追踪：

- 测试的是哪个模型版本？
- 使用了什么数据与配置？
- 实际结果是什么？
- 质量判断规则是什么？
- 如何重新执行这条测试？

### 2.3 `write_report()`：如何生成最终报告？

当整个测试会话结束时，`pytest_sessionfinish()` 会调用：

```python
write_report(
    Path(c.getoption("--results")),
    list(c.rows.values()),
    dict(c.counts),
    c.machine,
    c.bench,
    perf_counter() - c.started,
)
```

[`report.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/report.py?utm_source=chatgpt.com) 再将这些信息统一保存：

```python
statuses = Counter(row["status"] for row in rows)
dump(
    path,
    dict(
        summary={k: statuses[k] for k in [
            "PASS", "FAIL", "SKIP", "ERROR", "XFAIL", "XPASS"
        ]},
        counters=counters,
        environment=env,
        configuration=cfg,
        elapsed_s=elapsed,
        peak_rss_mb=getattr(info, "peak_wset", info.rss) / 2**20,
        tests=rows,
    ),
)
```

`Counter` 用于统计各类结果出现的次数，例如：

```python
Counter(["PASS", "PASS", "FAIL"])
# Counter({"PASS": 2, "FAIL": 1})
```

最终的自定义 JSON 报告分为6个主要部分：

| 字段              | 内容                              |
| --------------- | ------------------------------- |
| `summary`       | 通过、失败、跳过等状态统计                   |
| `counters`      | 模型加载、数据加载、建窗等资源计数               |
| `environment`   | 操作系统、CPU、Python、框架版本、Git Commit |
| `configuration` | 完整测试配置                          |
| `elapsed_s`     | Pytest 配置阶段至会话结束阶段的时间           |
| `tests`         | 每条测试的详细结果                       |

此外还有进程内存指标 `peak_rss_mb`。需要注意：Windows 使用 `peak_wset`，如果平台不提供该字段，源码会退化为读取当前 RSS，不能保证得到真正的峰值内存。

## 3. 实验设计：如何证明资源复用真的提高了效率？

这是本节最重要的部分之一。

之前学习过 Session Fixture、Pool、Cache 和资源复用。但实现缓存机制并不代表已经证明它有效。

需要通过 Controlled Experiment（控制变量实验）验证。

### 3.1 三种真实执行模式

在 [`run_experiments.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_experiments.py?utm_source=chatgpt.com) 中：

```python
SUITES = ["smoke", "accuracy", "parity", "robustness"]
```

选择这四类测试，共54个测试用例。

**Split（分开执行）**

```text
进程1：Smoke      → 独立资源池
进程2：Accuracy   → 独立资源池
进程3：Parity     → 独立资源池
进程4：Robustness → 独立资源池
```

共启动4次 Python/Pytest 进程，每个进程内部可以复用资源。

**Isolated（逐例隔离）**

```text
一个Pytest进程
   ├── Test 1 → 创建资源 → 执行 → 释放资源
   ├── Test 2 → 创建资源 → 执行 → 释放资源
   └── ...
```

通过 `--isolated` 禁用跨测试用例的资源复用。

**Shared（资源共享）**

```text
一个Pytest进程
   ├── 创建共享Resources
   ├── Test 1 ──→ 复用Resources
   ├── Test 2 ──→ 复用Resources
   ├── ...
   └── 会话结束 → 释放Resources
```

Isolated 与 Shared 的对照最能体现资源复用机制本身的效果，因为两者都是单进程运行。

### 3.2 为什么实验需要交替执行顺序？

真实源码：

```python
for i in range(3):
    for name in (
        ["isolated", "shared"] if i % 2 == 0
        else ["shared", "isolated"]
    ):
        options = ["tests/model", "-m", " or ".join(SUITES)]
        if name == "isolated":
            options += ["--isolated"]
        collect(name, [execute(root, f"{name}-{i}", options)])
```

也就是：

| 轮次  | 运行顺序              |
| --- | ----------------- |
| 第1轮 | Isolated → Shared |
| 第2轮 | Shared → Isolated |
| 第3轮 | Isolated → Shared |

如果每次都先运行 Isolated，再运行 Shared，后者可能受益于操作系统文件缓存等因素。

通过交替顺序可以减少固定执行顺序造成的偏差，虽然不能完全消除所有环境波动。

### 3.3 如何证明两种模式执行了完全相同的测试？

这是该实验最严谨的设计之一。

```python
for run in items:
    counters.update(run["counters"])
    for row in run["tests"]:
        assert row["test_id"] not in sig
        sig[row["test_id"]] = (
            row["status"],
            row["actual"]
        )
```

将每次实验的测试 ID、状态和实际指标组织成字典，作为实验结果的 Signature（签名）。

例如：

```python
sig = {
    "test_accuracy[torch]": ("PASS", {"f1": 0.42735}),
    "test_accuracy[ort]": ("PASS", {"f1": 0.42735}),
}
```

然后检查：

```python
if (
    not sig
    or sig != signatures[0]
    or counters["windows"] != modes[0]["windows"]):
    raise ValueError("execution populations or metrics differ")
```

这保证了：

1. 测试用例集合一致。
2. 每条测试的执行状态一致。
3. 每条测试记录的实际指标一致。
4. 业务评估窗口数量一致。

所以不能通过减少测试内容来获得虚假的性能提升。

### 3.4 实际实验结果

来源：[`efficiency.csv`](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/efficiency.csv?utm_source=chatgpt.com)。

| 指标            | Isolated | Shared |
| ------------- | -------- | ------ |
| 测试用例数量        | 54       | 54     |
| 累计评估窗口        | 203020   | 203020 |
| 模型加载次数        | 54       | 2      |
| CSV 加载与初始建窗次数 | 54       | 1      |
| 额外扰动建窗次数      | 40       | 40     |

资源计数反映出共享模式减少了重复准备工作。

### 相同54项测试的执行时间对比

| 计时范围 | Isolated | Shared | 降幅 |
|---|---|---|---|
| **Pytest 会话耗时** | 2.9465 s | 1.8394 s | **降低 37.57%** |
| **完整 Python 进程耗时** | 7.2303 s | 6.2106 s | **降低 14.10%** |

均为三轮实验的中位时间，同一指标内以 Isolated 为比较基准。

为什么两个下降比例不同？

- `pytest_s` 从 Pytest 配置阶段开始计时，不包含此前的解释器启动和部分库导入时间。
- `wall_s` 由外部脚本测量子进程的完整运行时间。

真实外部计时源码：

```python
start = perf_counter()
proc = subprocess.run(
    [sys.executable, *args],
    stdout=log,
    stderr=subprocess.STDOUT)
duration = perf_counter() - start
```

其中 `stdout=log` 将标准输出写入日志文件，`stderr=subprocess.STDOUT` 将错误输出合并到同一日志中。

所以，**37.57% 是 Pytest 会话耗时下降，14.10% 才是完整测试进程耗时下降。**

还有两个重要限制：

- CSV 解析次数减少不代表文件只被读取一次，因为 `fingerprint()` 仍需读取文件内容计算哈希。
- Split 仅执行过一次完整对照，记录的18.863秒主要还受到多次解释器启动与库导入影响，不宜与 Shared 的三轮中位数作过强的因果推断。

## 4. Coverage（代码覆盖率）与实验汇总

### 4.1 行覆盖率与分支覆盖率有什么区别？

假设一段代码：

```python
def validate(x):
    if x > 0:
        return "valid"
    return "invalid"
```

如果只测试 `x=1`，那么只执行了 `if` 为真的路径；只有继续测试 `x=-1` 等不满足条件的输入，才覆盖另一个分支。

行覆盖率衡量代码中有多少可执行语句被测试执行过，分支覆盖率则进一步衡量不同控制流分支是否被执行过。

真实验收结果：

| 指标 | 覆盖率 | 已覆盖 / 总量 |
|---|---|---|
| 行覆盖率 | **97.82%** | 762 / 779 |
| 分支覆盖率 | **93.69%** | 193 / 206 |

142项测试的组成如下：

020406080模型测试故障测试单元测试集成测试

但需要注意：Coverage 不等于测试正确率，更不是模型准确率。即使代码达到100%覆盖率，也可能存在没有被断言发现的缺陷。

且上述覆盖率仅针对 `ai_model_testbench` 核心包，不包含所有脚本、`conftest.py` 和视觉扩展。

### 4.2 如何利用覆盖率报告继续改进项目？

我实际检查了 [`coverage.json`](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/acceptance/coverage.json?utm_source=chatgpt.com)。

其中 `evaluation.py` 尚未覆盖的行包括：

- 第71行：Baseline 不兼容时抛出异常。
- 第74行：Baseline 原始输出文件的 SHA256 校验失败时抛出异常。

这就是适合你亲自新增测试的地方。

例如，在单元测试中增加：

```python
def test_incompatible_benchmark(cfg):
    cfg["benchmark"]["iterations"] += 1
    with pytest.raises(ValueError, match="incompatible baseline"):
        check_version(cfg, "ort", False)
```

运行前应保证原有 Baseline 与默认配置兼容。

这样可以真正补充一条当前未覆盖的执行路径，而不是为了增加测试数量重复编写相似用例。

这段代码是建议新增的练习，尚未写入仓库或执行验证。

### 4.3 `summarize.py` 为什么要与测试执行分离？

真实源码：

```python
def save(name, records):
    df = pd.DataFrame(records)
    df.to_csv(tables / f"{name}.csv", index=False)
    return df
```

例如 Benchmark 汇总：

```python
roll = perf.groupby(["engine", "batch", "threads"]).agg({
    "e2e_p95": ["min", "median", "max"],
    "throughput": ["min", "median", "max"],
    "rss_mb": ["max"]})
```

`groupby()` 按照 Backend、Batch Size、线程数进行分组，`agg()` 再对各组计算最大值、最小值及中位数。

脚本可以直接从已有实验 JSON 生成：

```text
summaries/
├── accuracy.csv
├── parity.csv
├── benchmark.csv
├── benchmark_range.csv
├── efficiency.csv
├── faults.csv
├── replay.csv
├── robustness.csv
└── coverage.csv
```

不需要重新加载 AI 模型并执行推理。

另外，项目将正式性能测量保存在独立的 `timing.json` 中，而不是直接采用启用了覆盖率插桩的测试耗时。这可以减少 Coverage 对性能测量的干扰。

## 5. GitHub Actions 与 CI：如何实现自动质量验证？

### 5.1 CI/CD 是什么？

| 概念                                           | 含义                   |
| -------------------------------------------- | -------------------- |
| CI（Continuous Integration，持续集成）              | 代码发生变化后自动构建、检查和运行测试  |
| CD（Continuous Delivery / Deployment，持续交付或部署） | 将通过检查的版本自动交付或部署到目标环境 |

你的项目已经实现了 CI 工作流，但没有实现完整的自动上线部署流程。

### 5.2 阅读真实 CI 配置

源码：[`.github/workflows/ci.yml`](https://github.com/corefrank/AI-Model-TestBench/blob/main/.github/workflows/ci.yml?utm_source=chatgpt.com)。

```yaml
name: CPU validation
on: [push, pull_request, workflow_dispatch]

permissions:
  contents: read

jobs:
  matrix:
    runs-on: ubuntu-latest
    timeout-minutes: 15
```

这意味着 GitHub Actions 可以在以下事件发生后触发：

- `push`：代码提交并推送至远程仓库。
- `pull_request`：Pull Request 相关事件。
- `workflow_dispatch`：手动触发工作流。

`runs-on: ubuntu-latest` 指定执行任务的 Runner（运行环境）。

这里的 `matrix` 只是 Job 名称，当前配置并没有使用 `strategy.matrix` 构建多操作系统或多 Python 版本的测试矩阵。

具体执行流程如下：

1. Checkout：获取仓库代码
2. 安装 Python 3.12 和 CPU 版本 PyTorch
3. 安装项目及开发测试依赖
4. Ruff 静态代码检查与格式检查
5. 下载数据、训练模型、导出 ONNX
6. 生成 Baseline
7. 执行 Pytest 和覆盖率统计
8. 上传测试报告 Artifact

### 5.3 为什么 CI 排除了性能和回归测试？

真实配置中的测试命令：

```bash
python -m pytest -q -m "not performance and not regression" \
  --cov=ai_model_testbench --cov-branch --cov-report=term \
  --html=reports/ci.html --self-contained-html \
  --junitxml=reports/ci.xml
```

这里排除的是被标记为 `performance` 和 `regression` 的10个独立测试用例。

其中一个重要原因是共享 Runner 的性能环境具有不确定性，不适宜直接作为严格的相对延迟门禁。

不过，故障测试和发布集成测试本身仍包含部分性能探针及回归验证逻辑，因此不能理解为 CI 完全不执行任何性能或版本检查。

另一个重要局限是：当前 CI 每次重新训练模型并生成 Baseline，没有将上一个正式发布版本的 Baseline 作为跨提交回归基准。

### 5.4 远程 CI 的真实运行情况

本次通过 GitHub Actions 运行记录进一步验证了 `main` 分支提交 `148e887` 对应的工作流。

**CPU validation**

Success

GitHub Actions · 2026年12月15日

| 指标 | 结果 |
|---|---|
| 通过 | **132** |
| 未选中 | **10** |
| Pytest 耗时 | **13.51 s** |

所有 Job 步骤成功，测试报告 Artifact 已成功上传。

[查看实际运行记录](https://github.com/corefrank/AI-Model-TestBench/actions/runs/49498538584?utm_source=chatgpt.com)

因此，现在可以确认项目的远程 CPU CI 已经实际运行成功。

但132项远程测试通过不能等同于本地142项完整测试通过；而且目前工作流没有配置明确的最低覆盖率门禁，也没有验证 Docker 镜像构建与运行。

## 6. 项目综合总结：如何体现真正的工程价值？

至此，AI Model TestBench 的核心架构已经全部串联起来。

```text
数据与模型制品
       ↓
Task Adapter          业务处理与评价
       ↓
Inference Backend     多后端推理
       ↓
Test Engine           测试编排与资源管理
       ↓
 ┌─────┼─────┐
正确性  性能  回归与故障
 └─────┼─────┘
       ↓
报告、诊断、自动复现
       ↓
实验验证与持续集成
```

项目最值得理解和掌握的工程能力，可以归纳为以下五项。

| 工程能力          | 实际验证结果                          |
| ------------- | ------------------------------- |
| 测试框架与资源生命周期管理 | 模型加载54→2，Pytest 会话耗时降低37.57%    |
| 缺陷检出与自动复现     | 18类受控故障检出率55.56%→100%，18/18复现成功 |
| 跨后端数值一致性      | 2785个测试窗口判决一致率100%              |
| 推理性能验证        | CPU 单线程、Batch 1端到端 P95降低70.02%  |
| 自动化质量保障       | 本地核心测试142项通过，远程 CI 132项通过       |

这些数据的价值来自可核实的源码、对照实验与原始记录，而不是简历上的数字本身。

### 如何将项目转化为自己的实际能力？

根据仓库中 [`contributions.md`](https://github.com/corefrank/AI-Model-TestBench/blob/main/docs/contributions.md?utm_source=chatgpt.com) 记载，当前项目的目标、优先级与开发任务由你制定，代码实现和初始实验主要由 Codex 辅助完成。

因此，完成源码学习之后，建议优先进行以下四项独立实战。

| 优先级 | 独立实战                      | 验证目标           | 建议时间 |
| --- | ------------------------- | -------------- | ---- |
| P0  | 修改 Benchmark 参数并重新运行      | 能解释和复现性能实验     | 30分钟 |
| P0  | 新增 F19 故障                 | 能独立扩展检测与复现框架   | 45分钟 |
| P0  | 补充 Baseline 兼容性测试         | 能主动发现并修复测试覆盖缺口 | 30分钟 |
| P0  | 重跑 Isolated 和 Shared 对照实验 | 能证明资源管理机制的有效性  | 30分钟 |

这些练习比继续增加复杂功能更重要。完成后，你才有事实依据说明哪些代码是自己理解、复核、修改、调试和验证过的。

### 项目综合技术问答速记

**Q1：为什么采用 Task、Backend 和 Test Engine 三层架构？**

为了分离具体 AI 业务、推理框架和测试执行逻辑。增加新的模型任务或推理后端时，可以复用测试编排、性能统计与报告生成能力。

**Q2：项目怎样保证资源复用没有改变测试结果？**

通过文件与配置指纹控制缓存失效，结合只读数组、配置复制和模型状态检查降低测试之间的状态污染，并在对照实验中验证测试 ID、状态、实际指标及业务窗口数量一致。

**Q3：项目如何防止新模型引入质量退化？**

冻结参考版本的原始输出和质量指标，验证新旧版本的兼容性，再通过准确性、鲁棒性、输出误差及可选延迟门禁执行回归测试。

**Q4：如何证明测试平台确实具有故障检测能力？**

通过受控故障注入与正常对照实验，在相同故障集合上比较基础和完整检测策略，并通过失败制品和确定性再生成验证复现能力。

**模块四已经完成。**

到目前为止，模块一至模块四共14节课已经覆盖 EON 主项目从训练、模型部署、自动化测试到性能评估与工程质量保障的完整技术链路。

本课读取并验证了真实仓库、历史实验记录和远程 CI 运行日志，未修改或重新运行仓库代码；建议新增的测试仍需独立实践验证。
