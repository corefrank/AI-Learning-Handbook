---
title: 模块四 · 第13课：Fault Injection、缺陷诊断与自动复现
label: Fault Injection、缺陷诊断与自动复现
order: 1
---
# 模块四 · 第13课：Fault Injection、缺陷诊断与自动复现

已实际读取 `faults.py`、`diagnostics.py`、`conftest.py`、`test_detection.py`、`test_reproduction.py` 和原始实验记录。

本节的核心目标是理解：**测试平台除了测试 AI 模型本身，还需要验证自身是否真的具有发现缺陷、定位故障和复现故障的能力。**

| 优先级   | 学习内容                       |
| ----- | -------------------------- |
| P0 核心 | 故障注入、检测策略、故障测试编排、自动复现      |
| P1 补充 | Mock、故障分类、Failure Artifact |
| P2 暂缓 | 分布式混沌工程、自动根因分析             |

建议学习时间：60～90分钟。

## 1. Fault Injection（故障注入）是什么？

假设一个测试平台运行了100次测试，每次都显示 PASS。

这能说明平台具有很好的故障检测能力吗？

不能。

因为可能所有被测试的模型恰好都是正常的，也可能测试平台根本没有能力发现某些故障。

为了验证测试平台自身的有效性，可以主动制造一个已知缺陷，例如：

- 删除数据列。
- 修改模型权重。
- 让 ONNX Runtime 输出错误结果。
- 人为增加推理延迟。

然后检查测试平台能否发现这些缺陷。

这就是 Fault Injection（故障注入）。

|      | 普通负向测试            | 本项目的故障注入实验               |
| ---- | ----------------- | ------------------------ |
| 主要目标 | 验证错误输入得到正确处理      | 验证测试体系能否检出人为制造的故障        |
| 例子   | 传入 float64，预期抛出异常 | 修改运行中的推理输出，比较两种测试策略的检出能力 |
| 结果   | 单项测试是否通过          | 检出率、漏检、误拦截、分类和复现结果       |

二者并不是完全互斥的。你的故障注入实验本身就是由一组负向测试和正常对照实验组成。

项目的故障测试架构：

```text
inject()         创建人为故障
    ↓
exercise()       执行测试检查
    ↓
trial()          捕获异常与检测结果
    ├── classify()  故障分类
    └── capture()   保存失败制品
           ↓
       replay()     自动复现
```

核心源码集中在两个文件中：

- [`faults.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/faults.py?utm_source=chatgpt.com)：注入、执行和检测故障。
- [`diagnostics.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/diagnostics.py?utm_source=chatgpt.com)：分类、保存与复现。

## 2. `inject()`：如何构造18类故障？

[`faults.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/faults.py?utm_source=chatgpt.com) 中通过一个字典定义故障库。

```python
CASES = {
    "F01": ("missing KPI column", "schema"),
    "F02": ("insert NaN", "finite"),
    "F03": ("swap timestamps", "order"),    # ...
    "F11": ("offset ORT output", "parity"),    # ...
    "F18": ("file as parent", "report"),
}
CONTROLS = {"C01": 1, "C02": 8, "C03": 32}
```

每个故障都有：

- 故障 ID，例如 `F11`。
- 故障定义，例如修改 ORT 输出。
- 预期故障分类，例如 `parity`。

此外还有3个正常对照（Clean Control），Batch Size 分别为1、8、32。

### 2.1 项目真实的18类故障

| ID  | 注入方法            | 预期分类      | 基础检查检出 |
| --- | --------------- | --------- | ------ |
| F01 | 删除 KPI 列        | schema    | 是      |
| F02 | 插入 NaN          | finite    | 是      |
| F03 | 交换相邻时间戳         | order     | 否      |
| F04 | 复制一行覆盖下一行       | duplicate | 否      |
| F05 | 标准化均值偏移         | scaler    | 否      |
| F06 | 拟合集与校准集重叠       | split     | 否      |
| F07 | 截断模型权重文件        | integrity | 是      |
| F08 | 修改卷积层权重形状       | structure | 是      |
| F09 | 将输入转为 float64   | dtype     | 是      |
| F10 | 输入窗口减少一个时间步     | shape     | 是      |
| F11 | ORT 输出增加0.01    | parity    | 否      |
| F12 | 异常阈值设置为0        | threshold | 是      |
| F13 | 推理人为延迟10 ms     | latency   | 否      |
| F14 | 模拟 Provider 不可用 | provider  | 是      |
| F15 | 指向不存在的 Baseline | baseline  | 否      |
| F16 | 写入错误的 YAML 语法   | config    | 是      |
| F17 | 推理执行时抛出异常       | inference | 是      |
| F18 | 使用普通文件占用报告父目录路径 | report    | 否      |

完整检测策略检出了以上全部18类故障。

### 2.2 `Scenario`：保存一次故障实验的状态

源码使用 `@dataclass` 定义 `Scenario`。

```python
@dataclass
class Scenario:
    cfg: dict
    reg: Registry
    meta: dict
    parts: tuple
    frame: object
    folder: Path
    batch: int
    mode: str
    baseline: Path
    destination: Path
    stage: str = "prepare"
    inputs: dict | None = None
```

`@dataclass` 可以根据这些字段自动生成构造方法等常用方法，避免手动编写冗长的 `__init__()`。

你可以将这个类理解为一次故障实验的上下文对象。

尤其需要理解三个属性：

| 属性       | 用途                                |
| -------- | --------------------------------- |
| `mode`   | 记录运行时需要施加的故障方式，如 `offset`、`sleep` |
| `stage`  | 记录当前运行到哪个测试阶段                     |
| `inputs` | 保存实际推理输入，供故障诊断使用                  |

例如：

```python
s.stage = "inference"
s.inputs = {"kpi": x}
```

如果程序在此时抛出异常，就有机会知道故障发生在哪个阶段，以及当时使用了什么输入。

### 2.3 如何保证故障注入不破坏真实模型？

真实源码：

```python
source = Registry(cfg)
reg = Registry(cfg, folder / "models")
shutil.copytree(source.root, reg.root)
meta = reg.metadata()
```

`shutil.copytree()` 用于递归复制整个目录。

因此，涉及模型文件的故障注入操作会作用于实验目录中的私有副本，而不是原始模型制品。

例如 F07：

```python
elif case == "F07":
    reg.path("torch").write_bytes(b"truncated")
```

它将私有权重文件替换为不完整的字节内容。

随后 `Registry.path("torch")` 再次读取文件时，SHA256 校验失败，从而检出模型制品损坏。

F08 则更加巧妙：

```python
elif case == "F08":
    path = reg.path("torch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    state["encoder.0.weight"] = state["encoder.0.weight"][:1]
    torch.save(state, path)
    reg.record(meta, "torch", path)
```

第一层卷积权重原本具有 `[8, 1, 5]` 的形状，修改后成为 `[1, 1, 5]`。

但这里还重新计算并记录了 SHA256。

为什么？

因为如果不更新 SHA256，文件会在完整性校验阶段就被拒绝，根本无法检验神经网络结构检查的有效性。

重新计算哈希后，文件完整性检查能够通过，但 `load_state_dict(strict=True)` 仍会因为参数形状不兼容而报错。

**F07 检查制品完整性，F08 检查模型结构正确性。两者测试的是不同的防线。**

## 3. `exercise()`：Basic Checks 与 Full Checks

为什么基础方案只能检出10种故障，而完整方案能够检出18种？

主要原因是两种方案执行的检查范围不同。

| 检查内容                | Basic | Full |
| ------------------- | ----- | ---- |
| 配置解析                | ✓     | ✓    |
| 数据预处理               | ✓     | ✓    |
| checkpoint 和 ORT 加载 | ✓     | ✓    |
| 输入输出契约检查            | ✓     | ✓    |
| 小批量推理及全量准确性         | ✓     | ✓    |
| 完整数据质量验证            | —     | ✓    |
| 数据划分及标准化参数校验        | —     | ✓    |
| 跨后端数值与判决一致性         | —     | ✓    |
| Baseline 存在性        | —     | ✓    |
| 延迟探针                | —     | ✓    |
| 报告写入检查              | —     | ✓    |

### 3.1 Mock：如何在不修改 Backend 源码的情况下制造故障？

以 F11 为例，项目使用 Python 标准库的 `unittest.mock`。

```python
from unittest.mock import patch
```

真实源码节选：

```python
candidate = stack.enter_context(backend("ort", s.reg))
original = candidate.run
def mutated(feed):
    if s.mode == "sleep":
        time.sleep(0.01)
    if s.mode == "raise":
        raise RuntimeError("execution aborted")
    outputs = original(feed)
    if s.mode == "offset":
        outputs["reconstruction"] += 0.01
    return outputsstack.enter_context(
    patch.object(candidate, "run", side_effect=mutated))
```

重点理解 `patch.object()`。

它可以临时替换某个对象的属性或方法。

```python
patch.object(candidate, "run", side_effect=mutated)
```

含义是：在上下文有效期间，每当程序调用 `candidate.run()`，就改为执行 `mutated()`。

但 `original` 提前保存了真实的 `candidate.run` 方法，因此在 `mutated()` 内部仍然可以调用原有推理逻辑，再修改输出。

真实调用关系：

```text
candidate.infer(x)
    ↓
check(x)                  输入检查
    ↓
candidate.run(x)          被Mock替换
    ↓
mutated(x)
    ├── original(x)       真实ORT推理
    └── 输出增加0.01
    ↓
check(y)                  输出契约检查
    ↓
return y
```

为什么输出契约检查没有发现 F11？

因为修改后的输出仍然具有正确的：

- Tensor 名称。
- 数据类型。
- Shape。
- 有限数值。

它在形式上完全合法，错误发生在数值层面。

### 3.2 F11：为什么模型输出错了，准确性反而提高了？

我读取了 F11 的真实原始实验记录：

| 指标     | 正常模型    | F11 注入后 |
| ------ | ------- | ------- |
| F1     | 0.42735 | 0.43103 |
| Recall | 0.75758 | 0.75758 |

故障后的 F1 甚至略有提高。

这是因为重构输出增加0.01后，异常评分产生变化，部分样本的异常判决也随之变化，碰巧使当前测试集上的 F1 略微上升。

但这不代表该模型输出是正确的。

Full Checks 会额外比较 PyTorch 与 ORT：

```python
if full:
    s.stage = "parity"
    other = ref.infer(x)
    a, b = [
        task.postprocess(x, v)[1]
        for v in (other, out)
    ]
    quality.parity(
        compare(other, out, cfg["policy"])
        | dict(agreement=float(np.mean(a == b))),
        cfg["policy"]
    )
```

真实报错：

```text
max_abs: 0.010001182556152344 outside max 1e-05
```

误差超过允许阈值约1000倍。

**这是为什么不能只依赖 F1 等业务指标检查模型质量。**

### 3.3 F13：如何检出性能退化？

另一种运行时故障：

```python
if s.mode == "sleep":
    time.sleep(0.01)
```

这会使原本正常的推理调用额外等待约10 ms 或更长时间。

完整方案会执行12次单窗口推理，并计算中位耗时：

```python
for _ in range(12):
    start = time.perf_counter_ns()
    candidate.infer(one)
    times.append((time.perf_counter_ns() - start) / 1e6)
result["median_ms"] = float(np.median(times))
```

允许的延迟上限是：

```python
max(1.0, base["p95_ms"] * (1 + cfg["policy"]["max_p95_growth"]))
```

这里至少允许1 ms 的探针延迟，以减轻对细小计时波动的敏感性。

需要注意，这个探针测量的是 `infer()` 的中位耗时，并非上一课正式版本回归中同口径的 E2E P95。它主要用于验证明显的人工性能故障能否被检测到。

## 4. `trial()`：故障捕获、阶段定位与分类

### 4.1 如何判断是否发生故障？

`trial()` 将注入和执行分开：

```python
s = inject(case, cfg, folder)
# result 初始化省略
try:
    result["metrics"] = exercise(s, full)
except Exception as exc:
    result.update(
        detected=True,
        stage=s.stage,
        error=str(exc),
        exception=type(exc).__name__,
        trace=traceback.format_exc(),
    )
```

假设执行 F11 时发生 `GateError`，则记录的结果包含：

```python
{
    "detected": True,
    "stage": "parity",
    "exception": "GateError",
    "error": "max_abs: 0.010001182556152344 outside max 1e-05",
    "trace": "完整异常堆栈..."}
```

几个 API 的含义：

| API                      | 返回结果                 |
| ------------------------ | -------------------- |
| `str(exc)`               | 异常的具体错误信息            |
| `type(exc).__name__`     | 异常类名称，例如 `GateError` |
| `traceback.format_exc()` | 包含调用链和出错位置的异常堆栈字符串   |

为什么 `inject()` 放在 `try` 外面？

因为如果故障尚未成功构造，注入准备过程本身就报错了，这不能算作测试平台成功检出故障。

### 4.2 `classify()` 如何定位故障？

[`diagnostics.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/diagnostics.py?utm_source=chatgpt.com) 的分类机制本质上是规则匹配。

真实源码节选：

```python
rules = {
    "data": {
        "schema": "schema",
        "nonfinite": "finite",
        "duplicate": "duplicate",
        "timestamp": "order",
        "scaler": "scaler",
        "split": "split",
        "threshold": "threshold",
    },
    "checkpoint": {
        "SHA256": "integrity",
        "size mismatch": "structure"
    },
    "inference": {
        "dtype": "dtype",
        "shape": "shape",
        "rank": "shape"
    },
}
```

分类逻辑：

```python
for pattern, label in rules.get(stage, {}).items():
    if pattern in error:
        return label
return stage or "unknown"
```

例如：

```python
classify("checkpoint", "SHA256 mismatch")
# 返回 "integrity"
classify("checkpoint", "size mismatch...")
# 返回 "structure"
classify("inference", "kpi dtype expected float32")
# 返回 "dtype"
```

分类器只根据执行阶段与错误文本进行分类，并没有直接将 F01、F02 等故障 ID 作为分类输入。

然后 `trial()` 根据实际分类和预期分类进行验证：

```python
result.update(
    classification=label,
    located=label == result["expected"],
    missed=bool(result["injected"] and not result["detected"]),
)
```

需要区分：

- `detected`：是否发现异常。
- `classification`：异常属于哪一类。
- `located`：分类是否与预期相符。
- `missed`：已经注入故障，但未检测到。

这里的定位主要指阶段和故障类别定位，并不是自动找到任意代码缺陷的根因。

### 4.3 如何验证完整方案确实更有效？

[`tests/faults/test_detection.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/faults/test_detection.py?utm_source=chatgpt.com) 的核心源码：

```python
@pytest.mark.parametrize("case", [*CASES, *CONTROLS])
def test_detection(case, cfg, tmp_path, record, pytestconfig):
    reg = Registry(cfg)
    before = reg.metadata()
    basic = trial(case, cfg, tmp_path / "basic", False)
    full = trial(
        case, cfg, tmp_path / "full", True,
        Path(pytestconfig.getoption("--failure-dir")) / case
    )
    record(basic=basic, full=full)
    assert full["detected"] == (case in CASES), full
    assert full["located"], full
    if case in CONTROLS:
        assert not basic["detected"]
    assert reg.metadata() == before
    reg.path("torch")
    reg.path("ort")
```

对于每个故障 ID，分别在独立目录运行 Basic 和 Full 检查。

最后还会验证原始模型清单未被修改，并重新执行原始权重和 ONNX 文件的哈希校验。

历史实验结果来自 [`faults.csv`](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/faults.csv?utm_source=chatgpt.com)：

### 同一组18类受控故障的检出结果

| 策略 | 检出率 | 检出 / 漏检 |
|---|---|---|
| **Basic Checks** | **55.56%** | 10/18检出 · 8项漏检 |
| **Full Checks** | **100.00%** | 18/18检出 · 0项漏检 |

检出 · 漏检

| 指标      | Basic  | Full  |
| ------- | ------ | ----- |
| 检出数     | 10/18  | 18/18 |
| 检出率     | 55.56% | 100%  |
| 漏检数     | 8      | 0     |
| 正常样本误拦截 | 0/3    | 0/3   |

检出率提升了44.44个百分点。

为什么正常对照重要？

因为一个无论输入是否正常都抛出异常的检测器，也可能实现18/18的故障检出，但它显然没有实际价值。

正常对照用于验证平台不会无条件地拒绝所有模型。不过，这里只有3个不同探测批量的正常对照，不能据此推断生产环境的误报率为0。

## 5. Failure Artifact（失败制品）与 Failure Replay（故障复现）

### 5.1 为什么仅保存错误日志还不够？

假设测试发现以下问题：

```text
ValueError: kpi shape ...
```

如果没有模型版本、运行配置和实际输入，就很难知道其他人如何再次触发这个异常。

因此，项目为受控故障保存失败制品：

```text
reports/failures/F11/
├── failure.json    # 故障信息、配置、模型清单、哈希及复现命令
├── input.npz       # 相关输入数据
└── replay.json     # 执行复现脚本后产生的结果
```

在 `diagnostics.py` 中：

```python
def capture(s, folder: Path) -> str:
    if s.inputs is not None:
        values = s.inputs
    else:
        values = {
            "timestamps": s.frame.Timestamp.to_numpy(),
            "data": s.frame.iloc[:, 1:].to_numpy(),
            "fit": s.parts[0].index.to_numpy(),
            "cal": s.parts[1].index.to_numpy(),
        }
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "input.npz", **values)
    return digest((folder / "input.npz").read_bytes())
```

这里考虑了两种情况：

- **推理阶段失败：** 可以保存已经构造的模型输入。
- **数据验证或预处理之前失败：** 模型输入还没有生成，因此保存故障数据表的相关内容及分区索引。

### 5.2 `replay()` 如何实现故障复现？

真实源码节选：

```python
event = read(bundle / "failure.json")
cfg = event["config"]
if Registry(cfg).metadata() != event["manifest"]:
    raise ValueError("changed manifest")
if digest((bundle / "input.npz").read_bytes()) != event["input_sha"]:
    raise ValueError("changed failure input")
with tempfile.TemporaryDirectory() as tmp:
    result = trial(
        event["case"], cfg, Path(tmp) / "work",
        True, Path(tmp) / "new"
    )
match = all(
    event.get(k) == result.get(k)
    for k in (
        "stage", "exception", "classification",
        "input_sha", "config_hash"
    ))
```

整个过程：

```text
读取 failure.json
    ↓
检查模型 Manifest 和输入文件哈希
    ↓
创建独立临时目录
    ↓
按照原有配置重新构造相同故障
    ↓
重新运行完整检测流程
    ↓
比较阶段、异常类型、分类、输入与配置哈希
    ↓
判断是否复现成功
```

一个非常重要的细节：

**当前项目不是直接加载保存的** `input.npz` **并送入模型重放，而是依据故障 ID、原始制品和配置重新生成故障场景。**

保存的 NPZ 用于记录输入并验证完整性。

因此，这是 Deterministic Regeneration（确定性再生成）机制，适合复现已定义的受控故障，但无法精确重放任意生产环境异常或 CPU 调度抖动。

### 5.3 普通 Pytest 测试失败也会自动保存信息吗？

会，但使用的是另一套机制。

`conftest.py` 中的 `pytest_runtest_makereport()` 会在 `report.failed` 时保存：

- `nodeid` 和复现命令。
- 错误信息和异常堆栈。
- 测试配置与运行环境。
- 如果存在 `bench` Fixture，则保存其干净输入 `clean.npz`。

需要区分这两种失败制品：

|      | 故障注入制品                    | 普通 Pytest 失败制品                   |
| ---- | ------------------------- | -------------------------------- |
| 创建时机 | 受控故障被成功检出                 | 测试用例实际失败                         |
| 保存位置 | `reports/failures/F11/` 等 | `reports/failures/` 下按测试 ID 哈希命名 |
| 复现方式 | `replay()` 重新构造故障         | 根据记录的命令重新运行 Pytest               |
| 环境信息 | 详细总报告另有记录                 | Failure JSON 直接包含环境              |

故障注入实验中的异常是预期异常，整个 Pytest 用例可能仍然 PASS，因此需要单独的 `capture()` 机制保存故障制品。

### 5.4 真实复现结果

[`replay.csv`](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/replay.csv?utm_source=chatgpt.com) 记载：

| 指标          | 历史实验结果        |
| ----------- | ------------- |
| 自动复现成功      | 18/18         |
| 复现耗时中位数     | 约0.101 s      |
| 复现耗时范围      | 0.084～0.367 s |
| 故障分类函数耗时中位数 | 0.00805 ms    |

其中分类函数耗时只包含规则匹配过程；复现耗时包括临时环境重建和重新执行检测，但不包括 Python 解释器启动时间。

没有测量人工故障定位时间，所以不能声称将人工定位时间从几分钟缩短到几毫秒。

## 6. 独立复现与新增故障实战

### 6.1 运行全部故障测试

```bash
python -m pytest tests/faults -v
```

该目录实际包含40个测试：

| 测试文件                                    | 数量 |
| --------------------------------------- | -- |
| `test_detection.py`：18个故障 + 3个正常对照      | 21 |
| `test_reproduction.py`：18个复现 + 1个输入篡改检查 | 19 |

只运行 F11 检测：

```bash
python -m pytest "tests/faults/test_detection.py::test_detection[F11]" -v
```

然后通过生成的失败制品执行复现：

```bash
python scripts/reproduce_failure.py --case F11
```

### 6.2 练习：独立设计第19种故障

**任务：** 让 ONNX Runtime 返回的重构张量包含 NaN，并验证测试平台能否检出。

这是一项建议新增的练习，并非当前仓库已经实现的功能。

参考实现：

在 `faults.py` 的 `CASES` 中增加：

```python
"F19": ("nonfinite reconstruction output", "finite")
```

在 `inject()` 中的 `modes` 字典增加：

```python
"F19": "output_nan"
```

在 `mutated()` 中增加：

```python
outputs = original(feed)
if s.mode == "output_nan":
    outputs["reconstruction"][0, 0, 0] = np.nan
return outputs
```

最后在 `diagnostics.py` 的 `inference` 分类规则中增加：

```python
"nonfinite": "finite"
```

为什么预计可以检出？

因为 `Backend.infer()` 在得到 `run()` 的输出之后，还会调用 `check()`，其中包含：

```python
if not np.isfinite(array).all():
    raise ValueError(f"nonfinite tensor {name}")
```

因此预计会在 `inference` 阶段发现非有限输出，并将其分类为 `finite`。

运行新增测试：

```bash
python -m pytest "tests/faults/test_detection.py::test_detection[F19]" -v
```

由于 `test_detection.py` 和 `test_reproduction.py` 都是根据 `CASES` 动态参数化的，新增故障可以自动进入检测与复现测试矩阵。

如果希望命令行复现脚本也支持 F19，需要将原有固定的18项 `choices` 改为根据 `CASES` 动态生成。

这项练习有助于你真正掌握一个测试平台的扩展方式，而不只是背诵项目已有功能。

### 本节速记

| 函数           | 作用              |
| ------------ | --------------- |
| `inject()`   | 构造独立故障场景        |
| `exercise()` | 执行基础或完整检测       |
| `trial()`    | 捕获异常并记录实验结果     |
| `classify()` | 根据阶段和错误文本进行规则分类 |
| `capture()`  | 保存失败输入制品        |
| `replay()`   | 重新构造故障并验证复现结果   |

**本节最重要的工程结论：** 通过18类受控故障和3个正常对照，验证完整测试策略相对基础策略的检出率由55.56%提升至100%，并实现18/18的确定性故障复现。

这个结论仅适用于当前已知故障库，不代表真实生产环境的故障检出率，也不代表具备通用自动根因分析能力。

本课基于真实源码与历史实验记录，未重新执行实验或修改仓库；新增 F19 的实现尚需实际测试验证。

下一课：**第14课——测试报告、实验设计、CI 与个人工程贡献。**
