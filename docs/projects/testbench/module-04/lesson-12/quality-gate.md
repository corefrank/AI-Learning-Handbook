---
title: 模块四 · 第12课：Baseline、模型回归测试与 Quality Gate
label: Baseline、模型回归测试与 Quality Gate
order: 1
---
# 模块四 · 第12课：Baseline、模型回归测试与 Quality Gate

本节已核对 GitHub 中的 `evaluation.py`、`quality.py`、`compare.py`、`registry.py`、`test_release.py`、`test_regression.py` 及相关配置和实验记录。

本节核心目标：**当一个新版本的 AI 模型准备上线时，如何自动判断它是否具备替换旧版本的资格。**

| 优先级   | 学习内容                          |
| ----- | ----------------------------- |
| P0 核心 | Baseline、模型回归测试、质量门禁、候选模型发布验证 |
| P1 补充 | NPZ 制品、版本兼容性、完整性校验            |
| P2 暂缓 | 自动部署、线上灰度发布、模型监控              |

建议学习时间：60～90 分钟。

## 1. 为什么 AI 模型需要回归测试？

假设你已经训练好了一个正常运行的模型 v1。后来，你更换了模型权重、修改了网络结构，或者升级了推理框架，获得了新模型 v2。

现在需要回答：

- 新模型的准确性是否下降了？
- 推理结果是否发生了不可接受的变化？
- 对缺失数据的处理能力是否下降了？
- 内存占用和推理延迟是否恶化了？

这里就需要三个概念。

| 概念                       | 含义                     |
| ------------------------ | ---------------------- |
| Baseline（基准）             | 保存已认可版本的质量指标、性能指标和原始输出 |
| Regression Testing（回归测试） | 检查新版本是否出现不可接受的退化       |
| Quality Gate（质量门禁）       | 根据预先定义的规则，决定模型是否通过质量验证 |

三者的关系：

```text
已认可的 v1 模型
    │
    └── 冻结基准 Baseline
             │
             ▼
候选 v2 模型 ──→ 回归测试 ──→ 质量门禁
                               ├── PASS：通过
                               └── FAIL：拒绝
```

**Baseline 不等于一个旧模型文件。**

旧模型权重保存的是模型参数，而 Baseline 保存的是这个版本在特定测试条件下的实际表现及参考输出。

另外，你项目的 Baseline 与上节课的 Benchmark 也不是同一个概念：

- Benchmark 是测量性能的方法。
- Baseline 是保存下来、供将来比较的参考结果。

## 2. 如何冻结 Baseline？

本节最重要的三个函数都在 [`evaluation.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/evaluation.py?utm_source=chatgpt.com) 中：

| 函数                | 职责               |
| ----------------- | ---------------- |
| `snapshot()`      | 测量某个模型版本的当前表现    |
| `freeze()`        | 将测量结果持久化为参考基准    |
| `check_version()` | 测量当前版本，并与已冻结基准比较 |

### 2.1 `snapshot()`：给模型做一次完整体检

真实源码：

```python
def snapshot(cfg: dict, name: str) -> tuple:
    reg = Registry(cfg)
    task = AnomalyDetectionTask(reg.metadata())
    raw, y, _ = task.generate_test_inputs(task.load_dataset())
    def evaluate(session, series):
        x = task.preprocess(series)
        out = session.infer(x)
        return task.evaluate(y, task.postprocess(x, out)), out
    with backend(name, reg) as runner:
        result, outputs = evaluate(runner, raw)
        robust, _ = evaluate(runner, perturb(raw, "missing", 0.1, task.meta))
    runs = performance(reg, task, raw, name, 1, 1)
    result.update(
        robust_f1=robust["f1"],
        rss_mb=max(r["rss_mb"] for r in runs),
        p95_ms=float(np.median([
            r["latency_ms"]["e2e"]["p95"] for r in runs
```

> **粘贴稿说明**　此处代码在 计算 p95_ms 的表达式中中断，保留已提供的片段。

它完成三项测量：

1. **准确性**：在完整测试集上推理，得到 F1、Recall、Precision 等指标。
2. **鲁棒性**：对原始测试数据注入10%的随机缺失扰动，重新测量 F1。
3. **性能**：固定 CPU 单线程、Batch Size=1，开展上一课学习的 Benchmark 实验。

最后返回三个对象：

| 返回值       | 类型                      | 内容                 |
| --------- | ----------------------- | ------------------ |
| `result`  | `dict`                  | 准确性、鲁棒性及性能指标       |
| `outputs` | `dict[str, np.ndarray]` | 完整测试集的模型原始输出       |
| `runs`    | `list`                  | 三轮 Benchmark 的详细记录 |

以真实历史实验中的模型为例，`result` 包含：

```python
{
    "n": 2785,
    "positives": 33,
    "precision": 0.297619,
    "recall": 0.757576,
    "f1": 0.427350,
    "robust_f1": 0.417391,    # 以及 AP、FPR、RSS、P95 等
}
```

而 `outputs` 的结构为：

```python
{
    "reconstruction": np.ndarray  # Shape: (2785, 1, 96)
}
```

为什么既保存 F1，又要保存模型原始输出？

因为两个模型的 F1 即使完全相同，也不代表它们在每个样本上的预测行为相同，更不代表重构张量相同。

只保存汇总指标会丢失大量信息。

### 2.2 `freeze()`：持久化参考基准

真实源码：

```python
def freeze(cfg: dict, path: Path) -> None:
    if path.exists():
        raise FileExistsError("choose a new baseline path")
    info = Registry(cfg).metadata()
    base = dict(manifest=info, benchmark=cfg["benchmark"], results={})
    for name in cfg["backends"]:
        result, out, runs = snapshot(cfg, name)
        target = path.with_suffix(f".{name}.npz")
        target.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(target, **out)
        result["sha"] = digest(target.read_bytes())
        base["results"][name] = result
        dump(path.with_suffix(f".{name}.json"), runs)
    dump(path, base)
```

这里有三个关键操作。

**①** `Path.with_suffix()`**：替换文件后缀。**

```python
path = Path("artifacts/baselines/v1.json")
path.with_suffix(".ort.npz")
# artifacts/baselines/v1.ort.npz
```

**②** `np.savez_compressed()`**：将多个 NumPy 数组压缩保存到一个 NPZ 文件。**

```python
out = {"reconstruction": np.array([1.2, 2.3, 3.4])}
np.savez_compressed("example.npz", **out)
```

其中 `**out` 是字典解包，相当于：

```python
np.savez_compressed(
    "example.npz", reconstruction=np.array([1.2, 2.3, 3.4]))
```

之后可通过 `np.load()` 恢复对应数组。

**③** `digest(target.read_bytes())`**：对原始输出制品计算 SHA256。**

将哈希值记录到 Baseline JSON 中，后续读取 NPZ 时验证其内容是否与冻结时一致，避免使用已被意外修改的参考输出。

### 2.3 最终生成哪些文件？

默认配置为两个后端，执行 `freeze()` 后会生成5个文件。

```text
artifacts/baselines/
├── v1.json           # 模型信息、实验配置、质量指标与SHA256
├── v1.torch.json     # PyTorch详细Benchmark记录
├── v1.torch.npz      # PyTorch原始重构输出
├── v1.ort.json       # ORT详细Benchmark记录
└── v1.ort.npz        # ORT原始重构输出
```

`v1.json` 的结构如下：

```python
{
    "manifest": {...},
    "benchmark": {
        "threads": [1, 2],
        "warmup": 20,
        "iterations": 150,
        "repeats": 3
    },
    "results": {
        "torch": {...},
        "ort": {...}
    }}
```

这里给出的是根据真实源码得到的结构，而非直接读取的 `v1.json` 文件内容。

我核对了仓库的 [`.gitignore`](https://github.com/corefrank/AI-Model-TestBench/blob/main/.gitignore?utm_source=chatgpt.com)，其中明确排除了 `artifacts/baselines/`，所以这些文件是本地生成的制品，并未提交到 GitHub。

冻结操作还会拒绝覆盖已经存在的主 Baseline JSON。这属于应用层的防误覆盖机制，不代表文件在操作系统中真正不可修改。

## 3. `check_version()`：如何验证一个新模型版本？

真实源码：

```python
def check_version(cfg: dict, name: str, timing: bool) -> dict:
    path = Path(cfg["baseline"])
    base = baseline(path)
    old = base["results"][name]
    meta = Registry(cfg).metadata()
    if (
        any(meta[k] != base["manifest"][k]
            for k in ("data_sha", "inputs", "outputs", "dataset"))
        or meta["training"]["kpi"] != base["manifest"]["training"]["kpi"]
        or cfg["benchmark"] != base["benchmark"]
    ):
        raise ValueError("incompatible baseline")
    target = path.with_suffix(f".{name}.npz")
    if digest(target.read_bytes()) != old["sha"]:
        raise ValueError("baseline SHA256")
    cur, out, runs = snapshot(cfg, name)
    with np.load(target, allow_pickle=False) as ref:
```

> **粘贴稿说明**　此处代码在 with np.load 语句后中断，保留已提供的片段。

### 3.1 为什么必须先检查兼容性？

如果新旧模型使用不同的数据集、输入形状或性能实验配置，那么直接比较结果可能没有意义。

项目中存在两层检查：

| 检查位置                  | 检查内容                      |
| --------------------- | ------------------------- |
| `Registry.metadata()` | 当前模型制品与当前配置是否匹配           |
| `check_version()`     | 当前模型与已冻结 Baseline 是否具备可比性 |

例如，下面三种情况的处理方式不同：

| 变化                              | 是否允许比较            |
| ------------------------------- | ----------------- |
| `version: v1` → `v2`            | 允许                |
| `epochs: 24` → `1`              | 允许，但新模型清单须与当前配置匹配 |
| `window: 96` → `128`，导致输入输出形状变化 | 拒绝                |

这里没有要求新旧模型的全部训练参数完全一致，因为修改训练策略本身就是开展版本回归测试的重要原因。

Baseline 兼容性检查还要求 Benchmark 配置相同。即使没有启用延迟门禁，这项检查仍然有效。

### 3.2 如何比较原始输出？

[`compare.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/compare.py?utm_source=chatgpt.com)：

```python
def compare(ref: TensorDict, candidate: TensorDict, policy: dict) -> dict:
    if ref.keys() != candidate.keys() or any(
        ref[k].shape != candidate[k].shape for k in ref
    ):
        raise ValueError("incompatible outputs")
    a, b = [
        np.concatenate([out[k].ravel() for k in ref])
        for out in (ref, candidate)
    ]
    d = np.abs(a - b)
    return dict(
        max_abs=float(d.max()),
        mean_abs=float(d.mean()),
        max_relative=float(
            (d / np.maximum(np.abs(a), policy["atol"])).max()
        ),
        allclose=bool(np.allclose(
            b, a, rtol=policy["rtol"], atol=policy["atol"]
        )),
    )
```

`ref` 代表已冻结的原始输出，`candidate` 代表当前模型的原始输出。

举个简单例子：

```python
a = np.array([1.0, 2.0, 3.0])
b = np.array([1.0, 2.1, 2.9])
d = np.abs(a - b)
# [0.0, 0.1, 0.1]
```

最大绝对误差约为0.1，平均绝对误差约为0.0667。

源码中的 `.ravel()` 将多维数组展平。例如：

```python
# 原始输出 shape(2785, 1, 96)
# ravel() 之后(267360,)
```

这样就可以统一计算全部输出元素的误差。

**注意：** 此处计算的 `allclose`、`mean_abs`、`max_relative` 都会被保留为诊断指标，但当前版本回归门禁直接检查的输出误差指标只有 `max_abs`。

不要将它与模块三学习的跨后端 Parity Test（模型一致性测试）混淆。

## 4. Quality Gate：真正决定测试通过还是失败

核心源码：[`quality.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/quality.py?utm_source=chatgpt.com)。

### 4.1 `GateError` 与 `limit()`

```python
class GateError(AssertionError):
    pass
```

这里定义了一个继承自 `AssertionError` 的自定义异常，专门表示质量门禁失败。

它使调用方能够明确识别：这是质量不达标，而不只是某个普通运行异常。

```python
def limit(name: str, value: float, bound: float,
          minimum: bool = False) -> None:
    if (
        not math.isfinite(value)
        or not math.isfinite(bound)
        or (value < bound if minimum else value > bound)
    ):
        raise GateError(
            f"{name}: {value} outside {'min' if minimum else 'max'} {bound}"
        )
```

这是一个通用阈值检查函数。

```python
limit("F1", 0.3, 0.2, minimum=True)  # 通过
limit("F1", 0.1, 0.2, minimum=True)  # 抛出GateError
limit("RSS", 2048, 1536)             # 抛出GateError
```

其中：

- `minimum=True`：指标越大越好，必须达到最低要求。
- `minimum=False`：指标越小越好，不得超过最大限制。
- `math.isfinite()`：拒绝 NaN、正无穷和负无穷，防止无效数值绕过检查。

### 4.2 项目中真正的回归门禁

```python
def regression(cur: dict, old: dict, p: dict,
               performance: bool = True) -> dict:
    accuracy(cur, p)
    changes = {
        k: cur[k] - old[k]
        for k in ("f1", "robust_f1", "rss_mb", "p95_ms")
    }
    limit("F1 drop", -changes["f1"], p["max_f1_drop"])
    limit("robust F1 drop", -changes["robust_f1"], p["max_robust_drop"])
    limit("rss_mb", cur["rss_mb"], p["max_rss_mb"])
    limit("max_abs", cur["max_abs"], p["max_abs"])
    if performance:
        if old["p95_ms"] <= 0 or cur["p95_ms"] <= 0:
            raise GateError("invalid performance baseline or measurement")
        limit("p95_ms", cur["p95_ms"],
              old["p95_ms"] * (1 + p["max_p95_growth"]))
    return changes
```

当前 [`configs/eon.yaml`](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/eon.yaml?utm_source=chatgpt.com) 的真实门禁如下：

| 指标                 | 配置      | 通过条件                |
| ------------------ | ------- | ------------------- |
| F1                 | 0.2     | 不低于0.2              |
| Recall             | 0.15    | 不低于0.15             |
| F1 Drop            | 0.03    | 相比基准最多下降0.03        |
| Robust F1 Drop     | 0.05    | 相比基准的鲁棒 F1 最多下降0.05 |
| RSS                | 1536    | 不超过1536 MiB         |
| Max Absolute Error | $10^{-5}$ | 最大绝对输出误差不超过阈值       |
| P95 Growth         | 1.0     | 启用时，延迟不得超过基准的2倍     |

这些阈值是项目当前的测试策略，不代表生产环境中的通用质量标准。

### 4.3 最低质量门禁与相对退化门禁的区别

假设旧模型 F1 为0.42735，新模型 F1 为0.35。

### 同一个新模型，两种质量判断

最低 F1 检查

PASS

0.35 ≥ 0.20

F1 Drop 检查

FAIL

0.42735 − 0.35 = 0.07735，超过允许下降的 0.03

新模型虽然满足最低质量要求，但相比旧版本退化过多，因此依然应该被拒绝。

这也是单纯 Accuracy Test（准确性测试）不能替代 Regression Test（回归测试）的原因。

同理，Robust F1 Drop 比较的是新旧模型在**相同缺失扰动条件下**各自的 F1，而不是新模型干净输入与扰动输入之间的差值。

### 4.4 `--timing-gate` 有什么作用？

Pytest 入口：

```python
@pytest.mark.regression
def test_regression(cfg, engine, record, pytestconfig):
    record(**check_version(
        cfg, engine, pytestconfig.getoption("--timing-gate")
    ))
```

默认情况下，`--timing-gate` 为 `False`。

| 检查内容                   | 默认运行 | 启用 `--timing-gate` |
| ---------------------- | ---- | ------------------ |
| F1、Recall              | 检查   | 检查                 |
| F1 Drop、Robust F1 Drop | 检查   | 检查                 |
| RSS、Max Absolute Error | 检查   | 检查                 |
| P95 性能测量               | 执行   | 执行                 |
| P95 相对退化门禁             | 不启用  | 启用                 |

假设旧模型 P95 为0.1 ms：

```python
max_p95_growth = 1.0
bound = 0.1 * (1 + 1.0)  # 0.2 ms
```

新模型 P95 超过0.2 ms 才会触发延迟门禁。

注意：`1.0` 代表允许增长100%，并不是只允许增长1%。

为什么默认不强制检查延迟？

因为机器负载、CPU 频率、运行环境以及测试插桩等都可能影响性能结果。

我实际核对了项目的 [最终验收原始记录](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/acceptance/results.json?utm_source=chatgpt.com)，其中两个正常回归测试均通过：

| Backend | 基准 P95     | 当前测量 P95   | 延迟门禁 |
| ------- | ---------- | ---------- | ---- |
| PyTorch | 0.32699 ms | 1.41685 ms | 关闭   |
| ORT     | 0.07561 ms | 0.55296 ms | 关闭   |

两者的 F1、Robust F1 和原始输出均与各自基准一致。

这正好说明：性能数据仍然被测量、记录，但在延迟门禁关闭时，不会仅因为延迟变化而拒绝模型。以上记录本身不能证明延迟增加的具体原因。

## 5. 真实案例：拒绝仅训练1个 Epoch 的候选模型

这是本节最重要的工程实战。

源码：[`tests/integration/test_release.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/integration/test_release.py?utm_source=chatgpt.com)。

### 5.1 测试如何构造真正不合格的模型？

与普通单元测试直接构造一个错误数值不同，`test_release_guard()` 实际训练并导出了一个新的模型。

真实流程：

```text
复制 v1 模型和数据到临时目录
             ↓
重新冻结 v1 Baseline
             ↓
训练仅1个 Epoch 的 candidate 模型
             ↓
导出 candidate ONNX
             ↓
执行 snapshot() 与原始输出比较
             ↓
执行 regression() 和 check_version()
             ↓
确认抛出 GateError
```

关键源码节选：

```python
source = Registry(cfg)
shutil.copytree(source.root, tmp_path / source.root)
(tmp_path / DATA.parent).mkdir()
shutil.copyfile(DATA, tmp_path / DATA)
monkeypatch.chdir(tmp_path)
cfg["baseline"] = "sandbox/ref.json"
base = Path(cfg["baseline"])
freeze(cfg, base)
with pytest.raises(FileExistsError):
    freeze(cfg, base)
cfg["version"] = "candidate"
cfg["training"]["epochs"] = 1
```

这里的 `tmp_path` 是 Pytest 提供的独立临时目录。

`monkeypatch.chdir(tmp_path)` 临时修改当前工作目录，让后续训练、导出和冻结操作发生在沙箱中，而不污染原有 v1 制品。

之后候选模型经历真实训练与导出：

```python
training.train(candidate)
reg = Registry(candidate)
reg.export()
```

实际源码还使用 `torch.random.fork_rng()`、`try/finally` 恢复部分 PyTorch 全局状态，包括原有线程设置和确定性算法设置。

### 5.2 如何确认质量门禁成功拒绝候选模型？

```python
cur, out, runs = snapshot(candidate, "ort")
old = read(base)["results"]["ort"]
with np.load(base.with_suffix(".ort.npz"), allow_pickle=False) as ref:
    cur.update(compare(dict(ref), out, candidate["policy"]))
assert cur["max_abs"] > candidate["policy"]["max_abs"]
with pytest.raises(GateError) as exc:
    regression(cur, old, cfg["policy"])
with pytest.raises(GateError):
    check_version(candidate, "ort", False)
```

两次 `pytest.raises()` 分别验证：

- 底层质量判断函数能够拒绝候选模型。
- 完整版本检查流程也能够拒绝候选模型。

这属于**端到端负向集成测试**。

### 5.3 历史真实实验结果

从验收记录提取的 `test_release_guard` 实际结果：

**参考模型 v1**

参考

训练24个 Epoch

**0.42735**

F1

**Candidate**

拒绝

训练1个 Epoch

**0.00000**

F1

| 指标        | 参考模型    | 候选模型    |
| --------- | ------- | ------- |
| F1        | 0.42735 | 0       |
| Recall    | 0.75758 | 0       |
| Robust F1 | 0.41739 | 0       |
| 最大原始输出误差  | —       | 3.08760 |

真实异常信息：

```text
f1: 0.0 outside min 0.2
```

说明候选模型在第一道准确性门禁就被拒绝了。另外，源码单独断言了它的原始输出误差超标。

需要注意，虽然候选模型被拒绝，但 `test_release_guard` 这个测试用例的结果是 **PASS**。

因为测试的预期行为就是拒绝不合格模型。

## 6. 独立复现、工程局限与速记

### 6.1 直接复现已有发布门禁测试

在项目根目录、原始数据与模型制品准备完成后运行：

```bash
python -m pytest tests/integration/test_release.py::test_release_guard -v
```

该测试会自动创建临时目录、冻结基准、训练候选模型并验证拒绝行为。

仅验证质量门禁的计算逻辑，可执行：

```bash
python -m pytest tests/unit/test_regression.py -v
```

这组单元测试使用参数化方式分别构造 P95 超标、内存超标、F1 下降、Robust F1 下降、输出误差超标等情况。

### 6.2 手动冻结 Baseline 并测试新版本

**第一步：** 使用已存在的 v1 模型。复制 `configs/eon.yaml` 为 `configs/eon_reference.yaml`，将 `baseline` 修改为尚不存在的新路径，例如：

```yaml
version: v1
baseline: artifacts/baselines/manual-ref.json
```

执行：

```bash
python scripts/freeze_baseline.py --config configs/eon_reference.yaml
```

**第二步：** 复制上述配置为 `configs/eon_candidate.yaml`。保持 Baseline 路径及 Benchmark 配置不变，修改：

```yaml
version: candidate-manual
baseline: artifacts/baselines/manual-ref.json
```

同时将原有 `training` 配置中的 `epochs` 改为1。

执行训练和导出：

```bash
python scripts/train_autoencoder.py --config configs/eon_candidate.yaml

python scripts/export_models.py --config configs/eon_candidate.yaml
```

**第三步：** 对候选模型执行回归测试。

```bash
python -m pytest tests/model/test_validation.py -m regression --config configs/eon_candidate.yaml -v
```

如果要启用相对延迟门禁，只需附加：

```python
--timing-gate
```

手动测试不合格候选模型时，预期 Pytest 报告 FAIL；已有的 `test_release_guard` 则会捕获该异常，将预期的拒绝行为报告为 PASS。

### 6.3 客观评价当前质量门禁的工程设计

当前实现适合验证**同一模型的等价发布、推理转换和运行时版本升级**。

但如果未来允许训练出质量更高、原始输出明显改变的新模型，现有的 `max_abs=1e-5` 可能会错误拦截这种模型。

更成熟的平台应区分两种发布策略：

| 策略                              | 典型场景         | 门禁重点        |
| ------------------------------- | ------------ | ----------- |
| Equivalence Gate（等价性门禁）         | ONNX 转换、后端升级 | 原始输出误差、一致性  |
| Quality Regression Gate（质量回归门禁） | 模型重新训练、模型升级  | 业务指标、鲁棒性、性能 |

其他局限还包括：

- 目前没有自动发布或自动回滚功能，质量门禁只负责验证。
- Baseline 并未采用真正不可变的远程制品存储。
- 兼容性检查没有强制校验新旧性能测试的硬件环境一致性。

### 本节速记

| 函数                | 核心职责        |
| ----------------- | ----------- |
| `snapshot()`      | 对模型进行完整体检   |
| `freeze()`        | 保存参考指标与原始输出 |
| `baseline()`      | 读取已冻结的基准    |
| `compare()`       | 计算新旧原始输出的误差 |
| `limit()`         | 根据阈值检查单项指标  |
| `regression()`    | 执行综合质量门禁    |
| `check_version()` | 串联完整版本回归流程  |

**最重要的理解：** 回归测试不仅是检查新模型能否运行，而是检查它是否在相同测试条件下维持了可接受的质量、数值行为和运行性能。

本课的候选模型实验结果来自真实验收记录，未重新训练模型或修改仓库。

下一课：**第13课——Fault Injection（故障注入）、缺陷诊断与自动复现。**
