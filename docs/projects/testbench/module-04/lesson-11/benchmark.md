---
title: 模块四 · 第11课：Benchmark 与推理性能分析
label: Benchmark 与推理性能分析
order: 1
---
# 模块四 · 第11课：Benchmark 与推理性能分析

已实际读取 GitHub `main` 分支中的 `benchmark.py`、`evaluation.py`、`backends.py`、`test_validation.py`、`configs/eon.yaml`、两份 Benchmark CSV，以及相关的 Task、实验汇总和 Profiling 源码。

本节课的目标不是单纯记住性能指标，而是**能够独立编写、修改和复现一个 AI 模型推理性能测试框架，并正确解释实验结果。**

| 优先级   | 学习内容                               |
| ----- | ---------------------------------- |
| P0 核心 | Benchmark 调用链、分阶段计时、P95、吞吐量、性能对照实验 |
| P1 补充 | 冷启动、Warmup、CPU 线程、RSS、Profiling    |
| P2 暂缓 | GPU 异步计时、硬件性能计数器、算子级优化             |

建议学习时间：90～120 分钟。

## 1. Benchmark 到底在测什么？

Benchmark（基准性能测试）和 Profiling（性能剖析）解决的是两个不同的问题。

|      | Benchmark     | Profiling        |
| ---- | ------------- | ---------------- |
| 核心问题 | 系统运行得有多快？     | 系统为什么这么慢？        |
| 测量对象 | 完整系统或某个执行阶段   | 函数、算子、内存操作等      |
| 典型结果 | P95 延迟、吞吐量、内存 | Conv、Gemm 等算子的耗时 |
| 主要用途 | 性能对比、回归测试     | 定位性能瓶颈、指导优化      |

你的项目同时具备这两种能力：

- [`benchmark.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/benchmark.py?utm_source=chatgpt.com)：测量推理链路的性能。
- [`optimize_ort.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/optimize_ort.py?utm_source=chatgpt.com)：利用 ONNX Runtime Profiling 分析算子耗时，并开展图优化与量化实验。

在 Benchmark 的设计中，你没有只测模型的 `forward()`，而是把完整推理过程拆成不同阶段。

Benchmark 执行过程

**Load**

加载模型

**First Run**

第一次推理

**Warmup**

预热20次

正式计时循环 × 150

**Pre**

预处理

**Core**

推理

**Post**

后处理

End-to-End Latency（端到端延迟）

每组配置独立执行3轮

注意：这里的端到端仅指**内存中原始 KPI 数据进入预处理，直到产生异常检测结果**的应用推理链路，不包含 CSV 读取、网络传输和模型加载。

## 2. 从 Pytest 到 Benchmark 的完整调用链

首先看 [`configs/eon.yaml`](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/eon.yaml?utm_source=chatgpt.com) 的真实配置：

```yaml
device: cpu
backends: [torch, ort]
batch_sizes: [1, 32]

benchmark:
  threads: [1, 2]
  warmup: 20
  iterations: 150
  repeats: 3
```

经过 `conftest.py` 中的动态参数化机制：

- 2 种 Backend。
- 2 种 Batch Size。
- 2 种 CPU 线程数。

一共产生 $2\times2\times2=8$ 个性能测试用例，每个用例重复实验3轮，共24轮实验，正式计时3600次。

### 2.1 性能测试入口

[`tests/model/test_validation.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/model/test_validation.py?utm_source=chatgpt.com)：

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

这里的流程非常清晰：

1. 创建模型制品管理器和 Task 对象。
2. 加载原始测试数据。
3. 调用 `performance()` 获得性能实验结果。
4. 使用 `record()` 将结果写入测试报告。
5. 检查实际 Batch Size、吞吐量和内存占用。

**需要注意：** 这个测试本身没有要求 ORT 必须比 PyTorch 快，也没有直接设置 P95 延迟上限。它负责性能测量和基础约束检查；相对延迟退化门禁属于下一课的回归测试。

### 2.2 `performance()` 如何控制实验？

[`evaluation.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/evaluation.py?utm_source=chatgpt.com)：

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

重点理解两个地方。

**① 为什么使用** `lambda: backend(name, reg, threads)`**？**

这是一个工厂函数（Factory Function），也就是一个负责创建 Backend 对象的函数。

例如：

```python
make = lambda: backend("ort", reg, 1)
session = make()  # 创建一个新的 ONNXRuntimeBackend 对象
```

传入的是函数，而不是已经创建好的 Backend 对象。

因此，`measure()` 可以自行控制对象的创建时机，将 Backend 构造和模型加载纳入计时。

**② 为什么截取** `raw[: task.w + batch - 1]`**？**

因为滑动窗口数量满足：

$$
B=N-W+1
$$

所以需要的原始时间点数量为：

$$
N=W+B-1
$$

你的窗口长度为96。

| Batch Size | 截取原始时间点 | 预处理后的形状       |
| ---------- | ------- | ------------- |
| 1          | 96      | `[1, 1, 96]`  |
| 32         | 127     | `[32, 1, 96]` |

不是直接取32个原始时间点，而是取足以生成32个窗口的数据。

这保证了不同 Backend 在相同 Batch Size 下处理相同的业务输入。

整体调用链如下：

```text
test_performance()
 └── performance()          # 重复3轮
      └── measure()         # 单轮性能实验
           ├── backend()    # 创建推理后端
           ├── preprocess()
           ├── infer()
           ├── postprocess()
           └── stats()      # 统计性能指标
```

## 3. 核心源码：`measure()` 分阶段计时

这是本节课最重要的函数。

源码：[`benchmark.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/benchmark.py?utm_source=chatgpt.com)。

### 3.1 `perf_counter_ns`：如何精确计算程序耗时？

```python
from time import perf_counter_ns as clock
```

`perf_counter_ns()` 返回一个以纳秒为单位的高分辨率单调计时器读数。

```python
start = clock()
model.infer(x)
end = clock()
elapsed_ms = (end - start) / 1e6
```

假设两次读数相差216505纳秒：

$$
216505\div10^6=0.216505\ \text{ms}
$$

| 单位     | 换算为秒    |
| ------ | ------- |
| 秒（s）   | 1       |
| 毫秒（ms） | $10^{-3}$ |
| 微秒（μs） | $10^{-6}$ |
| 纳秒（ns） | $10^{-9}$ |

为什么不用普通的 `time.time()`？因为 `perf_counter_ns()` 更适合测量短时间间隔，而且不受系统墙上时钟调整的直接影响。

不过，**返回纳秒整数不代表实际测量精度一定达到了1纳秒。**

### 3.2 模型加载、冷启动与预热

真实源码：

```python
start = clock()
with make() as session:
    loaded = clock()
    sample = task.preprocess(raw)
    batch = len(next(iter(sample.values())))
    task.postprocess(sample, session.infer(sample))
    cold = clock()
    session.warmup(sample, settings["warmup"])
    warmed = clock()
```

结合之前学过的 Backend 上下文管理器：

```python
def __enter__(self) -> Self:
    self.load()
    return self
```

进入 `with` 时，Backend 会执行 `load()`。

对于两个后端：

- PyTorch：构造神经网络、读取权重、加载参数。
- ORT：验证 ONNX 文件、建立 InferenceSession、初始化执行环境。

你的计时结果是：

```python
load_ms = (loaded - start) / 1e6
cold_ms = (cold - start) / 1e6
warmup_ms = (warmed - cold) / 1e6
```

| 指标          | 实际测量范围               |
| ----------- | -------------------- |
| `load_ms`   | Backend 构造到模型加载完成    |
| `cold_ms`   | Backend 构造到第一次完整推理结束 |
| `warmup_ms` | 第一次推理后执行20次预热的总耗时    |

**一个容易误解的细节：**`cold_ms` **并不是第一次推理本身的耗时。**

它包含了模型加载。因此，首次完整推理阶段的近似耗时应为：

```python
first_e2e_ms = cold_ms - load_ms
```

而且这里的冷启动是新的 Backend 会话冷启动，不是操作系统重启或全新 Python 进程冷启动。

#### 为什么需要 Warmup（预热）？

第一次推理可能额外涉及内存分配、缓存初始化、内部执行机制准备等开销。直接将第一次推理与后续推理混在一起，会混淆冷启动和稳态性能。

你的 Backend 中：

```python
def warmup(self, x: TensorDict, count: int) -> None:
    for _ in range(count):
        self.infer(x)
```

因此，当前项目中20次预热针对的是 `infer()`，而不是全部预处理、推理、后处理链路。

### 3.3 正式计时循环

下面是实际源码中最关键的部分：

```python
rows = []
for _ in range(settings["iterations"]):
    a = clock()
    x = task.preprocess(raw)
    b = clock()
    out = session.infer(x)
    c = clock()
    task.postprocess(x, out)
    d = clock()
    rows.append([
        (b - a) / 1e6,  # Pre
        (c - b) / 1e6,  # Core
        (d - c) / 1e6,  # Post
        (d - a) / 1e6   # E2E
    ])
    rss.append(proc.memory_info().rss)
```

每次循环产生一行数据。例如以下为教学示例，非历史实验原始数据：

```python
rows = [
    [0.02, 0.12, 0.01, 0.15],
    [0.03, 0.15, 0.01, 0.19],
    [0.02, 0.13, 0.01, 0.16],    # ... 共150行
]
```

你的项目具体测量了什么？

| 阶段   | 测量内容                         |
| ---- | ---------------------------- |
| Pre  | 数据标准化、滑动窗口、创建 NumPy 数组       |
| Core | 输入契约检查、框架调用、模型计算、输出转换、输出契约检查 |
| Post | 最后一个时间点的重构误差、异常阈值判断          |
| E2E  | 上述三个阶段的总时间                   |

尤其要注意 `Core`。

[`backends.py`](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/backends.py?utm_source=chatgpt.com) 的真实实现：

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

**Core 并不等于纯模型算子执行时间。** 其中还包含输入输出检查、Python 调用以及 NumPy 与框架之间的数据转换。

对于 PyTorch，`run()` 涉及 `torch.from_numpy()`、模型调用及 `.numpy()`；对于 ORT，则调用 `InferenceSession.run()`。

这正是之后解释性能提升时必须明确的计时边界。

## 4. 性能指标：P50、P95、P99、Throughput 与 RSS

### 4.1 如何统计每个阶段的耗时？

真实源码：

```python
def stats(series: list) -> dict:
    return {
        f"p{q}": float(np.percentile(series, q))
        for q in [50, 95, 99]
    } | {
        "mean": float(np.mean(series))
    }
```

这里的 `np.percentile()` 用于计算百分位数。

- **P50**：中位延迟，反映典型推理速度。
- **P95**：约95%的推理耗时不超过该值。
- **P99**：约99%的推理耗时不超过该值。
- **Mean**：平均延迟。

示意：100次推理耗时从小到大排列

前50%

50%～95%

尾部延迟

为什么不能只看平均值？

假设一个模型执行100次，其中95次耗时1 ms，5次耗时100 ms。

平均耗时为5.95 ms，但部分请求却需要等待100 ms。

P95、P99 等指标可以帮助了解延迟分布，尤其是 Tail Latency（尾部延迟），避免平均值掩盖慢请求。

需要注意，当前每轮只有150个样本，P99 对最慢的少数观测值比较敏感。如果追求稳定的尾部延迟估计，应增加测量次数。

### 4.2 `zip(*rows)` 是什么？

```python
times = {
    name: stats(values)
    for name, values in zip(
        ["pre", "core", "post", "e2e"], zip(*rows)
    )}
```

`rows` 按照每次推理存储结果，而 `zip(*rows)` 将数据转为按阶段组织。

例如：

```python
rows = [
    [0.02, 0.12, 0.01, 0.15],
    [0.03, 0.15, 0.01, 0.19]]
list(zip(*rows))
```

返回：

```python
[
    (0.02, 0.03),  # pre
    (0.12, 0.15),  # core
    (0.01, 0.01),  # post
    (0.15, 0.19)   # e2e
]
```

再分别调用 `stats()`，最终生成：

```python
{
    "pre":  {"p50": ..., "p95": ..., "p99": ..., "mean": ...},
    "core": {"p50": ..., "p95": ..., "p99": ..., "mean": ...},
    "post": {"p50": ..., "p95": ..., "p99": ..., "mean": ...},
    "e2e":  {"p50": ..., "p95": ..., "p99": ..., "mean": ...}}
```

注意，虽然单次推理满足：

$$
T_{\text{e2e}}=T_{\text{pre}}+T_{\text{core}}+T_{\text{post}}
$$

但各阶段独立计算的 P95 不一定满足相加关系，因为各个阶段最慢的时间可能出现在不同次推理中。

### 4.3 Throughput（吞吐量）

项目源码：

```python
throughput = batch * 1000 / times["e2e"]["mean"]
```

吞吐量表示单位时间内处理的数据量。在你的项目中，单位是**窗口数/秒**。

$$
\text{Throughput}=\frac{\text{Batch Size}}{\text{平均耗时（秒）}}
$$

举例：

| Batch Size | 平均耗时    | 吞吐量        |
| ---------- | ------- | ---------- |
| 1          | 0.16 ms | 6,250窗口/s  |
| 32         | 0.56 ms | 57,143窗口/s |

Batch 32 的单次推理时间更长，但因为一次处理更多数据，所以吞吐量更高。

还要注意，这里的吞吐量根据被计时的 E2E 平均延迟计算，并不包含循环间的内存采样、日志记录、网络传输和请求排队等额外开销，不等于生产服务的真实 QPS。

### 4.4 RSS 与 psutil

真实源码：

```python
proc = psutil.Process()
rss = [proc.memory_info().rss]
# 正式推理循环中
rss.append(proc.memory_info().rss)
# 返回结果
rss_mb = max(rss) / 2**20
delta_mb = (max(rss) - rss[0]) / 2**20
```

`psutil.Process()` 获取当前 Python 进程对应的对象。

`proc.memory_info()` 返回进程的内存信息，其中 `.rss` 是 Resident Set Size（常驻内存大小），单位为字节。在 Windows 下对应进程的 Working Set（工作集）。

假设：

```python
rss = [
    300 * 2**20,
    305 * 2**20,
    310 * 2**20,
    308 * 2**20]
```

则：

```python
rss_mb = 310.0
delta_mb = 10.0
```

源码中的字段叫 `rss_mb`，但由于除以的是 $2^{20}$，其严格单位为 MiB。

这个实现有三个局限：

1. 测量的是整个 Python 进程，不只是模型占用。
2. 只在开始时和每次正式推理结束后采样，可能漏掉推理期间的瞬时内存峰值。
3. 前一轮实验释放 Backend 后，内存分配器可能仍保留内存，因此不同实验之间可能存在累积影响。

所以不能根据 RSS 的差值直接判断某个模型或推理框架节省了多少内存。

## 5. 分析项目真实实验结果

数据来源：

- [benchmark.csv：24轮原始实验汇总](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/benchmark.csv?utm_source=chatgpt.com)
- [benchmark_range.csv：实验统计与波动范围](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/benchmark_range.csv?utm_source=chatgpt.com)
- [experimental_results.md：完整实验报告](https://github.com/corefrank/AI-Model-TestBench/blob/main/docs/experimental_results.md?utm_source=chatgpt.com)

历史实验环境：i7-14700HX、CPU 推理、FP32、PyTorch 2.8.0、ONNX Runtime 1.23.2。

### 5.1 PyTorch 与 ONNX Runtime 对比

单线程、Batch Size=1，以下为三轮实验的中位数。

端到端 P95 延迟

**−70.02%**

0.21650 → 0.06491 msPyTorchONNX Runtime

吞吐量

**3.04 倍**

6,269 → 19,031 窗口/sPyTorchONNX Runtime

| 指标         | PyTorch    | ONNX Runtime |
| ---------- | ---------- | ------------ |
| Load       | 2.573 ms   | 5.791 ms     |
| Cold Start | 2.897 ms   | 6.081 ms     |
| Core P95   | 0.18178 ms | 0.04099 ms   |
| E2E P50    | 0.14680 ms | 0.04825 ms   |
| E2E P95    | 0.21650 ms | 0.06491 ms   |
| E2E P99    | 0.35284 ms | 0.12606 ms   |
| Throughput | 6,269/s    | 19,031/s     |

延迟降低比例的计算：

$$
\frac{0.216505-0.064915}{0.216505} \times100\%=70.02\%
$$

延迟加速比（Speedup）：

$$
\frac{0.216505}{0.064915}\approx3.34
$$

实验说明 ORT 的稳态推理更快，但模型初始化和冷启动更慢。这也是为什么必须分别测量 Load、Cold Start 和稳态延迟。

### 5.2 Batch Size 与 CPU 线程数

PyTorch

ONNX Runtime

0 ms0.3 ms0.6 ms0.9 ms1.2 msB1/T1B1/T2B32/T1B32/T2

端到端 P95（ms）：B 表示 Batch Size，T 表示 CPU 线程设置。每组取三轮实验的中位数。

| Batch / Threads | PyTorch 吞吐量 | ORT 吞吐量 |
| --------------- | ----------- | ------- |
| 1 / 1           | 6,269       | 19,031  |
| 1 / 2           | 3,458       | 17,813  |
| 32 / 1          | 57,653      | 128,017 |
| 32 / 2          | 37,560      | 134,114 |

单位：窗口/s。

为什么 Batch 增大能提高吞吐量？

一次处理多个窗口，可以摊薄函数调用、框架调度等固定开销，并提高计算资源利用率。

为什么线程增加反而可能变慢？

对于你的轻量级 1D-CNN 模型，线程调度、同步和协调的开销可能超过并行计算带来的收益。

两个后端的线程控制方式如下：

```python
# PyTorchBackend
torch.set_num_threads(self.threads)
# ONNXRuntimeBackend
opts.intra_op_num_threads = self.threads
opts.inter_op_num_threads = 1
```

- Intra-op Threads（算子内部线程）：一个算子内部使用的计算线程。
- Inter-op Threads（算子间线程）：用于算子之间的并行执行。

设置相同的线程数有助于控制实验变量，但不代表两个框架的实际线程行为完全相同。

### 5.3 为什么不能说模型算子加速了70.02%？

这是本节最重要的工程问题之一。

你的 E2E 计时包含：

```text
预处理 + 输入检查 + 框架调用 + 模型运算
       + 输出转换 + 输出检查 + 后处理
```

不同后端可能具有不同的算子实现、计算图优化、内存管理和运行时开销。但当前对照实验没有单独分离这些因素。

因此，严谨的结论是：

> 在相同模型、输入、FP32 精度、CPU 单线程和 Batch Size=1 的实验条件下，通过统一 Benchmark 框架比较 PyTorch 与 ONNX Runtime，观察到端到端 P95 延迟降低70.02%，吞吐量提升至原来的3.04倍。

不能说：

- 我实现了70.02%的神经网络算子加速。
- ONNX Runtime 在所有模型和硬件上都比 PyTorch 快70%。
- 该实验已经证明真实线上服务的性能提升70%。

项目的工程价值在于**建立了可复现、分阶段、可量化的模型性能验证体系**，而不是将推理框架自身的优化全部归为个人贡献。

### 5.4 如果想进一步定位性能瓶颈怎么办？

项目已经在 `scripts/optimize_ort.py` 中实现了初步 Profiling。

其中的真实代码：

```python
if self.profile:
    opts.enable_profiling = True
    opts.profile_file_prefix = str(self.profile)
```

随后：

```python
with Variant(reg, 1, profile=folder / tag) as s:
    s.warmup(x, 25)
    path = Path(s.session.end_profiling())
totals = Counter()
for event in read(path):
    if event["cat"] == "Node":
        totals[event["args"]["op_name"]] += event["dur"]
```

即开启 ORT Profiling，运行25次推理，读取生成的性能事件，再按照算子类型累计耗时。

这样就可以进一步分析 Conv、Gemm 等算子的耗时分布。

Benchmark 发现性能差异，Profiling 定位差异可能来自哪里。两者应该配合使用，但开启 Profiler 本身可能产生额外开销，不宜直接将插桩耗时作为最终性能对照结果。

## 6. 如何独立复现和修改 Benchmark 实验

### 6.1 仅运行性能测试

在已经完成数据与模型制品准备的项目根目录执行：

```bash
python -m pytest tests/model/test_validation.py -m performance --config configs/eon.yaml --results reports/benchmark-only.json -q
```

该命令只运行8个性能测试用例，不需要执行完整的测试套件。

如果是全新克隆且缺少制品，按照项目原本的准备流程执行：

```bash
python scripts/run_tests.py --prepare --smoke
```

如果需要复现完整的历史实验与 CSV 汇总流程，则执行：

```bash
python scripts/run_experiments.py
```

它将生成新的带时间戳的实验目录，不需要覆盖已有的 `experiments/p0` 历史证据。

### 6.2 修改实验配置

复制 `configs/eon.yaml` 为 `configs/eon_benchmark.yaml`，仅修改：

```yaml
batch_sizes: [1, 8, 16, 32, 64]

benchmark:
  threads: [1, 2, 4]
  warmup: 30
  iterations: 500
  repeats: 5
```

再执行：

```bash
python -m pytest tests/model/test_validation.py -m performance --config configs/eon_benchmark.yaml --results reports/benchmark-custom.json -q
```

这样会产生30种实验组合，每组5轮，共75000次正式计时。

不需要修改测试函数，也不需要修改模型训练配置。

注意：这里仅运行性能测试。如果改变 Benchmark 配置后直接执行回归测试，项目会因新旧 Baseline 的 Benchmark 配置不一致而拒绝比较。下一课会详细讲解这个机制。

### 6.3 自己编写性能报告分析代码

根据 `record(runs=runs)` 和报告的数据结构，可以编写以下分析代码：

```python
import json
import pandas as pd
with open("reports/benchmark-custom.json", encoding="utf-8") as f:
    report = json.load(f)
rows = []
for test in report["tests"]:
    if test["category"] != "performance":
        continue
    for run in test["actual"]["runs"]:
        rows.append({
            "backend": test["backend"],
            "batch": run["batch"],
            "threads": run["threads"],
            "p95": run["latency_ms"]["e2e"]["p95"],
            "throughput": run["throughput"],
            "rss": run["rss_mb"]
        })
df = pd.DataFrame(rows)
print(df.groupby(["backend", "batch", "threads"]).median())
```

这段教学扩展代码使用了真实测试报告的字段，但不是仓库原有代码。

你应该尝试回答以下实验问题：

- 哪种 Backend 和线程配置延迟最低？
- 哪种 Batch Size 的吞吐量最高？
- 增加线程数是否始终带来性能提升？
- 不同实验轮次之间的波动有多大？

### 6.4 如何保证实验公平？

当前项目已经控制了模型版本、输入数据、设备、精度、Batch Size、线程设置、预热次数和重复次数。

但仍有改进空间。

| 当前局限           | 可以进行的改进       |
| -------------- | ------------- |
| 两种后端顺序执行       | 交替后端执行顺序      |
| 重复使用固定的数据前缀    | 增加多个代表性输入     |
| RSS 受到进程累计内存影响 | 每组实验使用独立子进程   |
| 每轮仅150次计时      | 增加迭代次数与重复次数   |
| CPU 调度和频率可能波动  | 固定实验环境并减少后台负载 |

值得指出的是，项目的量化与图优化扩展实验已经使用正反交替的实验顺序，但默认的 PyTorch/ORT Benchmark 矩阵尚未采用这一机制。

## 7. 核心技术问答与速记

**Q1：为什么需要20次预热、150次正式测量和3轮重复实验？**

预热用于降低运行时初始化等一次性开销对稳态测量的影响；150次测量用于统计延迟分布；3轮重复用于观察不同实验轮次的波动，并通过中位数减少单轮异常值的影响。

当前汇总是先计算每轮的 P95，再计算三轮 P95 的中位数，并非将450次计时合并后计算一个 P95。

**Q2：为什么 Batch Size 增大后，延迟上升但吞吐量也上升？**

因为一次推理处理了更多数据，虽然单批计算耗时增加，但单位时间处理的样本数量也可能增加。

**Q3：为什么你的性能测试没有使用之前的 Pool 资源复用机制？**

因为功能测试主要关注执行效率，可以复用模型会话；而性能测试还需要独立测量模型加载时间和不同线程配置，因此每轮实验重新创建 Backend。

**Q4：如何判断性能优化有没有破坏模型质量？**

不能只比较延迟与吞吐量，还应使用相同测试数据验证准确性、输出数值一致性及异常检测判决一致性，再结合质量门禁决定是否接受新版本。

### 本节速记

| 概念         | 一句话记忆               |
| ---------- | ------------------- |
| Benchmark  | 测量系统有多快             |
| Profiling  | 分析时间消耗在哪里           |
| Warmup     | 减少初始化对稳态测量的影响       |
| P95        | 约95%的推理耗时不超过该值      |
| Throughput | 每秒处理的窗口数量           |
| RSS        | 进程常驻内存，而非模型独占内存     |
| Core       | Backend 推理接口的完整执行耗时 |
| E2E        | 预处理、推理和后处理总耗时       |

**本节最重要的三项源码能力：**

1. 能够独立编写 `measure()` 的分阶段计时循环。
2. 能够根据配置构建 Benchmark 实验矩阵。
3. 能够解释性能提升的计算方法、成立条件及局限。

本课基于实际仓库源码和已有实验记录讲解，未重新运行性能实验，也未修改仓库。

下一课：**第12课——Baseline、模型回归测试与 Quality Gate（质量门禁）。**
