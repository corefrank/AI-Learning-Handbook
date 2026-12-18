---
title: 模块三 · 第9课｜Fixture、缓存与资源复用
label: Fixture、缓存与资源复用
order: 1
---
# 模块三 · 第9课｜Fixture、缓存与资源复用

**预计学习时间 90 分钟。**

本节是项目中最重要的工程优化之一。已重新读取 [cache.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/cache.py?utm_source=chatgpt.com)、[resources.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/resources.py?utm_source=chatgpt.com)、[conftest.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/conftest.py?utm_source=chatgpt.com)、[test_cache.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/tests/integration/test_cache.py?utm_source=chatgpt.com) 和实验脚本及结果。

| 优先级 | 学习内容                 | 时间   |
| --- | -------------------- | ---- |
| P0  | Fixture 依赖注入与资源生命周期  | 15分钟 |
| P0  | Resources、Pool 与缓存机制 | 25分钟 |
| P0  | 内存共享、模型状态检查与测试隔离     | 30分钟 |
| P0  | 资源复用对照实验             | 15分钟 |
| P1  | 独立修改与复现              | 5分钟  |

## 一、为什么需要资源复用？

上一节已经知道，项目有64个模型测试项。其中54个功能测试项涉及数据质量、契约、非法输入、准确性、一致性及鲁棒性。

假如每执行一个测试，都重新进行以下操作：

1. 解析 CSV 数据。
2. 数据校验与时间序列划分。
3. 标准化和滑动窗口构造。
4. 加载 PyTorch 权重或创建 ONNX Runtime 会话。
5. 执行测试。
6. 释放资源。

同样的准备工作就会被重复执行很多次。

但反过来，如果所有测试直接共享同一个模型和数据对象，其中一个测试修改了模型权重、数据或配置，又可能影响后续测试的结果。

因此，本项目需要同时解决两个问题：

- **Resource Reuse（资源复用）**：减少重复初始化。
- **Test Isolation（测试隔离）**：防止不同测试相互污染。

整体架构如下。

```mermaid
flowchart TD
  A["Session 级 Fixture: pool"]
  B["Pool 资源池"]
  C["Resources 缓存对象"]
  D["预处理数据"]
  E["PyTorch 会话"]
  F["ORT 会话"]
  G["Function 级 Fixture: bench"]
  H["当前测试的资源视图"]
  I["执行测试"]
  J["检查资源是否被污染"]
  K["关闭并使缓存失效"]
  A --> B --> C
  C --> D & E & F
  C & G --> H --> I --> J
  J -->|正常| B
  J -->|污染| K
```

## 二、Fixture 如何与 Resources 协作？

### 2.1 两种不同的 Fixture 作用域

真实源码 `conftest.py`：

```python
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

上一节已经学习 Fixture 的依赖注入机制。这里重点看作用域。

| Scope      | 资源共享范围       |
| ---------- | ------------ |
| `function` | 每个测试项        |
| `module`   | 一个测试模块       |
| `session`  | 一次 Pytest 会话 |

这里的 `pool` 是 session 级 Fixture，而 `bench` 使用默认的 function 级作用域。

因此一次 Pytest 会话中可以创建一个 Pool，每个依赖 `bench` 的测试项都通过该 Pool 获取自己的资源视图。

| 测试项    | Pool   | bench  |
| ------ | ------ | ------ |
| Test 1 | Pool A | View 1 |
| Test 2 | Pool A | View 2 |
| Test 3 | Pool A | View 3 |

这样做的价值是，昂贵资源可以长期复用，每个测试同时能够拥有独立的配置和部分对象状态。

`yield` 将资源提供给测试，Pytest 在对应作用域清理时继续执行其后的代码。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytest.org\&sz=32)

pytest documentation

### 2.2 Resources 究竟保存了什么？

真实源码 `resources.py` 中的构造函数：

```python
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

这个类将一次模型评估需要的数据、模型管理器和后端会话集中管理。

默认 EON 配置下，主要属性如下。

| 属性              | 类型或结构                | 职责               |
| --------------- | -------------------- | ---------------- |
| `cfg`           | dict                 | 测试配置             |
| `reg`           | Registry             | 管理模型制品           |
| `task`          | AnomalyDetectionTask | 任务处理逻辑           |
| `parts`         | 3个 DataFrame 的元组     | 训练、校准、测试数据       |
| `raw`           | ndarray，`(2880,)`    | 原始测试序列           |
| `y`             | ndarray，`(2785,)`    | 对齐后的标签           |
| `ts`            | ndarray，`(2785,)`    | 对齐后的时间戳          |
| `x`             | TensorDict           | 预处理后的模型输入        |
| `sessions`      | dict                 | 已经加载的 Backend 对象 |
| `initial_state` | dict                 | PyTorch 初始模型状态   |
| `stack`         | ExitStack            | 管理后端资源生命周期       |

构造 Resources 时，CSV 已经完成解析，标准化和滑动窗口也已经执行。

但此时：

```python
self.sessions = {}
```

说明推理后端还没有加载。

### 2.3 Lazy Loading（延迟加载）

真实源码：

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

第一次执行：

```python
r.session("ort")
```

会创建并加载 ONNX Runtime Backend。

此时字典相当于：

```python
self.sessions = {"ort": ONNXRuntimeBackend(...)}
```

第二次执行：

```python
r.session("ort")
```

会直接返回已保存的 Backend 对象。

随后执行：

```python
r.session("torch")
```

才会加载 PyTorch Backend。

最终资源池中存在两个会话对象：

```python
self.sessions = {
    "ort": ONNXRuntimeBackend(...),
    "torch": PyTorchBackend(...)}
```

`model_loads` 总共增加两次。

这种根据实际需要初始化资源的设计称为 Lazy Loading。

### 2.4 ExitStack 为什么能够管理多个模型会话？

普通上下文管理器：

```python
with backend("ort", reg) as runner:
    runner.infer(x)
```

进入 `with` 时调用：

```python
def __enter__(self):
    self.load()
    return self
```

退出 `with` 时调用：

```python
def __exit__(self, *args):
    self.close()
```

问题在于，Resources 中的 Backend 是根据测试需要动态创建的，创建时还不知道最终需要管理多少个会话，也不能在当次测试执行后立即关闭它们。

因此项目使用 Python 标准库 `contextlib.ExitStack`：

```python
self.stack = ExitStack()
self.sessions[name] = self.stack.enter_context(backend(name, self.reg))
```

`enter_context()` 调用相应上下文管理器的进入方法，并登记将来的退出清理操作。

最终：

```python
def close(self) -> None:
    self.stack.close()
```

会按照后进先出的顺序执行已登记的资源清理。

这样，多个 Backend 就可以具有统一的资源管理入口。

## 三、Pool 与缓存键：什么时候复用模型？

### 3.1 Cache 的本质

缓存（Cache）的基本思想是将已经计算或加载过的结果保存起来，后续遇到相同需求时直接使用。

| 概念                 | 含义             |
| ------------------ | -------------- |
| Cache Key          | 用于判断资源身份的缓存键   |
| Cache Hit          | 缓存键匹配，直接复用     |
| Cache Miss         | 当前没有可用缓存，需要创建  |
| Cache Invalidation | 缓存失效，需要关闭或重新创建 |

项目中的 Pool 实际管理一个当前缓存的 Resources 对象。

真实源码 `cache.py`：

```python
class Pool:
    def __init__(self, counts: Counter):
        self.counts = counts
        self.cached = None
        self.key = None
    def close(self) -> None:
        if self.cached is not None:
            self.cached.close()
            self.cached = None
```

`cached` 保存已经准备好的 Resources，`key` 保存对应的缓存键。

### 3.2 为什么不能只用模型名称作为缓存键？

假设缓存键一直是：

```python
"conv1d"
```

如果发生以下变化：

- 模型版本发生变化。
- 数据文件内容被修改。
- ONNX 文件内容被修改。
- 标准化配置发生变化。

模型名称仍然是 `conv1d`，旧资源却可能已经不再适用。

因此项目根据实际配置和文件内容生成缓存键。

真实源码：

```python
def fingerprint(cfg: dict) -> str:
    reg = Registry(cfg)
    paths = [DATA, reg.manifest, *[reg.path(name) for name in cfg["backends"]]]
    return digest(
        json.dumps(cfg, sort_keys=True).encode()
        + b"".join(digest(p.read_bytes()).encode() for p in paths)
    )
```

逐步理解这段代码。

第一步，找到参与缓存身份判断的文件。

```python
paths = [DATA, reg.manifest, *[reg.path(name) for name in cfg["backends"]]]
```

默认情况下相当于：

```python
[
    Path("data/EON1-Cell-U.csv"),
    Path("artifacts/models/conv1d/v1/manifest.json"),
    Path("artifacts/models/conv1d/v1/weights.pt"),
    Path("artifacts/models/conv1d/v1/model.onnx")]
```

第二步，将配置字典转换成稳定的 JSON 字符串。

```python
json.dumps(cfg, sort_keys=True).encode()
```

`sort_keys=True` 可以使字典键按照固定顺序序列化，避免仅因字典插入顺序不同而产生不同哈希。

第三步，计算每个文件内容的 SHA256。

```python
digest(p.read_bytes())
```

第四步，拼接配置内容和各文件哈希，再计算一个整体 SHA256。

$$
K=\operatorname{SHA256} \left( C_{\text{json}} \Vert H_{\text{data}} \Vert H_{\text{manifest}} \Vert H_{\text{torch}} \Vert H_{\text{onnx}} \right)
$$

这里 $\Vert$ 表示拼接。

因此，只要有效配置或对应文件内容发生变化，就可以产生不同的缓存身份。

需要注意，`Registry.path()` 还会执行制品 SHA256 校验。如果模型文件损坏且 Manifest 未更新，程序可能会直接拒绝加载，这是制品校验机制的作用。

### 3.3 `Pool.use()` 如何决定是否重建缓存？

真实核心代码：

```python
@contextmanager
def use(self, cfg: dict, reuse: bool) -> Iterator[Resources]:
    key = fingerprint(cfg)
    if not reuse or self.cached is None or key != self.key:
        self.close()
        self.cached = Resources(deepcopy(cfg), self.counts)
        self.key = key
    base = self.cached
```

这里展示的是 `use()` 的缓存初始化部分，后面的隔离与清理逻辑在下一节继续。

三个重建条件：

| 条件                    | 含义        |
| --------------------- | --------- |
| `not reuse`           | 用户禁用了资源复用 |
| `self.cached is None` | 当前没有已缓存资源 |
| `key != self.key`     | 配置或文件发生变化 |

只有全部重建条件都不成立，才能复用原来的 Resources。

```mermaid
flowchart TD
  A["Pool.use(cfg, reuse)"]
  B["计算缓存键"]
  C["需要重建资源"]
  D["关闭旧资源"]
  E["创建 Resources"]
  F["使用已有 Resources"]
  G["提供测试视图"]
  A --> B --> C
  C -->|是| D --> E --> G
  C -->|否| F --> G
```

`@contextmanager` 来自 Python 标准库 `contextlib`，允许使用包含单次 `yield` 的生成器实现上下文管理器。

因此：

```python
with pool.use(cfg, True) as resource:
    resource.session("ort")
```

会在进入时执行 `yield` 之前的初始化代码，退出时继续执行清理和状态检查。

## 四、最重要的工程问题：如何避免测试污染？

假设测试 A 执行：

```python
bench.raw[0] = 999
```

如果测试 B 接下来继续使用同一个原始数组，它的输入就被意外改变了。

这称为 State Pollution（状态污染）。

为了理解项目如何解决这个问题，先掌握三个 Python 与 NumPy 概念。

### 4.1 浅拷贝、深拷贝与 NumPy View

| 操作            | 是否创建新对象 | 是否复制底层数据        |
| ------------- | ------- | --------------- |
| `b = a`       | 否       | 否               |
| `copy(a)`     | 是       | 对普通容器，仅浅层复制     |
| `deepcopy(a)` | 是       | 通常递归复制内部对象      |
| `a.view()`    | 是       | 否，共享 NumPy 数据内存 |
| `a.copy()`    | 是       | 是，复制数组数据        |

对于 Python 字典：

```python
from copy import copy, deepcopy
a = {"policy": {"min_f1": 0.2}}
b = copy(a)
c = deepcopy(a)
b["policy"]["min_f1"] = 0.8
print(a["policy"]["min_f1"])  # 0.8
print(c["policy"]["min_f1"])  # 0.2
```

浅拷贝创建新的外部字典，但内部 `policy` 字典仍然共享。

对于 NumPy：

```python
a = np.array([10, 20, 30])
b = a.view()
c = a.copy()
b[0] = 999
print(a)  # [999, 20, 30]
print(c)  # [10, 20, 30]
```

一个 ndarray 对象包含 Shape、Dtype、Strides 等元数据，以及保存实际数值的数据内存。View 可以拥有独立的数组对象，同时共享原数组的数据内存。

[image](https://www.google.com/s2/favicons?domain=https://numpy.org\&sz=32)

NumPy v2.5 Manual

项目希望利用 View 减少大数组的数据复制，因此必须限制写入。

### 4.2 真实源码：只读数组与资源视图

继续阅读 `Pool.use()`。

```python
base = self.cached
for a in (base.raw, base.y, base.ts, *base.x.values()):
    a.flags.writeable = Falseview = copy(base)
view.cfg = deepcopy(cfg)
view.task = deepcopy(base.task)
view.parts = tuple(d.copy(deep=True) for d in base.parts)
view.x = {k: v.view() for k, v in base.x.items()}
view.raw, view.y, view.ts = base.raw.view(), base.y.view(), base.ts.view()
```

这段源码实际上使用了三种不同的隔离策略。

#### 策略一：共享只读的大数组

```python
a.flags.writeable = False
```

将原始数据、标签、时间戳及模型输入设置为只读。

随后创建 View。

```python
view.raw = base.raw.view()
```

新创建的 View 会继承底层数组的只读属性。

[image](https://www.google.com/s2/favicons?domain=https://numpy.org\&sz=32)

NumPy v2.5 Manual

因此：

```python
view.raw[0] = 999
```

会触发 `ValueError`。

共享的数组可以被读取，但普通数组赋值操作会被拒绝。

如果某个测试确实需要修改数据，则创建自己的可写副本。

例如项目真实非法输入测试：

```python
x = bench.x["kpi"][:1].copy()
variants = {"nan": {"kpi": x * np.nan}, ...}
```

这样构造非法输入时就不会污染缓存数据。

#### 策略二：复制可变配置与任务状态

```python
view.cfg = deepcopy(cfg)
view.task = deepcopy(base.task)
view.parts = tuple(d.copy(deep=True) for d in base.parts)
```

配置字典、Task Adapter 以及项目当前的数值型 DataFrame 被复制到每个测试自己的资源视图。

如果测试 A 修改：

```python
view.task.meta["mean"] = 0
```

测试 B 仍然可以从基础资源取得原来的标准化均值。

#### 策略三：共享昂贵的模型资源

```python
view = copy(base)
```

这里的浅拷贝创建一个新的 Resources 对象，但默认共享原有属性中引用的对象。

后续代码显式替换了 `cfg`、`task`、`parts`、`x`、`raw`、`y`、`ts`。

例如，`sessions` 没有被重新创建，因此：

```python
view.sessions is base.sessions  # True
```

这正是不同测试能够共享同一个模型会话的原因。

最终对象关系：

| 资源              | 隔离策略   |
| --------------- | ------ |
| 配置字典            | 深拷贝    |
| Task Adapter    | 深拷贝    |
| DataFrame       | 数据复制   |
| NumPy 输入数组      | 共享只读内存 |
| `sessions`      | 共享     |
| `ExitStack`     | 共享     |
| `counts`        | 共享     |
| `initial_state` | 共享     |

`Registry` 同样保留了共享引用。因此当前设计能够保护常用测试路径，但还不是可以隔离任意可变对象的完整沙箱。

#### 为什么 PyTorch Backend 又需要 `.copy()`？

真实 `backends.py`：

```python
torch.from_numpy(x[k] if x[k].flags.writeable else x[k].copy())
```

`torch.from_numpy()` 可能直接共享 NumPy 数组的数据内存。

因此当输入数组为只读时，项目先复制一份可写数组，再转换为 Tensor，避免模型使用共享的只读输入内存时产生潜在问题。

这意味着资源复用减少了重复 CSV 解析、标准化和窗口构造，但 PyTorch 推理过程中仍可能存在输入数组复制成本。

### 4.3 如果模型权重被修改怎么办？

仅保护数据是不够的，因为模型本身也是可变对象。

例如：

```python
with torch.no_grad():
    next(model.parameters()).add_(1)
```

这会直接修改模型的第一个参数张量。

`torch.no_grad()` 只关闭梯度记录，`add_()` 仍然会原地修改张量。

#### 项目的真实模型状态检查

`resources.py`：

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

返回两个元组。

第一个：

```python
tuple(m.training for m in net.modules())
```

记录模型及各子模块处于训练模式还是评估模式。

例如调用：

```python
net.train()
```

可能改变此前保存的模型状态。

第二个：

```python
tuple((id(p), p._version) for p in [*net.parameters(), *net.buffers()])
```

同时检查：

| 属性           | 含义                                |
| ------------ | --------------------------------- |
| Parameter    | 模型参数，例如卷积层权重                      |
| Buffer       | 模型中保存的非训练参数，例如 Autoencoder 的 Mask |
| `id(p)`      | 当前 Python 对象身份                    |
| `p._version` | PyTorch Tensor 的内部版本计数            |

常规原地修改会使 Tensor 的版本计数发生变化。

在第一次加载 PyTorch Backend 时，项目保存：

```python
self.initial_state[name] = self.model_state()
```

测试结束后，再比较当前模型状态与初始状态。

这种方式避免每次测试结束时都对所有权重进行完整复制或逐元素比较。

需要注意，`_version` 是 PyTorch 内部属性，该检查并不能证明所有可能的模型状态修改都被检测到。

### 4.4 什么时候主动销毁缓存？

`Pool.use()` 最后的真实代码：

```python
torch.set_num_threads(1)
try:
    yield view
except BaseException:
    self.close()
    raise
finally:
    if (
        not reuse
        or ("torch" in base.sessions and base.model_state() != base.initial_state["torch"])
        or any(s.session is None for s in base.sessions.values())
    ):
        self.close()
```

核心是 `finally`，无论通过上下文管理器正常退出还是发生异常，都会执行其中的状态检查。

| 条件               | 处理   |
| ---------------- | ---- |
| 关闭资源复用           | 销毁缓存 |
| PyTorch 模型状态改变   | 销毁缓存 |
| 某个 Backend 会话已关闭 | 销毁缓存 |
| 状态正常             | 保留缓存 |

同时，直接在 `with pool.use(...)` 内发生并传播的异常会进入 `except BaseException`，关闭资源后重新抛出异常。

不过，在 Pytest 的 yield Fixture 中，测试函数发生的断言失败通常由 Pytest 捕获，再通过 Fixture teardown 恢复生成器。因此不能简单认为每一次测试断言失败都会自动进入这里的 `except`。

这套方案的核心思想是：

**共享昂贵资源、限制普通写入、复制可变状态，并在发现模型状态变化时使缓存失效。**

## 五、真实集成测试与资源复用实验

### 5.1 项目如何验证资源隔离确实有效？

真实源码 `tests/integration/test_cache.py`：

```python
def test_cache_isolation(cfg):
    counts = Counter()
    pool = Pool(counts)
    try:
        with pool.use(cfg, True) as r:
            a = r.session("ort")
            net = r.session("torch")
            with pytest.raises(ValueError):
                r.raw[0] = 1
            r.parts[0].iloc[0, 1] = -999
            r.task.meta["mean"] = 0
        with pool.use(cfg, True) as r:
            assert r.session("ort") is a
            assert r.parts[0].iloc[0, 1] != -999 and r.task.meta["mean"] != 0
            with torch.no_grad():
                next(net.session.parameters()).add_(1)
        with pool.use(cfg, True) as r:
            assert r.session("ort") is not a
        assert counts["data_loads"] == 2
```

> **粘贴稿说明**　此处代码在 try 语句块内中断，保留已提供的片段。

这个集成测试包含三个连续的资源使用场景。

| 阶段      | 测试操作                    | 验证内容           |
| ------- | ----------------------- | -------------- |
| 第一次获取资源 | 修改只读数组                  | 必须被拒绝          |
| 第一次获取资源 | 修改 DataFrame 和 Task 元数据 | 允许修改测试自己的副本    |
| 第二次获取资源 | 检查 ORT 对象身份             | 原模型会话成功复用      |
| 第二次获取资源 | 检查数据及元数据                | 上一个测试的修改没有污染缓存 |
| 第二次获取资源 | 原地修改 PyTorch 权重         | 应触发模型状态变化      |
| 第三次获取资源 | 检查 ORT 对象身份             | 整个资源缓存已重新创建    |

为什么修改 PyTorch 模型后，ORT 模型也需要重新创建？

因为当前 Pool 缓存的是整个 Resources 对象。模型污染触发 `close()` 后，整个 Resources 中的 Backend 会话都被统一关闭。

最后：

```python
assert counts["data_loads"] == 2
```

验证第一次创建资源与污染后的重新创建共进行了两次数据加载。

该测试同时验证缓存命中、数据隔离、模型污染检测、缓存失效和资源清理，具有很高的工程价值。

另一个 `test_file_change()` 测试通过 `monkeypatch` 更换数据文件路径，在临时文件内容由 `old` 改为 `new` 后，检查 `fingerprint()` 是否发生变化。

### 5.2 `--isolated` 如何关闭资源复用？

回顾 Fixture：

```python
@pytest.fixture
def bench(cfg, pytestconfig, pool):
    with pool.use(cfg, not pytestconfig.getoption("--isolated")) as resource:
        yield resource
```

当命令行没有 `--isolated` 时：

```python
reuse = True
```

当指定：

```bash
python -m pytest --isolated
```

则：

```python
reuse = False
```

Pool 每次获取资源时都会重新创建 Resources，使用结束后将其关闭。

这使同一套代码能够在两种模式下进行对照实验。

### 5.3 为什么正好是54项功能测试？

实验脚本 [scripts/run_experiments.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_experiments.py?utm_source=chatgpt.com)：

```python
SUITES = ["smoke", "accuracy", "parity", "robustness"]
```

| 套件         | 测试项    |
| ---------- | ------ |
| smoke      | 15     |
| accuracy   | 2      |
| parity     | 1      |
| robustness | 36     |
| 合计         | **54** |

性能测试和版本回归测试被排除在这次资源复用对照实验之外。

前54项功能测试都使用 `bench` Fixture，适合对比这个资源管理机制。

#### 为什么模型加载次数也是54次？

具体分析：

- 数据质量测试有1项，不需要模型加载。
- parity 测试有1项，需要同时加载两个模型。
- 其余52项，每项需要一个模型。

因此 isolated 模式：

$$
0+2+52=54
$$

shared 模式下，Resources 中的 `sessions` 字典让两个后端分别只加载一次。

$$
54\longrightarrow2
$$

CSV 解析则由每个测试创建一次 Resources，降低为整组测试只创建一次 Resources。

$$
54\longrightarrow1
$$

需要严格区分，**这里的 CSV 解析次数降低，并不代表整个实验只访问了一次 CSV 文件。** `fingerprint()` 在每次 `Pool.use()` 时仍会读取文件字节以计算哈希。

### 5.4 实验怎样保证公平性？

真实脚本核心部分：

```python
for i in range(3):
    for name in ["isolated", "shared"] if i % 2 == 0 else ["shared", "isolated"]:
        options = ["tests/model", "-m", " or ".join(SUITES)]
        if name == "isolated":
            options += ["--isolated"]
        collect(name, [execute(root, f"{name}-{i}", options)])
```

两种模式各运行三次，并交替执行顺序。

| 轮次  | 执行顺序              |
| --- | ----------------- |
| 第1轮 | isolated → shared |
| 第2轮 | shared → isolated |
| 第3轮 | isolated → shared |

减少固定执行顺序对实验结果的影响。

脚本还检查每个模式的测试结果是否一致：

```python
sig[row["test_id"]] = (row["status"], row["actual"])
```

最终：

```python
if not sig or sig != signatures[0] or counters["windows"] != modes[0]["windows"]:
    raise ValueError("execution populations or metrics differ")
```

实验要求：

- 测试 ID 完全一致。
- 测试状态完全一致。
- `record()` 中记录的实际测试指标一致。
- 处理的窗口数量完全一致。

因此可以验证两种执行模式完成了相同的功能测试工作，而没有通过减少测试内容来获得时间收益。

### 5.5 实际实验结果

根据仓库历史 [efficiency.csv](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/p0/summaries/efficiency.csv?utm_source=chatgpt.com)，以三次实验的中位数计算：

| 指标          | Isolated | Shared   | 降幅         |
| ----------- | -------- | -------- | ---------- |
| 测试项数量       | 54       | 54       | —          |
| 数据加载次数      | 54       | 1        | 98.15%     |
| 模型加载次数      | 54       | 2        | 96.30%     |
| 推理评估窗口计数    | 203020   | 203020   | —          |
| Pytest 会话耗时 | 2.9465 s | 1.8394 s | **37.57%** |
| 完整进程耗时      | 7.2303 s | 6.2106 s | **14.10%** |

模型加载次数

Isolated

**54**

Shared

**2**

Pytest 会话耗时

Isolated

**2.95s**

Shared

**1.84s**

完整进程耗时

Isolated

**7.23s**

Shared

**6.21s**

#### 为什么会话耗时降低37.57%，完整进程耗时仅降低14.10%？

两项指标的计时范围不同。

`pytest_s` 来自：

```python
perf_counter() - config.started
```

`config.started` 在 `pytest_configure()` 中初始化。

而 `wall_s` 来自实验脚本：

```python
start = perf_counter()
proc = subprocess.run(...)
duration = perf_counter() - start
```

完整进程的时间还包含 Python 进程启动、导入 PyTorch 和 ONNX Runtime、加载插件、框架初始化及进程退出等额外开销。

资源复用主要优化测试过程内部的重复数据加载与模型初始化。

因此：

$$
\text{Pytest降幅} = \frac{2.9465-1.8394}{2.9465} \approx37.57\%
$$

$$
\text{完整进程降幅} = \frac{7.2303-6.2106}{7.2303} \approx14.10\%
$$

这里存在很有价值的工程经验，**局部模块的优化收益会受到完整系统中其他耗时的影响。**

## 六、独立实战与本节速记

### 6.1 如何独立复现资源隔离测试？

准备好项目数据与模型制品后，运行：

```bash
python -m pytest tests/integration/test_cache.py -v --results reports/cache_test.json
```

重点观察两个测试：

```text
test_cache_isolation
test_file_change
```

可以尝试在本地将以下源码：

```python
view.task = deepcopy(base.task)
```

暂时修改为：

```python
view.task = base.task
```

**预期结果**

`test_cache_isolation()` 中，对 Task 元数据的修改可能污染基础资源，导致下面的断言失败：

```python
assert r.task.meta["mean"] != 0
```

这是理解深拷贝实际价值最有效的实验之一。实验结束后恢复原代码。

### 6.2 如何手动对比资源复用模式？

分别执行相同的54项功能测试。

```bash
python -m pytest tests/model -m "smoke or accuracy or parity or robustness" --isolated --results reports/isolated.json

python -m pytest tests/model -m "smoke or accuracy or parity or robustness" --results reports/shared.json
```

之后读取两个报告，查看 `counters` 和 `elapsed_s` 字段。

例如：

```python
import json
for mode in ["isolated", "shared"]:
    with open(f"reports/{mode}.json", encoding="utf8") as f:
        report = json.load(f)
    print(mode, report["counters"], report["elapsed_s"])
```

若需要复现仓库中更完整的三轮交替对照实验，可以使用：

```bash
python scripts/run_experiments.py --out experiments/reproduce-cache
```

该脚本也会执行后续完整测试与性能实验，并更新 `reports/` 中的部分报告文件。

### 6.3 最终速记

| 技术                 | 必须理解的核心              |
| ------------------ | -------------------- |
| Session Fixture    | 整次测试会话共享 Pool        |
| Function Fixture   | 每个测试项获得独立资源视图        |
| `Resources`        | 管理数据、模型、Task 与推理会话   |
| Lazy Loading       | 后端在第一次需要时才加载         |
| `ExitStack`        | 统一管理动态创建的后端会话        |
| `fingerprint()`    | 根据配置与文件内容生成缓存键       |
| `deepcopy()`       | 隔离可变配置与任务状态          |
| NumPy View         | 创建新数组对象并共享数据内存       |
| 只读数组               | 阻止常规数据修改导致污染         |
| 模型版本计数             | 检测常见的 PyTorch 参数原地修改 |
| Cache Invalidation | 状态变化后关闭并重新创建资源       |
| `--isolated`       | 在相同框架中关闭资源复用         |

**最重要的工程贡献总结：**

通过 session 级资源池、function 级资源视图、延迟加载、基于内容哈希的缓存键，以及数据只读与模型状态检查机制，在保持54项功能测试及记录指标一致的条件下，实现模型加载次数54→2、CSV 解析次数54→1，Pytest 会话耗时降低37.57%。

本节已核对真实源码和历史实验数据，没有修改仓库或重新执行实验。上述状态检查针对项目当前的单进程测试场景，尚不能作为任意并发场景下的完全隔离保证。

**下一节，第10课：AI 模型测试用例设计。** 将集中学习契约测试、数值一致性、模型准确性和鲁棒性测试的具体设计。
