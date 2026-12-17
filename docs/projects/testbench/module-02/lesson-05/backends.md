---
title: 模块二 · 第5课：Backend 抽象层与 ONNX Runtime
label: Backend 抽象层与 ONNX Runtime
order: 1
tags:
  - Backend
  - ONNX Runtime
  - TensorDict
  - PyTorch
---
# 模块二 · 第5课：Backend 抽象层与 ONNX Runtime

**模块二：模型部署与多后端推理架构｜建议学习时间：90分钟**

这一节非常重要。不仅是因为 ONNX Runtime 是模型部署领域的重要技术，更因为本节涉及的软件架构思想，可以迁移到 AI Infra、自动化测试平台、Agent 框架以及绝大多数软件开发工作中。

如果说上一节解决了**如何获得可部署的模型**，那么这一节解决的是：

**如何设计一个统一的推理框架，让不同类型的模型推理后端能够被同一套测试平台调用？**

我已经重新读取 GitHub 仓库中的 `backends.py`、`registry.py`、`test_contracts.py`、`test_validation.py` 全部源码，并补充阅读了 `resources.py`、`tasks.py` 和架构文档。

## 0. 本节学习安排

| 优先级 | 内容                    | 时间   |
| --- | --------------------- | ---- |
| P0  | 推理框架、推理引擎、推理后端        | 10分钟 |
| P0  | 抽象、接口、继承、多态、解耦        | 15分钟 |
| P0  | Backend 基类与输入输出契约     | 20分钟 |
| P0  | PyTorchBackend 源码     | 10分钟 |
| P0  | ONNXRuntimeBackend 源码 | 15分钟 |
| P0  | 工厂模式、资源生命周期、真实测试      | 10分钟 |
| P0  | 独立编程、面试与主动回忆          | 10分钟 |
| P1  | 线程配置、内存共享、Provider    | 穿插学习 |
| P2  | CUDA Kernel、算子融合底层实现  | 暂时跳过 |

本节所有 P0 都直接服务 AI 测试平台岗位，其中**统一接口、输入输出契约和后端可扩展性**是最值得在面试中展开的工程内容。

## 1. 什么是推理后端、推理引擎、推理框架？

### 1.1 首先理解什么是推理

上一节已经生成了两个模型文件：

```text
artifacts/models/conv1d/v1/
├── weights.pt
├── model.onnx
└── manifest.json
```

这些文件本身是静态的数据，不会主动进行任何计算。

假设现在有32个已经标准化的通信 KPI 窗口：

```python
x.shape  # (32, 1, 96)
x.dtype  # float32
```

我们希望将这些窗口输入 Autoencoder，得到重构结果：

$$
\hat{x}=f_{\theta}(x)
$$

这个使用训练好的模型计算输出的过程，就是**推理（Inference）**。

但是，具体是谁负责执行卷积、矩阵乘法、激活函数等计算呢？

答案就是运行模型的软件系统，例如 PyTorch、ONNX Runtime。

### 1.2 推理领域的几个概念

| 概念           | 白话解释                 | 例子                                    |
| ------------ | -------------------- | ------------------------------------- |
| 模型           | 数学计算逻辑及参数            | Autoencoder、YOLOX                     |
| 模型格式         | 如何描述和保存模型            | ONNX                                  |
| 推理引擎         | 实际执行模型计算的软件          | ONNX Runtime、TensorRT                 |
| 推理框架         | 支持模型推理的一套软件系统，范围可能更广 | ONNX Runtime、vLLM                     |
| 推理后端 Backend | 从上层系统视角看，负责实际执行推理的实现 | 项目的 PyTorchBackend、ONNXRuntimeBackend |
| 硬件           | 最终执行运算的物理设备          | CPU、GPU、NPU                           |

这些术语在行业中存在一定重叠，并没有完全统一的划分标准。

特别是 Backend，它是一个相对概念。

在你的项目里，PyTorch 和 ONNX Runtime 被封装为两个后端；而在 ONNX Runtime 内部，还可以选择不同的硬件执行后端，即 Execution Provider。

### 1.3 PyTorch、ONNX、ORT、TensorRT 的区别

```mermaid
flowchart TD
  A["weights.pt<br/>参数与 Buffer"]
  B["model.onnx<br/>计算图与权重"]
  C["PyTorch<br/>重建结构并执行 forward"]
  D["ONNX Runtime<br/>加载并执行 ONNX 计算图"]
  E["PyTorch CPU 运算"]
  F["CPUExecutionProvider"]
  G["CPU 硬件"]
  A --> C --> E --> G
  B --> D --> F --> G
```

你的项目目前实现的两条推理路径

| 技术                | 能否训练       | 能否执行推理 | 特点                  |
| ----------------- | ---------- | ------ | ------------------- |
| PyTorch           | 能          | 能      | 训练灵活，也能直接推理         |
| ONNX              | 不是训练框架     | 本身不能执行 | 描述模型计算图             |
| ONNX Runtime（ORT） | 本项目不涉及训练能力 | 能      | 跨平台模型执行与优化          |
| TensorRT          | 不用于常规模型训练  | 能      | 面向 NVIDIA GPU 的推理优化 |

为什么已经有 PyTorch，还要使用 ONNX Runtime？

因为训练与部署的目标不完全一样。部署通常更加关注延迟、吞吐量、内存占用、跨平台兼容性等，而专门的推理引擎可以针对这些目标进行优化。

不过，ORT 并不保证在所有模型和硬件上都比 PyTorch 快。这也是为什么你的项目需要实际 Benchmark。

## 2. 软件架构基础：为什么需要 Backend 抽象层？（P0）

这一部分我会从最基础的概念讲起。你需要真正理解为什么程序员要设计抽象类、接口，而不是仅仅记住这些名词。

### 2.1 如果没有 Backend，会发生什么？

假设你的项目没有 `backends.py`，那么编写模型测试时，可能需要这样做：

```python
# 反例：假设没有 Backend 抽象层
if engine == "torch":
    model = reg.model()
    with torch.inference_mode():
        out = model(torch.from_numpy(x["kpi"])).numpy()
elif engine == "ort":
    session = ort.InferenceSession(str(reg.path("ort")))
    out = session.run(["reconstruction"], x)[0]
```

这种写法本身没有错。但是你的项目有准确性测试、一致性测试、鲁棒性测试、性能测试、回归测试等大量测试场景。

如果每种测试都需要写一遍这样的判断，会导致：

- 测试代码必须了解每一个推理框架的 API。
- 模型加载逻辑被重复编写。
- 输入输出检查逻辑容易不一致。
- 新增 TensorRT 后端时，需要修改大量已有测试。
- 维护成本随着后端数量和测试场景数量增加。

你的项目采用的解决方案是：**将不同推理框架的差异封装到 Backend 内部，对外暴露统一接口。**

项目中真实的测试代码是这样的：

```python
s = bench.session(engine)
out = s.infer(x)
```

无论 `engine` 是 `"torch"` 还是 `"ort"`，测试代码都不需要改变。

这就是整个 Backend 架构的价值。

### 2.2 项目的实际软件架构

```mermaid
flowchart TD
  A["Test Engine / Resources<br/>负责测试调度、数据准备和结果分析<br/>session(engine).infer(x)"]
  B["Backend 统一抽象层<br/>load() · infer() · run() · close()<br/>统一生命周期、数据协议和契约校验"]
  C["PyTorchBackend<br/>实现 PyTorch 专属逻辑<br/>load() / run()"]
  D["ONNXRuntimeBackend<br/>实现 ORT 专属逻辑<br/>load() / run()"]
  E["PyTorch API"]
  F["ONNX Runtime API"]
  A --> B
  B --> C --> E
  B --> D --> F
```

上层代码只需要知道 Backend 能提供什么功能，不需要了解这些功能是如何实现的。

### 2.3 六个重要的软件架构概念

全部结合你的真实项目理解。

| 概念               | 白话解释               | 项目中的体现                      |
| ---------------- | ------------------ | --------------------------- |
| Abstraction 抽象   | 提取不同事物的共同特征        | PyTorch 和 ORT 都需要加载模型、执行推理  |
| Interface 接口     | 规定使用者如何调用功能        | `infer(x)`、`load()`         |
| Encapsulation 封装 | 将复杂实现隐藏在对象内部       | 调用 `infer()` 不必知道 ORT 的 API |
| Inheritance 继承   | 子类复用父类的属性和方法       | `PyTorchBackend(Backend)`   |
| Polymorphism 多态  | 相同调用方式，产生不同类型对应的行为 | `self.run(x)` 调用不同子类实现      |
| Decoupling 解耦    | 减少模块对彼此具体实现的依赖     | 测试代码不直接依赖 PyTorch 或 ORT API |

举一个最关键的例子：

```python
s.infer(x)
```

这行代码同时体现了：

- **抽象：** 不同后端都具有推理能力。
- **接口：** 都接受统一格式的 `x`。
- **封装：** 不暴露底层推理实现。
- **多态：** 根据 `s` 的实际类型执行不同计算。
- **解耦：** 测试代码无需直接调用具体推理框架。

因此，软件架构不是为了让代码看起来高级，而是为了控制复杂度、减少重复、降低修改成本。

### 2.4 如果以后新增 TensorRT 呢？

理想情况下，新增一个后端主要需要：

```python
# 架构示意，当前项目尚未实现 TensorRTBackend
class TensorRTBackend(Backend):
    def load(self):
        ...  # 加载 TensorRT Engine
    def run(self, x):
        ...  # 执行 TensorRT 推理
```

然后将其注册到工厂函数中。

大量已有的通用测试逻辑可以继续复用。

但实际接入 TensorRT 还需要扩展制品管理、设备配置、显存管理、同步机制和测试覆盖范围，不能只写这两个方法就认为部署完成了。

## 3. ABC、abstractmethod、Protocol、Self（P0）

文件：[backends.py](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/src/ai_model_testbench/backends.py?utm_source=chatgpt.com)

项目中的导入：

```python
from abc import ABC, abstractmethod
from typing import Self
```

它们都是 Python 标准库提供的功能，不是 PyTorch 或 ONNX Runtime 的 API。

### 3.1 什么是抽象基类 ABC？

项目源码：

```python
class Backend(ABC):
    @abstractmethod
    def load(self) -> None: ...
    @abstractmethod
    def run(self, x: TensorDict) -> TensorDict: ...
```

ABC 是 Abstract Base Class（抽象基类）的缩写。

你可以把它理解为一个**具有部分通用实现，同时对子类提出强制要求的基础类**。

这里规定：任何具体 Backend 都必须实现 `load()` 和 `run()`。

如果直接执行：

```python
Backend(reg)
```

Python 会抛出 `TypeError`，因为 Backend 仍然包含尚未实现的抽象方法。

如果你定义了一个子类，却忘记实现 `run()`：

```python
# 演示代码
class MyBackend(Backend):
    def load(self):
        pass
obj = MyBackend(reg)
```

同样无法成功实例化。

`@abstractmethod` 正是用于建立这种约束。

[image](https://www.google.com/s2/favicons?domain=https://docs.python.org\&sz=32)

Python 3.11.18 documentation

这里的 `...` 是 Python 的 `Ellipsis` 对象，用作占位符，表示暂不提供具体方法实现。真正使方法成为抽象方法的是 `@abstractmethod`，而不是 `...`。

### 3.2 继承之后，子类拥有什么？

```python
class PyTorchBackend(Backend):
    def load(self):
        ...
    def run(self, x):
        ...
```

虽然 PyTorchBackend 没有重新定义 `infer()`、`warmup()`、`close()`，但仍然可以使用它们，因为这些方法继承自 Backend。

| 方法           | Backend 父类 | PyTorchBackend | ONNXRuntimeBackend |
| ------------ | ---------- | -------------- | ------------------ |
| `__init__()` | 通用实现       | 继承             | 继承                 |
| `infer()`    | 通用实现       | 继承             | 继承                 |
| `warmup()`   | 通用实现       | 继承             | 继承                 |
| `close()`    | 通用实现       | 继承             | 继承                 |
| `load()`     | 抽象方法       | 具体实现           | 具体实现               |
| `run()`      | 抽象方法       | 具体实现           | 具体实现               |

这是一种常见的软件设计思想：**将共性放在父类，将差异放在子类。**

### 3.3 ABC 与 Protocol 有什么区别？

你的项目同时使用了这两种机制。

`backends.py` 使用：

```python
class Backend(ABC):
    ...
```

而下一节将学习的 `tasks.py` 使用：

```python
from typing import Protocol
class Task(Protocol):
    def preprocess(self, raw: np.ndarray) -> TensorDict: ...
    def postprocess(self, x: TensorDict, out: TensorDict) -> tuple: ...
    def evaluate(self, y: np.ndarray, result: tuple) -> dict: ...
```

有意思的是，真实任务类并没有显式继承 Task：

```python
class AnomalyDetectionTask:
    ...
```

| 对比         | ABC            | Protocol           |
| ---------- | -------------- | ------------------ |
| 核心目的       | 抽象基类与继承体系      | 描述对象应当具备的方法和属性     |
| 项目中的实现方式   | 子类显式继承 Backend | 实现所要求的方法即可         |
| 是否能够复用父类代码 | 可以             | 主要用于描述接口，也可以提供默认实现 |
| 主要检查机制     | 抽象方法的运行时实例化限制  | 静态类型检查             |
| 项目使用位置     | 推理后端           | 任务适配器              |

Protocol 背后的思想叫 Structural Typing（结构化类型）：一个对象是否满足某个接口，主要取决于它具有哪些方法及属性，而不一定取决于继承关系。

[image](https://www.google.com/s2/favicons?domain=https://docs.python.org\&sz=32)

Python 3.12.16 documentation

当前项目的 Task Protocol 没有被设置为运行时检查协议，所以它不会在每次调用时自动验证任务对象。

### 3.4 Self 是什么？

源码：

```python
def __enter__(self) -> Self:
    self.load()
    return self
```

`Self` 是一种类型注解，表示当前类对应的实例类型。

如果进入的是 PyTorchBackend 对象，那么返回类型可以被类型检查工具理解为 PyTorchBackend；如果是 ONNXRuntimeBackend，则对应 ONNXRuntimeBackend。

注意区分：

| 写法     | 含义             |
| ------ | -------------- |
| `self` | 当前对象本身，是运行时变量  |
| `Self` | 表示当前类实例类型的类型注解 |

它不会改变程序的实际执行行为。

## 4. TensorDict：为什么项目使用字典传递张量？（P0）

这是整个项目最重要的数据结构之一。

真实源码：

```python
TensorDict = dict[str, np.ndarray]
```

这不是新建了一个特殊的字典类，而是创建一个类型别名（Type Alias）。

表示：

- Key 是字符串。
- Value 是 NumPy 的 `ndarray` 对象。

### 4.1 真实输入输出的数据结构

假设本次推理包含32个 KPI 窗口。

输入：

```python
x = {
    "kpi": np.ndarray(...)  # Shape=(32, 1, 96), dtype=float32
}
```

输出：

```python
y = {
    "reconstruction": np.ndarray(...)  # Shape=(32, 1, 96)
}
```

以上为数据结构示意，`...` 不是实际数据。

对应的 Manifest：

```python
inputs = {"kpi": {"shape": ["batch", 1, 96], "dtype": "float32"}}
outputs = {"reconstruction": {"shape": ["batch", 1, 96], "dtype": "float32"}}
```

一定要区分这两种字典：

| 数据结构                       | 存储内容        |
| -------------------------- | ----------- |
| TensorDict                 | 实际参与推理的张量数据 |
| Manifest 中的 inputs/outputs | 张量应该满足的规格   |

一个是实际数据，一个是描述实际数据的规则。

### 4.2 为什么不直接传递一个 Tensor？

对于你的 Autoencoder，只有一个输入、一个输出，直接使用 Tensor 当然也可以。

但是更复杂的模型可能存在多个输入，例如一个模型同时需要：

```python
{
    "kpi": kpi_array,
    "attention_mask": mask_array,
    "timestamps": time_array
}
```

这是扩展示例，不是当前 Autoencoder 的输入。

通过名称进行传递，可以明确区分每个张量的用途，而不是依赖它们在列表中的位置。

### 4.3 为什么选择 NumPy，而不是 torch.Tensor？

因为项目希望建立框架无关的数据边界。

```mermaid
flowchart TD
  A["统一输入：TensorDict<br/>dict[str, np.ndarray]"]
  B["PyTorchBackend<br/>NumPy → torch.Tensor<br/>模型 forward<br/>torch.Tensor → NumPy"]
  C["ORT Backend<br/>NumPy 输入<br/>session.run()<br/>NumPy 输出"]
  D["统一输出：TensorDict<br/>后处理、评估和测试无需区分框架"]
  A --> B & C
  B & C --> D
```

当前项目仅执行 CPU 推理，因此使用 NumPy 作为统一数据接口是一种简单、实用的设计。

但是如果以后扩展到 GPU 大模型推理，就需要考虑 NumPy 接口是否会引入额外的 CPU/GPU 数据传输。这时可能需要设备张量、DLPack 或 ORT I/O Binding 等机制。

这些属于后续部署优化知识，本阶段不需要展开。

## 5. 输入输出契约：check() 函数（P0，极其重要）

对于 AI 测试平台岗位，这个函数的面试价值甚至不亚于 ONNX Runtime 本身。

### 5.1 什么是 Contract（契约）？

软件契约是对模块之间交互规则的明确约定。

你的模型要求：

```python
{"kpi": {"shape": ["batch", 1, 96], "dtype": "float32"}}
```

这意味着任何传入模型的数据，都应该满足：

- 名称为 `kpi`。
- 数据类型为 NumPy 数组。
- Dtype 为 float32。
- 必须是三维张量。
- 通道数为1。
- 窗口长度为96。
- Batch 不为空。
- 数值不能包含 NaN、Inf。

如果不提前检查，错误可能在卷积层内部才暴露，甚至模型可以正常执行却返回不可信的结果。

因此你的项目不仅检查输入，也检查模型输出。

### 5.2 完整真实源码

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

函数输入有三个：

| 参数        | 类型         | 作用                |
| --------- | ---------- | ----------------- |
| `tensors` | TensorDict | 实际张量              |
| `specs`   | dict       | 期望满足的张量规范         |
| `dims`    | dict       | 保存已经确定的动态维度       |
| 返回值       | None       | 检查成功则正常结束，失败则抛出异常 |

接下来逐层理解。

### 5.3 第一层：名称检查

```python
if tensors.keys() != specs.keys():
    raise ValueError(...)
```

例如：

```python
tensors = {"other": array}
specs = {"kpi": {"shape": ["batch", 1, 96], "dtype": "float32"}}
```

因为名称不一致，程序会立即拒绝输入。

字典的 `keys()` 返回键的视图，这里的比较不要求键的排列顺序完全一致，但要求键集合一致。

因此少传、多传或者传错名字都会被拒绝。

### 5.4 第二层：数据类型检查

```python
if not isinstance(array, np.ndarray) or array.dtype != np.dtype(spec["dtype"]):
    raise TypeError(...)
```

两个条件分别检查：

```python
isinstance(array, np.ndarray)
array.dtype == np.dtype("float32")
```

需要区分对象类型和数值类型：

| 数据                               | 对象类型         | Dtype                 |
| -------------------------------- | ------------ | --------------------- |
| `np.zeros((1,1,96))`             | ndarray      | 默认 float64            |
| `np.zeros((1,1,96), np.float32)` | ndarray      | float32               |
| `torch.zeros(1,1,96)`            | torch.Tensor | 通常 float32            |
| Python 列表                        | list         | 没有 ndarray 的 dtype 属性 |

当前契约只允许第二种。

特别注意：NumPy 默认创建的浮点数组通常是 float64，而 PyTorch 默认创建的浮点 Tensor 通常是 float32。这是非常常见的部署错误来源。

### 5.5 第三层：Rank 检查

```python
shape = spec["shape"]
if array.ndim != len(shape):
    raise ValueError(f"{name} rank")
```

Rank 就是张量的维度数量。

| Shape         | Rank |
| ------------- | ---- |
| `[96]`        | 1    |
| `[1,96]`      | 2    |
| `[32,1,96]`   | 3    |
| `[32,1,96,1]` | 4    |

Rank 正确不代表 Shape 正确。

例如 `[32,2,128]` 同样是三维张量，但是不符合当前模型规范，所以还需要检查每个维度的大小。

### 5.6 第四层：动态维度与固定维度检查

这是 `check()` 中最需要理解的几行。

```python
for dim, size in zip(shape, array.shape):
    expected = dims.setdefault(dim, size) if isinstance(dim, str) else dim
    if not size or expected not in (None, size):
        raise ValueError(...)
```

先看 `zip()`：

```python
shape = ["batch", 1, 96]
array.shape = (32, 1, 96)
list(zip(shape, array.shape))
```

得到：

```python
[("batch", 32), (1, 1), (96, 96)]
```

循环逐个比较期望维度与实际维度。

对于固定维度，例如 `96`：

```python
expected = 96
```

实际维度必须是96。

但对于动态维度 `"batch"`，不能直接与32比较，因此代码使用了 `setdefault()`。

### 5.7 setdefault() 到底是什么？

`setdefault()` 是 Python 字典的内置方法。

```python
dims = {}
dims.setdefault("batch", 32)
# 返回32，字典变为 {"batch": 32}
dims.setdefault("batch", 16)
# 仍然返回32，字典不会被覆盖
```

也就是说：

| 情况       | 行为          |
| -------- | ----------- |
| Key 不存在  | 插入默认值，并返回该值 |
| Key 已经存在 | 返回已有值，不修改它  |

为什么这里需要这个函数？

因为项目不仅要求输入和输出分别合法，还要求**输入与输出之间共享的动态维度一致**。

例如输入32个窗口，模型也必须输出32个重构窗口，而不是输出31个。

在 `Backend.infer()` 中：

```python
dims = {}
check(x, self.inputs, dims)
y = self.run(x)
check(y, self.outputs, dims)
```

两次 `check()` 使用的是同一个 `dims` 对象。

**动态维度契约演示**

<InferenceLab mode="dimensions">

输入 Batch

1

16

32

输出 Batch

1

16

32

第一次 check()：输入 [32, 1, 96]

`dims = {"batch": 32}`

第二次 check()：输出 [32, 1, 96]

expected = 32，size = 32

通过：输入与输出 Batch 一致

根据项目真实 check() 逻辑构建的教学演示。

</InferenceLab>

注意，每次 `infer()` 都会重新创建 `dims = {}`。

所以第一次推理可以是 Batch 32，下一次推理可以是 Batch 1。动态维度只在**同一次推理内部**要求一致，并不会被永久锁定。

另外：

```python
if not size or expected not in (None, size):
```

其中 `not size` 用于拒绝大小为0的维度；`expected not in (None, size)` 用于判断期望大小与实际大小是否不匹配，`None` 在这里表示不指定具体大小。

### 5.8 第五层：有限值检查

```python
if not np.isfinite(array).all():
    raise ValueError(f"nonfinite tensor {name}")
```

`np.isfinite()` 返回一个与输入形状相同的布尔数组。

```python
np.isfinite(np.array([1.0, np.nan, np.inf]))
# array([True, False, False])
```

`.all()` 检查其中是否所有元素都为 True。

这意味着只要张量中有一个 NaN 或正负无穷大，就会拒绝该张量。

对 AI 测试平台而言，这十分重要，因为 NaN 可能沿神经网络传播，导致最终评价指标失去意义。

### 5.9 综合判断

**张量契约测试模拟器**

<InferenceLab mode="contract">

正常输入

名称 **kpi**

Shape **[32,1,96]**

Dtype **float32**

通过全部检查

</InferenceLab>

为什么不让 Backend 自动转换错误的 dtype、自动增加维度、自动替换 NaN？

因为这是一个**测试平台**。如果默认自动修复所有错误，就可能掩盖模型输入接口中的真实缺陷，使测试结果产生误导。

当前选择的是显式检查、快速失败，而不是静默修复。

## 6. Backend 基类完整走读（P0）

下面是父类的完整真实源码，未省略任何方法。

```python
class Backend(ABC):
    session = None
    device = "cpu"
    def __init__(self, registry: Registry, threads: int = 1):
        self.reg = registry
        self.threads = threads
        meta = registry.metadata()
        self.inputs = meta["inputs"]
        self.outputs = meta["outputs"]
    def __enter__(self) -> Self:
        self.load()
        return self
    def __exit__(self, *args) -> None:
        self.close()
    def close(self) -> None:
        self.session = None
    def input_metadata(self) -> dict:
        return self.inputs
    def output_metadata(self) -> dict:
        return self.outputs
    def warmup(self, x: TensorDict, count: int) -> None:
```

> [!note]+ 粘贴稿说明
> 这段基类代码在 warmup 的声明处中断。后文分段讲解了各方法。

### 6.1 init()：对象初始化

```python
def __init__(self, registry: Registry, threads: int = 1):
    self.reg = registry
    self.threads = threads
    meta = registry.metadata()
    self.inputs = meta["inputs"]
    self.outputs = meta["outputs"]
```

当执行：

```python
obj = PyTorchBackend(reg, threads=1)
```

因为 PyTorchBackend 没有定义自己的 `__init__()`，所以自动使用父类的构造函数。

此时对象内部的数据是：

| 属性             | 类型       | 实际内容                |
| -------------- | -------- | ------------------- |
| `self.reg`     | Registry | 模型制品管理对象            |
| `self.threads` | int      | 1                   |
| `self.inputs`  | dict     | KPI 输入规格            |
| `self.outputs` | dict     | Reconstruction 输出规格 |
| `self.session` | 初始为 None | 尚未加载模型              |
| `self.device`  | str      | `"cpu"`             |

注意：`session` 和 `device` 最初定义在类内部、方法之外，因此属于类属性。当子类加载模型并执行 `self.session = ...` 时，会创建对应实例的属性。

不同 Backend 实例可以拥有不同的模型会话。

### 6.2 为什么构造函数不直接加载模型？

因为**创建一个用于管理模型的对象**，和**实际加载模型并占用计算资源**，是两个不同的操作。

```python
obj = PyTorchBackend(reg)
```

此时读取了元数据，但没有加载模型权重。

```python
obj.load()
```

这时才真正加载模型。

模型加载可能涉及磁盘读取、模型初始化、计算图优化和内存分配。如果构造对象时必须立即加载模型，就不利于按需使用资源和管理生命周期。

这种分离也是下一节实现懒加载和后续缓存复用的基础。

### 6.3 infer()：整个项目最核心的推理入口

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

一定要记住，`infer()` 和 `run()` 不同。

| 方法        | 作用              | 谁实现 |
| --------- | --------------- | --- |
| `load()`  | 加载模型，建立推理环境     | 子类  |
| `run()`   | 执行某个框架特定的模型推理   | 子类  |
| `infer()` | 提供统一推理流程及输入输出检查 | 父类  |

infer(x)

统一入口

检查 session

模型必须已加载

check(x, self.inputs, dims)

输入名称、Shape、Dtype、有限值

self.run(x)

实际调用 PyTorch 或 ORT

check(y, self.outputs, dims)

输出契约及共享动态维度

return y

返回统一 TensorDict

这里存在一个重要的设计模式：**Template Method（模板方法模式）**。

父类定义整体算法流程，将其中需要因后端而异的步骤交给子类实现。

在你的项目里，父类已经规定了推理必须按照“检查输入 → 执行推理 → 检查输出”的顺序完成，而实际执行推理的 `run()` 由子类决定。

这是一个比简单封装 API 更有价值的工程设计。

### 6.4 warmup()：预热机制

```python
def warmup(self, x: TensorDict, count: int) -> None:
    for _ in range(count):
        self.infer(x)
```

Python 中 `_` 通常表示不需要使用的变量。

如果：

```python
obj.warmup(x, 20)
```

就是重复执行20次完整推理，但不保留这些输出。

为什么需要预热？

因为模型第一次执行可能涉及内存分配、计算库初始化、CPU 缓存建立等额外开销。直接将第一次推理时间作为模型稳定运行的延迟，可能不具有代表性。

预热通常用于测量稳态推理性能。

注意，冷启动时间本身也是重要的部署指标，不能因此忽略冷启动，只是应该将它与预热之后的延迟分别测量。第11课会详细讲解。

### 6.5 input_metadata() 与 output_metadata()

```python
def input_metadata(self) -> dict:
    return self.inputs
def output_metadata(self) -> dict:
    return self.outputs
```

这两个函数提供统一的元数据查询接口。

例如：

```python
obj.input_metadata()
```

返回：

```python
{"kpi": {"shape": ["batch", 1, 96], "dtype": "float32"}}
```

当前返回的是原始字典引用，不是深拷贝。这意味着调用者如果修改返回字典，有可能直接影响对象内部的规格。这是当前实现可以进一步强化封装的地方。

## 7. PyTorchBackend：真正执行 PyTorch 推理（P0）

现在进入具体子类。

### 7.1 完整真实源码

```python
class PyTorchBackend(Backend):
    provider = "torch.cpu"
    def load(self) -> None:
        torch.set_num_threads(self.threads)
        self.session = self.reg.model()
    @torch.inference_mode()
    def run(self, x: TensorDict) -> TensorDict:
        out = self.session(
            *(torch.from_numpy(x[k] if x[k].flags.writeable else x[k].copy()) for k in self.inputs)
        )
        if isinstance(out, dict):
            return {k: v.numpy() for k, v in out.items()}
        values = (out,) if isinstance(out, torch.Tensor) else out
        return dict(zip(self.outputs, (v.numpy() for v in values), strict=True))
```

这段代码很短，但是里面包含大量 Python 语法、PyTorch API 和工程设计知识。

### 7.2 load()：模型加载

```python
def load(self) -> None:
    torch.set_num_threads(self.threads)
    self.session = self.reg.model()
```

第一行：

```python
torch.set_num_threads(self.threads)
```

用于设置 PyTorch CPU 算子内部并行计算所使用的线程数量。

例如大型矩阵乘法，可以由多个线程共同完成。

但线程数量并不是越多越好，对于你的这种小型 Autoencoder，线程调度开销可能超过并行计算的收益。

此外，PyTorch 的这个线程设置属于进程级共享设置，而不是每个模型对象独立拥有的配置，因此当前项目采用串行方式进行不同线程设置下的实验。

第二行：

```python
self.session = self.reg.model()
```

完全复用了上一节的 Registry 模型加载逻辑：

```text
Registry.model()
    → metadata()
    → Autoencoder(96)
    → path("torch")
    → SHA256校验
    → torch.load()
    → load_state_dict()
    → net.eval()
```

最终，`self.session` 实际上就是一个已经加载权重、处于评估模式的 Autoencoder 对象。

### 7.3 @torch.inference_mode() 是什么？

```python
@torch.inference_mode()
def run(self, x):
    ...
```

这是一个装饰器（Decorator）。

可以暂时将它理解为以下写法的等价效果：

```python
def run(self, x):
    with torch.inference_mode():
        ...
```

它在方法执行期间关闭自动求导，并减少部分 Autograd 相关开销。

这里复习三个概念：

| API                      | 作用                   |
| ------------------------ | -------------------- |
| `model.eval()`           | 切换模型到评估模式            |
| `torch.no_grad()`        | 禁止记录梯度               |
| `torch.inference_mode()` | 禁止梯度记录并进一步减少部分自动求导开销 |

`torch.inference_mode()` 不会自动调用 `model.eval()`，因此项目在 Registry 加载阶段调用 `eval()`，在实际执行推理时使用 `inference_mode()`。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation

### 7.4 NumPy 转换为 PyTorch Tensor

下面这行代码比较难读：

```python
out = self.session(
    *(torch.from_numpy(x[k] if x[k].flags.writeable else x[k].copy()) for k in self.inputs)
)
```

为方便学习，将真实代码进行等价展开：

```python
args = []
for k in self.inputs:
    array = x[k]
    if not array.flags.writeable:
        array = array.copy()
    tensor = torch.from_numpy(array)
    args.append(tensor)
out = self.session(*args)
```

分为四步。

**第一步：按输入名称取得 NumPy 数组。**

```python
for k in self.inputs:
    array = x[k]
```

由于当前模型只有一个输入 `"kpi"`，因此：

```python
array = x["kpi"]
```

它的实际数据类型为 `np.ndarray`，Shape 为 `[B,1,96]`。

**第二步：检查 NumPy 数组是否可写。**

```python
array.flags.writeable
```

NumPy 的数组可以设置为只读状态：

```python
array.flags.writeable = False
```

当前项目后面的资源缓存机制，会向部分测试提供只读 NumPy 视图，以减少测试用例意外修改共享数据的风险。

如果数组不可写，Backend 会先执行：

```python
array = array.copy()
```

得到一个独立的、可写的数组。

**第三步：转换为 torch.Tensor。**

```python
tensor = torch.from_numpy(array)
```

对于支持的 CPU NumPy 数组，`torch.from_numpy()` 创建的 Tensor 与原数组共享底层内存，不需要重新复制整份数据。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation

共享内存能够降低数据转换开销，但也意味着如果 Tensor 原地修改了数据，NumPy 数组也可能受到影响。

对于只读 NumPy 数组，PyTorch 无法提供相同的只读保证，写入由只读数组转换的 Tensor 会产生未定义行为。因此，项目遇到只读数组时先复制。

这里的设计体现了性能与安全之间的取舍：可写数组尽量避免复制，只读数组优先保证转换的可靠性。

**第四步：调用模型。**

```python
out = self.session(*args)
```

`*args` 将列表中的元素解包为位置参数。

例如：

```python
args = [tensor]
self.session(*args)
```

相当于：

```python
self.session(tensor)
```

如果以后模型具有两个位置参数：

```python
args = [tensor1, tensor2]
self.session(*args)
```

相当于：

```python
self.session(tensor1, tensor2)
```

当前模型的 `self.session(tensor)` 会通过 PyTorch `nn.Module` 的调用机制执行 Autoencoder 的 `forward()`：

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.decoder(self.encoder(x * self.mask))
```

得到重构 Tensor，Shape 为 `[B,1,96]`。

### 7.5 模型输出如何重新变成 TensorDict？

真实源码：

```python
if isinstance(out, dict):
    return {k: v.numpy() for k, v in out.items()}
values = (out,) if isinstance(out, torch.Tensor) else out
return dict(zip(self.outputs, (v.numpy() for v in values), strict=True))
```

这段代码尝试兼容多种模型输出形式。

| 模型输出形式           | 处理方式              |
| ---------------- | ----------------- |
| 一个 Tensor        | 包装成单元素元组          |
| 多个 Tensor 的元组或列表 | 逐个转换并对应输出名称       |
| 字典               | 保留原有名称，逐个转换 Value |

对于当前 Autoencoder，实际返回的是一个 Tensor。

执行：

```python
values = (out,)
```

注意 `(out,)` 中的逗号非常重要。

```python
(out)    # 仍然是 out 本身
(out,)   # 包含一个元素的 tuple
```

随后执行：

```python
dict(zip(self.outputs, (v.numpy() for v in values), strict=True))
```

当前情况下可以等价理解为：

```python
result = {
    "reconstruction": out.numpy()
}
```

`v.numpy()` 将 CPU Tensor 转换为 NumPy 数组。

由于当前模型在 CPU 上，并且 `run()` 处于 `inference_mode()`，满足直接转换的相关条件。对于 GPU Tensor，通常还需要进行设备转换，不能直接照搬这段代码。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation

`zip(..., strict=True)` 要求参与配对的可迭代对象长度一致。

如果 Manifest 声明两个输出，但模型实际只返回一个输出，将抛出 ValueError，而不是静默丢弃缺失的输出。

### 7.6 PyTorchBackend 完整数据流

| 阶段                   | 数据类型                    | Shape      |
| -------------------- | ----------------------- | ---------- |
| Backend 输入           | `dict[str, np.ndarray]` | `[B,1,96]` |
| 取得 `x["kpi"]`        | `np.ndarray`            | `[B,1,96]` |
| `torch.from_numpy()` | `torch.Tensor`          | `[B,1,96]` |
| Autoencoder 推理       | `torch.Tensor`          | `[B,1,96]` |
| `.numpy()`           | `np.ndarray`            | `[B,1,96]` |
| Backend 输出           | `dict[str, np.ndarray]` | `[B,1,96]` |

整个过程只负责执行模型计算，不负责判断异常，也不负责计算 F1。

这就是 Backend 与 Task 解耦的一个具体体现。

## 8. ONNXRuntimeBackend：真正理解 ORT（P0）

这是模型部署方向最重要的源码之一。

先回顾三个概念：

- ONNX 文件描述模型计算。
- ONNX Runtime 负责执行计算。
- InferenceSession 是已经加载模型、具备推理能力的运行时对象。

### 8.1 什么是 InferenceSession？

最基本的 ORT 推理程序如下，这段是基于当前项目模型编写的简化用法：

```python
import numpy as np
import onnxruntime as ort
session = ort.InferenceSession(
    "artifacts/models/conv1d/v1/model.onnx",
    providers=["CPUExecutionProvider"])
x = {"kpi": np.zeros((32, 1, 96), dtype=np.float32)}
outputs = session.run(["reconstruction"], x)
```

`InferenceSession()` 是 ONNX Runtime 提供的类。

实例化这个类时，运行时会加载模型计算图、初始化执行环境，并根据配置进行必要的图处理和优化。

创建完成之后，可以重复执行：

```python
session.run(...)
```

而不需要每次重新加载模型。

它和 PyTorch 中加载好的模型对象承担类似的职责，但内部实现方式不同。

### 8.2 Execution Provider 是什么？

Execution Provider，简称 EP，可以理解为 ORT 接入不同计算设备及底层执行库的机制。

```mermaid
flowchart TD
  A["ONNX 模型计算图"]
  B["ONNX Runtime<br/>图优化、执行调度、资源管理"]
  C["CPU EP<br/>CPU · 项目已实现"]
  D["CUDA EP<br/>NVIDIA GPU · 未实现"]
  E["TensorRT EP<br/>NVIDIA GPU · 未实现"]
  A --> B
  B --> C & D & E
```

不同 EP 支持的算子和设备可能不同。使用多个 EP 时，ORT 可以根据算子支持情况将计算图的不同部分分配给不同 EP。

因此，选择了 CUDA EP 也不意味着所有计算节点必然都在 GPU 上执行。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime+1

重要的是理解两个不同层次的 Backend：

| 层次                        | 可选实现                              |
| ------------------------- | --------------------------------- |
| 你的测试平台 Backend            | PyTorchBackend、ONNXRuntimeBackend |
| ORT 内部 Execution Provider | CPU EP、CUDA EP、TensorRT EP 等      |

### 8.3 options()：推理会话配置

真实源码：

```python
class ONNXRuntimeBackend(Backend):
    provider = "CPUExecutionProvider"
    def options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        return opts
```

`ort.SessionOptions()` 创建一个用于配置 InferenceSession 的对象。

其中两个参数非常常见。

**Intra-op**

同一个算子内部并行多个线程共同完成一次卷积或矩阵乘法。

**Inter-op**

不同算子之间并行没有相互依赖的算子可以同时执行。

| 参数                     | 含义           | 当前设置           |
| ---------------------- | ------------ | -------------- |
| `intra_op_num_threads` | 算子内部并行线程数    | `self.threads` |
| `inter_op_num_threads` | 算子之间并行相关的线程数 | 1              |

当前 ORT 默认采用顺序图执行模式，`inter_op_num_threads` 主要在启用并行图执行时发挥作用。你的项目没有切换到并行执行模式。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime

这些配置有助于控制性能实验条件，但不能认为 PyTorch 和 ORT 的相同线程设置就意味着两者所有底层线程行为完全一致。

## 9. ONNXRuntimeBackend.load() 完整源码走读

真实源码：

```python
def load(self) -> None:
    if self.provider not in ort.get_available_providers():
        raise RuntimeError(f"unavailable provider: {self.provider}")
    session = ort.InferenceSession(
        str(self.reg.path("ort")), self.options(), providers=[self.provider]
    )
    session.disable_fallback()
    if session.get_providers() != [self.provider]:
        raise RuntimeError("provider mismatch")
    for nodes, specs in [
        (session.get_inputs(), self.inputs),
        (session.get_outputs(), self.outputs),
    ]:
        actual = {
            n.name: dict(
                shape=n.shape,
                dtype={"tensor(float)": "float32", "tensor(int64)": "int64"}.get(
                    n.type, n.type
```

> [!note]+ 粘贴稿说明
> 这段代码在读取 n.type 时中断，缺少后续语句和闭合括号。

这是本节最体现模型加载可靠性的代码。

### 9.1 检查 Provider 是否可用

```python
ort.get_available_providers()
```

返回当前 ONNX Runtime 安装及构建所提供的 EP 名称列表。

例如可能返回：

```python
["CPUExecutionProvider"]
```

或者在支持 GPU 的安装环境中包含 CUDA 等其他 Provider。

项目检查：

```python
if self.provider not in ort.get_available_providers():
    raise RuntimeError(...)
```

避免请求当前运行时未提供的执行后端。

但是，出现在可用列表中并不一定代表底层驱动、依赖库等全部正常，仍然需要实际建立会话并执行推理。

### 9.2 加载已经验证的 ONNX 制品

```python
session = ort.InferenceSession(
    str(self.reg.path("ort")),
    self.options(),
    providers=[self.provider]
)
```

三个主要参数：

| 参数             | 实际内容                                    |
| -------------- | --------------------------------------- |
| 模型文件路径         | `artifacts/models/conv1d/v1/model.onnx` |
| `sess_options` | 前面生成的 SessionOptions 对象                 |
| `providers`    | `["CPUExecutionProvider"]`              |

注意，这里不是直接写死模型文件路径，而是调用：

```python
self.reg.path("ort")
```

因此会先执行 Manifest、文件路径及 SHA256 校验。

这个设计保证了 PyTorch 与 ORT 使用相同的模型制品管理机制。

### 9.3 为什么需要 disable_fallback()？

```python
session.disable_fallback()
```

Fallback 就是回退机制。

例如某种推理后端发生问题时，运行时可能尝试其他配置重新执行。

项目关闭的是 ORT Python `session.run()` 的相关 EP 失败回退机制。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

Python API documentation

为什么测试平台不希望静默回退？

假设你正在测试 GPU 推理性能，但是由于 GPU 初始化失败，系统自动改用 CPU，最后得到的性能数据就不能代表原本要测试的 GPU 后端。

当前项目还执行：

```python
if session.get_providers() != [self.provider]:
    raise RuntimeError("provider mismatch")
```

区别如下：

| API                             | 作用             |
| ------------------------------- | -------------- |
| `ort.get_available_providers()` | 查询当前运行时提供哪些 EP |
| `session.get_providers()`       | 查询当前会话注册了哪些 EP |
| `session.disable_fallback()`    | 关闭相关运行失败回退机制   |

需要严谨说明：这些 API 并不能单独证明复杂 GPU 场景下每个算子都在指定设备执行。

对于当前仅允许 CPU EP 的项目，它们可以确保会话的 Provider 配置符合预期。未来扩展 GPU 后端时，还需要结合算子分配信息与 Profiling 进一步验证。

### 9.4 从 ONNX 计算图中读取输入输出信息

```python
session.get_inputs()
session.get_outputs()
```

这两个 API 返回描述模型输入和输出的 NodeArg 对象列表。

当前模型的输入元数据可以理解为：

```python
node.name   # "kpi"
node.shape  # ["batch", 1, 96]
node.type   # "tensor(float)"
```

输出对应：

```python
node.name   # "reconstruction"
node.shape  # ["batch", 1, 96]
node.type   # "tensor(float)"
```

以上根据项目声明的模型规格和代码推导，未在本次会话中重新运行 ORT 读取模型文件。

NodeArg 是模型接口的描述对象，并不是实际参与计算的 NumPy 数组，也不是第4课中的计算节点 Node 本身。

### 9.5 为什么需要比较 ONNX 图元数据和 Manifest？

Manifest 是项目认为模型应该具备的规格，ONNX 图元数据是实际加载的模型所声明的规格。

两者必须一致。

```python
for nodes, specs in [
    (session.get_inputs(), self.inputs),
    (session.get_outputs(), self.outputs),
]:
```

这个循环执行两次。

| 循环  | nodes       | specs         |
| --- | ----------- | ------------- |
| 第一次 | ONNX 输入描述列表 | Manifest 输入规格 |
| 第二次 | ONNX 输出描述列表 | Manifest 输出规格 |

然后：

```python
actual = {
    n.name: dict(
        shape=n.shape,
        dtype={"tensor(float)": "float32", "tensor(int64)": "int64"}.get(n.type, n.type)
    )
    for n in nodes
}
```

这是字典推导式，用于将 ORT 的 NodeArg 对象转换成项目统一的元数据字典。

这里存在一个类型名称转换：

```python
{"tensor(float)": "float32", "tensor(int64)": "int64"}
```

因为 ORT 使用自己的类型名称，例如 `tensor(float)`，而 Manifest 使用的是 `float32`。

`.get(n.type, n.type)` 表示：如果找得到对应关系就使用映射值，否则保留原来的类型名称。

最终获得：

```python
actual = {
    "kpi": {
        "shape": ["batch", 1, 96],
        "dtype": "float32"
    }
}
```

然后执行：

```python
if actual != specs:
    raise ValueError(...)
```

假设 Manifest 声明 `kpi` 为 float32，但是实际 ONNX 模型的输入是 float64，系统会拒绝加载。

这比等到第一次执行推理时才发现问题更好。

不过当前实现采用严格字典相等比较，例如动态维度符号名称不同也可能被拒绝，即使两个图实际上支持相同形状。当前项目控制导出流程，因此可以采取这种严格策略。

### 9.6 为什么最后才设置 self.session？

```python
self.session = session
```

这是整个 `load()` 方法最后一行。

也就是说，新建立的推理会话需要完成 Provider 验证和输入输出元数据检查之后，才会被登记为 Backend 的正式会话。

这是一个有价值的设计细节：避免将尚未完成验证的会话直接暴露给后续测试代码。

## 10. ONNXRuntimeBackend.run()：真正执行推理

真实源码只有一行：

```python
def run(self, x: TensorDict) -> TensorDict:
    return dict(zip(self.outputs, self.session.run(list(self.outputs), x), strict=True))
```

不要因为只有一行就跳过它。

将其等价展开：

```python
output_names = list(self.outputs)
outputs = self.session.run(output_names, x)
result = dict(zip(output_names, outputs, strict=True))
return result
```

### 10.1 session.run() 的输入输出

```python
outputs = self.session.run(
    ["reconstruction"],
    {"kpi": array}
)
```

其中：

| 参数             | 类型                      | 作用          |
| -------------- | ----------------------- | ----------- |
| `output_names` | `list[str]`             | 希望获取哪些模型输出  |
| `input_feed`   | `dict[str, np.ndarray]` | 每个输入名称对应的数据 |
| 返回值            | list                    | 按请求顺序返回模型输出 |

对于当前 CPU 模型：

```python
outputs = [reconstruction_array]
```

`outputs` 是列表，而不是项目需要的 TensorDict，因此需要重新包装：

```python
dict(zip(["reconstruction"], outputs, strict=True))
```

得到：

```python
{"reconstruction": reconstruction_array}
```

### 10.2 两种 Backend 的推理过程对比

**PyTorch · ONNX Runtime**

<InferenceLab mode="backend">

**统一输入 TensorDict**

kpi: ndarray [32,1,96]

Backend.infer() → check()

**PyTorchBackend.run()**

torch.from_numpy(x["kpi"])

Autoencoder.forward()

out.numpy()

需要进行框架数据类型转换

Backend.infer() → check()

**统一输出 TensorDict**

reconstruction: ndarray [32,1,96]

</InferenceLab>

两种后端拥有不同的执行机制，但对上层代码提供完全相同的输入输出接口。

这就是本节要掌握的最核心内容。

## 11. Backend Factory：工厂模式（P0）

现在我们已经有了两个具体类：

```text
PyTorchBackend
ONNXRuntimeBackend
```

如何根据用户配置自动创建正确的后端对象？

文件 `backends.py` 最后一段真实源码：

```python
def backend(name: str, reg: Registry, threads: int = 1) -> Backend:
    kinds = {"torch": PyTorchBackend, "ort": ONNXRuntimeBackend}
    if name not in kinds or reg.cfg["device"] != "cpu" or threads < 1:
        raise ValueError("unsupported backend/device/threads")
    return kinds[name](reg, threads)
```

### 11.1 什么是工厂模式？

Factory（工厂模式）就是将对象创建逻辑集中在一个地方，由工厂根据传入参数决定创建哪个具体对象。

这里使用的是简单工厂函数。

```python
kinds = {
    "torch": PyTorchBackend,
    "ort": ONNXRuntimeBackend
}
```

Python 中，类本身也可以作为对象存储在字典中。

因此：

```python
kinds["torch"]
```

取得的是 `PyTorchBackend` 类本身，而不是已经创建好的实例。

继续执行：

```python
kinds["torch"](reg, 1)
```

相当于：

```python
PyTorchBackend(reg, 1)
```

最终返回 PyTorchBackend 实例。

### 11.2 工厂模式有什么价值？

假如没有工厂，每个需要创建后端的地方都必须知道有哪些具体类。

而现在：

```python
s = backend("torch", reg)
```

或者：

```python
s = backend("ort", reg)
```

上层只需要提供后端名称。

```mermaid
flowchart TD
  A["configs/eon.yaml<br/>backends: [torch, ort]"]
  B["backend(name, reg)<br/>工厂函数：选择并创建具体后端"]
  C["name = #quot;torch#quot;<br/>PyTorchBackend"]
  D["name = #quot;ort#quot;<br/>ONNXRuntimeBackend"]
  A --> B --> C & D
```

工厂同时集中处理非法后端名称、不支持的设备及无效线程数量。

这使后端选择成为配置驱动的过程，而不是在所有测试代码中硬编码具体实现。

## 12. 上下文管理器与资源生命周期（P0）

这一部分对于自动化测试平台尤其重要。

### 12.1 为什么资源需要生命周期管理？

模型加载会占用内存、线程等资源。

假设我们手动管理：

```python
obj = backend("ort", reg)
obj.load()
out = obj.infer(x)
obj.close()
```

如果 `infer()` 执行过程中发生异常，那么 `close()` 可能无法执行。

一种解决方式是：

```python
obj = backend("ort", reg)
obj.load()
try:
    out = obj.infer(x)
finally:
    obj.close()
```

`finally` 中的代码会在正常执行或异常退出时执行。

但如果大量地方都需要管理资源，这种写法会比较重复。

因此 Python 提供了 Context Manager（上下文管理器）。

### 12.2 enter() 与 exit()

项目真实源码：

```python
def __enter__(self) -> Self:
    self.load()
    return self
def __exit__(self, *args) -> None:
    self.close()
def close(self) -> None:
    self.session = None
```

于是可以写出：

```python
with backend("ort", reg) as obj:
    out = obj.infer(x)
```

Python 会自动调用这些特殊方法。

Backend 生命周期

backend("ort", reg)

Inactive

构造对象，session = None

\_\_enter\_\_()

进入 with 语句

load()

加载模型，建立会话

infer(x)

Active

可以执行一次或多次推理

\_\_exit\_\_()

正常结束或异常离开 with 块

close()

Inactive

解除 Backend 对会话的引用

`__exit__(self, *args)` 中的 `args` 会接收异常类型、异常对象、Traceback 等信息。

项目没有使用这些参数，只负责清理资源。

由于 `__exit__()` 返回 None，所以异常不会被吞掉，仍然会继续传播给外部测试框架。

需要注意：如果 `__enter__()` 自身发生异常，Python 不会自动调用这个对象的 `__exit__()`。未来如果 `load()` 存在复杂的多阶段资源申请，需要额外处理加载失败时的资源回收。

### 12.3 close() 为什么只设置 session=None？

当前项目采用：

```python
self.session = None
```

这会解除 Backend 对 PyTorch 模型或 ORT 会话的引用。

当这些底层对象不再被其他地方引用时，相关资源通常可以被释放。

但这并不保证操作系统中的所有内存立即下降，也不保证 PyTorch 的进程级线程配置自动恢复。

所以应准确地说：当前项目实现了 Backend 对模型会话的生命周期管理，而不是一个完整的底层硬件资源管理系统。

### 12.4 为什么 load() 和 infer() 必须分开？

假设有1000次模型推理。

每次推理重新加载模型

**1000**

模型加载次数

加载 → 推理 → 释放，重复1000次

加载与推理分离

**1**

模型加载次数

加载一次 → 推理1000次 → 释放

说明资源复用机制的假设示例，不是项目实测结果。

你的项目通过 `load()` 和 `infer()` 分离，使得模型会话可以被反复复用。

这也是后面 Fixture、缓存和资源池能够减少模型加载次数的根本前提。

## 13. 串联完整调用链（P0）

现在假设我们需要使用 ORT 后端，对32个 KPI 窗口执行推理。

下面是基于真实源码组织的使用示例：

```python
from pathlib import Path
import numpy as np
from ai_model_testbench.config import load_config
from ai_model_testbench.registry import Registry
from ai_model_testbench.backends import backend
cfg = load_config(Path("configs/eon.yaml"))
reg = Registry(cfg)
x = {"kpi": np.zeros((32, 1, 96), dtype=np.float32)}
with backend("ort", reg) as s:
    y = s.infer(x)
    print(y["reconstruction"].shape)
```

整个过程内部发生了什么？

| 步骤 | 调用                          | 实际行为                  |
| -- | --------------------------- | --------------------- |
| 1  | `load_config()`             | 读取、校验配置               |
| 2  | `Registry(cfg)`             | 确定模型版本及制品位置           |
| 3  | `backend("ort", reg)`       | 创建 ONNXRuntimeBackend |
| 4  | `Backend.__init__()`        | 读取模型输入输出规格            |
| 5  | `Backend.__enter__()`       | 开始资源生命周期              |
| 6  | `ONNXRuntimeBackend.load()` | 校验文件并创建 ORT 会话        |
| 7  | `Backend.infer(x)`          | 开始统一推理流程              |
| 8  | `check(x, ...)`             | 检查输入契约                |
| 9  | `ONNXRuntimeBackend.run(x)` | 调用 ORT 执行模型           |
| 10 | `check(y, ...)`             | 检查输出契约                |
| 11 | `return y`                  | 返回 TensorDict         |
| 12 | `Backend.__exit__()`        | 退出上下文                 |
| 13 | `Backend.close()`           | 清理会话引用                |

如果改成：

```python
with backend("torch", reg) as s:
    y = s.infer(x)
```

整个流程只有具体的模型加载和执行方式发生变化。

**这就是抽象、继承、多态、工厂模式和资源生命周期在真实项目中的完整结合。**

注意，目前 `y` 仍然只是重构后的张量，不是异常检测分类结果。

下一节才会进一步通过 Task 的 `postprocess()` 将重构结果转化为异常分数和最终预测。

## 14. 真实测试代码：如何验证 Backend 的可靠性？（P0）

面试官可能不满足于你介绍如何使用 ONNX Runtime，而是进一步询问：

> 你是如何测试自己构建的推理平台的？

你的仓库中已经有相应的真实测试。

### 14.1 测试正常输入、确定性与 Batch 一致性

文件：`tests/model/test_validation.py`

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
        np.testing.assert_allclose(
            out[k][:1], single[k], atol=1e-5, rtol=1e-4
        )
    record(shape=list(next(iter(out.values())).shape), provider=s.provider)
```

这是仓库真实代码，省略了函数说明字符串。

这里进行了两种重要测试。

**第一种：确定性测试（Determinism）。**

```python
out = s.infer(x)
again = s.infer(x)
np.testing.assert_array_equal(out[k], again[k])
```

同一个模型，输入相同的数据，连续执行两次，输出应该完全相同。

**第二种：Batch 一致性测试（Batch Invariance）。**

```python
single = s.infer({k: v[:1] for k, v in x.items()})
```

将第一个样本单独推理，再与它在批量推理中的结果比较。

为什么需要这样的测试？

因为 Batch Size 改变时，模型可能使用不同的底层计算实现，浮点运算顺序也可能发生变化。

对于当前 Autoencoder，单个样本的结果不应该因其他样本加入 Batch 而产生有意义的变化。

这里使用：

```python
np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)
```

允许一定的浮点计算误差。

其基本判断形式为：

$$
|a-b|\leq \mathrm{atol}+\mathrm{rtol}\cdot|b|
$$

其中 `atol` 是绝对误差容忍度，`rtol` 是相对误差容忍度。

第12课还会详细讲解数值一致性与回归测试。

### 14.2 测试非法输入

同一个文件中的真实代码：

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

这里先不深入讲解 `@pytest.mark.parametrize`，模块三会专门学习。

目前只需要理解，它让同一个测试函数分别使用五种非法输入进行测试。

| bad   | 构造方法                | 测试目的       |
| ----- | ------------------- | ---------- |
| nan   | `x * np.nan`        | 拒绝非有限值     |
| empty | `x[:0]`             | 拒绝空 Batch  |
| name  | 使用 `"other"`        | 拒绝错误输入名称   |
| rank  | `x[0]`              | 拒绝错误 Rank  |
| dtype | `astype("float64")` | 拒绝错误 Dtype |

```python
with pytest.raises((ValueError, TypeError)):
```

表示我们期望内部代码抛出指定类型的异常。

如果非法输入被正常接受，测试反而会失败。

这叫 Negative Testing（负向测试）：主动提供不合法数据，验证系统是否能够正确拒绝。

### 14.3 多输入模型契约测试

文件：`tests/unit/test_contracts.py`

真实源码：

```python
def test_multi_input():
    spec = {
        "a": dict(shape=["B", 2], dtype="float32"),
        "b": dict(shape=["B", 1], dtype="int64")
    }
    inputs = {
        "a": np.zeros((3, 2), np.float32),
        "b": np.zeros((3, 1), np.int64)
    }
    check(inputs, spec, {})
    with pytest.raises(ValueError, match="shape"):
        check(inputs | {"b": inputs["b"][:1]}, spec, {})
```

这里的 `a` 和 `b` 并不是当前 Autoencoder 的真实输入，而是仓库为通用契约检查设计的单元测试数据。

正常情况下：

```python
a.shape == (3, 2)
b.shape == (3, 1)
```

两者共享动态维度 `"B"`，都是3。

然后：

```python
inputs | {"b": inputs["b"][:1]}
```

Python 字典的 `|` 运算符用于合并字典，右边相同的 Key 会覆盖左边的值。

因此错误输入变成：

```python
a.shape == (3, 2)
b.shape == (1, 1)
```

各个张量单独看都可以拥有动态 Batch，但它们之间的 Batch 不一致。

`check()` 会正确拒绝。

这个测试能够证明，项目的 TensorDict 契约检查不仅针对 EON 单输入模型，还考虑了多输入模型的共享动态维度。

### 14.4 资源释放测试

同一文件中的真实源码：

```python
def test_context_cleanup(cfg):
    reg = Mock(cfg=cfg)
    reg.metadata.return_value = dict(inputs={}, outputs={})
    obj = backend("torch", reg)
    with pytest.raises(RuntimeError):
        with obj:
            raise RuntimeError("inference")
    assert obj.session is None
```

`Mock` 来自 Python 标准库 `unittest.mock`。

它允许我们用模拟对象替换真实的 Registry，从而不需要加载真实模型权重，就可以测试 Backend 的生命周期行为。

这段代码故意在 `with` 内抛出异常，检查退出时 `session` 是否被置为 None。

这验证的是异常退出时的会话引用清理，而不是证明真实 ORT/PyTorch 底层内存已经完全释放。

Mock、单元测试和异常断言会在模块三详细学习。

## 15. 独立代码练习：从零实现简化 Backend

这是本节最重要的验收练习。

不要直接复制仓库的完整 `backends.py`，先尝试独立实现最核心的功能。

**独立编程任务**

<StudyList name="m2-5-practice" total="8">

<label><input type="checkbox"> 定义 Backend 抽象基类</label>

<label><input type="checkbox"> 实现统一的 infer() 方法</label>

<label><input type="checkbox"> 实现 PyTorchBackend.load() 和 run()</label>

<label><input type="checkbox"> 实现 ONNXRuntimeBackend.load() 和 run()</label>

<label><input type="checkbox"> 实现 backend() 工厂函数</label>

<label><input type="checkbox"> 实现 with 上下文管理器</label>

<label><input type="checkbox"> 对相同输入执行两种后端推理</label>

<label><input type="checkbox"> 比较两种后端的输出</label>

</StudyList>

### 15.1 简化版参考答案

建议先独立完成，然后展开查看。

<details><summary>查看简化版 Backend 完整代码</summary>

下面是基于真实项目改写的教学练习，使用原有 Registry，但省略多输入契约、线程配置、Provider 检查、图元数据检查等完整工程逻辑。

```python
from abc import ABC, abstractmethod
import numpy as np
import torch
import onnxruntime as ort
class Backend(ABC):
    def __init__(self, reg):
        self.reg = reg
        self.session = None
    @abstractmethod
    def load(self): ...
    @abstractmethod
    def run(self, x): ...
    def infer(self, x):
        if self.session is None:
            raise RuntimeError("inactive backend")
        a = x["kpi"]
        if a.dtype != np.float32:
            raise TypeError("invalid dtype")
        if a.ndim != 3 or a.shape[1:] != (1, 96):
            raise ValueError("invalid shape")
        if len(a) == 0 or not np.isfinite(a).all():
            raise ValueError("invalid input")
```

> [!note]+ 粘贴稿说明
> 参考代码只粘贴到了输入检查，缺少后端子类和工厂等实现，无法单独运行后面的示例。

然后使用真实模型制品执行：

```python
from pathlib import Path
from ai_model_testbench.config import load_config
from ai_model_testbench.registry import Registry
reg = Registry(load_config(Path("configs/eon.yaml")))
x = {"kpi": np.zeros((32, 1, 96), np.float32)}
with backend("torch", reg) as s:
    a = s.infer(x)["reconstruction"]
with backend("ort", reg) as s:
    b = s.infer(x)["reconstruction"]
print("Max absolute error:", np.max(np.abs(a - b)))
np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)
```

目标是独立实现并观察结果，而不是提前假设你的本地测试一定通过。

</details>

### 15.2 建立属于自己的工程贡献

建议你独立尝试增加一个测试：**使用错误的输出 Batch，验证父类** `infer()` **是否能够检测到后端输出异常。**

例如输入 Shape 为 `[32,1,96]`，故意让模拟后端返回 `[31,1,96]`。

另一个可尝试的测试是验证尚未执行 `load()` 的 Backend，以及已经执行 `close()` 的 Backend，是否都拒绝调用 `infer()`。

这两项都是很好的自主编程练习。是否能够作为新增测试贡献，需要再与仓库已有测试完整去重，并实际运行验证。

## 16. 面试重点问题

### Q1：你的 AI 测试平台是如何支持多种推理框架的？

**本节第一重要的面试题。**

我的项目设计了统一的 Backend 抽象层，将不同推理框架的模型加载、推理执行等操作封装到具体子类中。

Backend 父类负责通用的输入输出契约校验、资源生命周期管理及推理流程，PyTorchBackend 和 ONNXRuntimeBackend 分别实现各自的模型加载与推理逻辑。

同时，通过工厂函数根据配置创建对应的后端对象，并使用基于 NumPy 的命名张量字典作为统一输入输出接口。

这样上层测试代码无需关注具体推理框架，准确性、鲁棒性、性能等通用测试逻辑可以被复用，也为未来扩展其他推理引擎提供了基础。

### Q2：为什么将 infer() 和 run() 分开？

`infer()` 是对外提供的统一推理接口，负责检查会话状态、验证输入、调用底层计算并验证输出。

`run()` 则负责框架特定的实际推理逻辑，由不同子类分别实现。

这样的设计可以避免每个后端重复编写契约检查逻辑，同时保证通过统一接口执行推理时遵循相同的验证流程，属于模板方法模式的一种应用。

### Q3：如何保证模型输入输出的可靠性？

项目使用 Manifest 定义输入输出名称、Shape、Dtype 和动态维度。

模型加载时检查 ONNX 图实际声明的元数据与 Manifest 是否一致；推理时对实际张量进行名称、类型、Rank、Shape 和有限值检查。

此外，在同一次推理中共享动态维度字典，保证输入输出以及多输入张量之间的 Batch 一致。

通过正常输入、非法输入及多输入契约测试验证这些检查机制。

### Q4：为什么需要使用 ONNX Runtime？它比 PyTorch 快吗？

ONNX Runtime 可以加载标准化的 ONNX 计算图，并针对目标设备进行图优化和推理执行，有利于模型跨框架部署。

但它并不保证对所有模型都比 PyTorch 快，因为性能取决于模型结构、硬件、Batch Size、线程配置、算子实现等因素。

因此项目对两种后端进行实际性能测试，并同时验证准确性和数值一致性，避免仅追求速度而损害模型质量。

### Q5：如果要接入一个新的 TensorRT 后端，你会怎么做？

首先定义 TensorRT 对应的模型制品及设备配置，在 Registry 中增加相关管理能力。

然后新增 Backend 子类，实现模型加载和实际推理方法，同时处理 GPU 内存、设备数据传输及同步机制。

在工厂函数中增加新后端注册，并补充输入输出契约、模型一致性、性能、异常处理等测试。

已有的通用推理流程和部分测试逻辑可以直接复用，但硬件相关功能仍需要单独实现和验证。

### Q6：怎样避免重复加载模型？

将模型加载和模型推理分离，通过上下文管理器控制模型会话生命周期，使同一个已加载的模型能够执行多次推理。

在测试平台中进一步通过资源管理器、Fixture 和缓存共享模型会话，减少不同测试用例之间的重复加载。

这部分的完整实现以及实际效率实验将在第6课和第9课展开。

## 17. 可能的连续追问

| 追问                          | 回答关键词                    |
| --------------------------- | ------------------------ |
| Backend 是什么？                | 对底层模型执行机制的统一封装           |
| ABC 有什么作用？                  | 抽象基类、约束子类实现              |
| 为什么不直接使用 if-else？           | 集中变化、减少重复、复用测试           |
| 什么是多态？                      | 相同接口根据实际对象类型执行不同实现       |
| 为什么使用工厂函数？                  | 集中对象创建与配置校验              |
| 为什么采用 NumPy 作为接口？           | 降低对具体推理框架的依赖             |
| from_numpy 会复制数据吗？          | 对支持的 CPU 数组共享内存          |
| 为什么只读数组要 copy？              | 避免只读内存转换后的不安全写入          |
| ONNX Runtime 的 Session 是什么？ | 加载模型后的运行时推理会话            |
| Provider 是什么？               | ORT 与不同底层执行能力之间的接口       |
| 如何检查使用的是指定 Provider？        | 查询可用 EP、会话 EP、控制回退       |
| 为什么要检查输出？                   | 防止错误 Shape、NaN 等异常结果进入评估 |
| 为什么需要共享 dims？               | 保证输入输出的动态维度一致            |
| with 的作用是什么？                | 管理资源生命周期，异常退出时清理         |
| 为什么需要 warmup？               | 区分冷启动与稳态推理性能             |
| PyTorch 和 ORT 使用相同线程数就公平了吗？ | 仍需考虑底层线程行为及其他实验条件        |

## 18. 当前实现的局限及改进方向（P1）

优秀的工程面试不仅要讲清楚已有成果，还应该知道实现的边界。

| 当前实现                 | 局限                        |
| -------------------- | ------------------------- |
| NumPy 统一接口           | GPU 场景可能增加设备间传输开销         |
| CPU-only Backend     | 尚未支持 CUDA、TensorRT 等实际后端  |
| `np.isfinite()` 全量检查 | 对大张量可能产生额外性能开销            |
| PyTorch 线程配置         | 属于进程级设置，需要注意并发使用          |
| 元数据严格相等              | 部分语义兼容但名称不同的规格也会被拒绝       |
| PyTorch 多输入转换        | 依赖 Manifest 输入顺序与模型参数顺序一致 |
| `close()`            | 解除对象引用，不保证底层资源立即全部归还      |
| 工厂硬编码类映射             | 后端很多时可以考虑注册机制或插件机制        |

不要因为这些局限而否定项目。

工程设计需要根据规模、需求和运行环境进行取舍。对于当前 CPU、FP32、小型模型的测试平台，这种相对简单的架构具有较好的可理解性和可维护性。

## 19. 主动回忆测试

不看前面的内容，尝试独立回答，再点击问题查看答案。

**第5课核心知识自测**

<StudyList name="m2-5-recall" total="12">

> [!question]- 1. 为什么项目需要 Backend 抽象层？
> 封装不同推理框架的差异，复用通用测试、契约检查及资源管理逻辑。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 2. Backend 的两个抽象方法是什么？
> load() 与 run()。分别负责模型加载和具体推理。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 3. infer() 与 run() 有什么区别？
> infer() 负责统一流程和输入输出检查，run() 负责具体框架执行。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 4. 为什么 check() 两次调用共享 dims？
> 保证同一次推理中的动态维度一致，例如输入32个样本必须输出32个样本。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 5. PyTorchBackend 中 session 实际是什么？
> 通过 Registry.model() 恢复的 Autoencoder 模型对象。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 6. ORT Backend 中 session 实际是什么？
> onnxruntime.InferenceSession 对象。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 7. 为什么 PyTorch 需要 torch.from_numpy()？
> 平台使用 NumPy 统一数据接口，而 PyTorch 模型接受 torch.Tensor。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 8. 为什么加载 ORT 时还要检查图元数据？
> 保证实际 ONNX 模型声明的接口与 Manifest 一致。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 9. 工厂函数 backend() 返回什么？
> 根据名称构造的具体 Backend 实例，而不是模型预测结果。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 10. with 语句如何管理 Backend？
> \_\_enter\_\_() 加载模型，\_\_exit\_\_() 调用 close() 清理会话引用。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 11. 如果新增一个推理后端，哪些代码可以复用？
> 父类推理流程、统一契约检查、资源管理以及部分上层测试。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 12. Backend 是否负责计算异常检测 F1？
> 不负责，Backend 只负责模型推理与张量契约检查，业务评价交给 Task。

<label><input type="checkbox"> 我能够独立回答</label>

</StudyList>

## 20. 本节考前速记

| 知识                 | 一句话记忆           |
| ------------------ | --------------- |
| Backend            | 封装具体推理框架        |
| Abstraction        | 提取共性            |
| Interface          | 规定调用方式          |
| Encapsulation      | 隐藏内部实现          |
| Inheritance        | 复用父类功能          |
| Polymorphism       | 相同接口，不同实现       |
| Decoupling         | 减少对具体实现的依赖      |
| ABC                | 抽象基类            |
| abstractmethod     | 强制具体子类实现方法      |
| Protocol           | 描述对象应具备的接口      |
| Self               | 当前类实例的类型注解      |
| TensorDict         | 命名 NumPy 张量字典   |
| Contract           | 模块之间的数据交互规范     |
| Factory            | 集中选择和创建对象       |
| InferenceSession   | ORT 推理会话        |
| Execution Provider | ORT 底层执行能力接口    |
| SessionOptions     | 推理会话配置          |
| Intra-op           | 算子内部并行          |
| Inter-op           | 算子之间并行          |
| Context Manager    | 资源生命周期管理        |
| Warmup             | 正式性能测量前预热       |
| Template Method    | 父类定义流程，子类实现具体步骤 |

### 最后，浓缩成四段核心代码

```python
# 1. 创建后端
s = backend("ort", reg)
# 2. 加载模型
s.load()
# 3. 统一推理
y = s.infer(x)
# 4. 清理资源
s.close()
```

而第三步的内部实现，就是整个项目 Backend 最重要的工程思想：

```python
def infer(self, x):
    dims = {}
    check(x, self.inputs, dims)
    y = self.run(x)
    check(y, self.outputs, dims)
    return y
```

这里省略了原方法的会话状态检查，仅用于考前记忆。

**上层统一调用，父类统一检查，子类具体执行。**

理解这句话，你就理解了整个 Backend 架构。

## 第5课结束

**模块二学习进度**

**第4课：模型制品管理与 ONNX 导出**

模型如何保存、恢复、转换

**第5课：Backend 抽象层与 ONNX Runtime**

模型如何加载、执行、验证

**第6课：Task Adapter 与完整推理链路**

原始数据如何变成预测结果与评价指标

模块二已讲解 2/3 节；完整课程已讲解 5/15 节。实际掌握程度以独立练习和自测为准。

本节根据仓库提交 `148e887d` 的真实源码进行讲解，第三方重要 API 已查阅官方文档。教学中的简化代码均已明确标注，未重新运行模型或测试，也没有将推导结果当作新增实验结果。

下一节 **第6课：Task Adapter 与完整推理链路（75分钟）**，我们将把前五节课学到的所有知识真正串联起来：

原始 KPI 数据 → Task 预处理 → Resources 资源管理 → Backend 推理 → Task 后处理 → 异常判断 → 指标计算。

届时你将能够完整追踪 `Resources.evaluate("ort")`，并真正理解 **Task、Backend、Test Engine 三层解耦** 是如何实现的。

<script setup>
import InferenceLab from "../InferenceLab.vue"
import StudyList from "../StudyList.vue"
</script>
