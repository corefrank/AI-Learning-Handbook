---
title: 模块二 · 第4课：模型制品管理与 ONNX 导出
label: 模型制品管理与 ONNX 导出
order: 1
tags:
  - PyTorch
  - ONNX
  - Registry
  - Manifest
---
# 模块二 · 第4课：模型制品管理与 ONNX 导出

**模块二：模型部署与多后端推理架构｜建议学习时间：75分钟**

本节课是你从 AI 算法走向模型部署、推理工程和 AI 自动化测试平台的第一节核心课程。

前面三节课解决的是：**如何获得一个能够进行通信 KPI 异常检测的 AI 模型？**

从这节课开始，我们解决的是：**模型训练完成之后，如何保存、管理、转换、加载、验证模型，使它能够被不同的推理框架和自动化测试平台使用？**

## 0. 本节课的学习目标

已经实际读取本节要求的全部六个核心源码文件，并额外阅读了配置加载代码、测试用例、技术决策日志、历史 Manifest 和 ONNX 导出日志。

| 优先级 | 学习内容                         | 建议时间 |
| --- | ---------------------------- | ---- |
| P0  | 模型部署、权重、state_dict、模型保存与恢复   | 15分钟 |
| P0  | ONNX、计算图、模型导出及动态维度           | 20分钟 |
| P0  | Registry、Manifest 全部核心方法     | 20分钟 |
| P0  | 模型制品完整性及异常处理                 | 5分钟  |
| P0  | 独立代码练习与面试训练                  | 15分钟 |
| P1  | ONNX 算子、OpSet、序列化安全性         | 穿插讲解 |
| P2  | 自定义算子、ONNX 底层 Protobuf、复杂控制流 | 暂时跳过 |

对于爱立信岗位，本节最重要的不是记住 ONNX 的全部参数，而是理解**模型加载自动化、模型输入输出规范、版本管理、制品完整性验证，以及如何验证模型转换的正确性**。

## 1. 首先建立完整 Pipeline

**阶段一：模型训练（上一模块）**

| 流程 | 源码 |
|---|---|
| EON 数据 → 标准化 → 滑动窗口 | eon.py |
| **训练 Autoencoder** | training.py → train(cfg) |

**阶段二：模型制品管理与转换（本节核心）**

```mermaid
flowchart TD
  A["Registry.save()<br/>保存模型权重和元数据"]
  B["weights.pt<br/>模型权重"]
  C["manifest.json<br/>模型说明与校验信息"]
  D["Registry.model()<br/>重新构建 PyTorch 模型并加载权重"]
  E["Registry.export()<br/>torch.onnx.export → ONNX Checker<br/>生成 model.onnx 并更新 manifest.json"]
  A --> B & C
  B & C --> D --> E
```

**阶段三：模型加载与推理（下一节）**

```mermaid
flowchart TD
  A["PyTorchBackend<br/>加载 weights.pt 与模型结构"]
  B["ONNXRuntimeBackend<br/>加载 model.onnx"]
  C["统一测试平台<br/>准确性、性能、一致性、鲁棒性测试"]
  A & B --> C
```

本节重点是中间的三个函数：

- `Registry.save()`：保存模型制品。
- `Registry.model()`：恢复 PyTorch 模型。
- `Registry.export()`：转换为 ONNX 模型。

理解这三个函数，是后面学习多后端推理架构的前提。

## 2. 什么是模型部署（Model Deployment）？

### 2.1 为什么训练完成后，还需要部署？

你之前训练模型时，实际执行的是：

```python
net = Autoencoder(t["window"])
opt = torch.optim.Adam(net.parameters(), lr=t["lr"])
```

经过前向传播、反向传播、参数更新，最终得到训练完成的 `net` 对象。

但是，此时这个对象存在于当前 Python 进程的内存中。程序结束后，如果没有保存，训练得到的参数就会丢失。

此外，实际使用模型时还会面临其他问题：

| 问题                  | 对应技术              |
| ------------------- | ----------------- |
| 关闭程序后如何恢复模型？        | 模型序列化             |
| 不同版本模型如何管理？         | Model Registry    |
| 不安装 PyTorch 能否运行模型？ | ONNX、ONNX Runtime |
| 如何提高模型运行速度？         | 推理引擎、算子优化、量化      |
| 如何在机器人或嵌入式设备运行？     | 端侧部署              |
| 如何保证模型文件没有损坏？       | SHA256 完整性校验      |
| 如何证明转换之后模型没有失效？     | 一致性测试、准确性测试       |

**模型部署，就是将训练完成的模型转化为目标运行环境中可加载、可执行、可验证、可维护的模型系统的过程。**

部署不一定需要服务器，也不一定需要 FastAPI。

例如：

- 将模型部署到云端，通过 HTTP 提供服务。
- 将模型部署到机器人内部，进行实时视觉识别。
- 将模型部署到通信设备，进行 KPI 异常检测。
- 将模型部署到本地 CPU 推理环境，进行自动化测试。

你的项目目前实现的是第四种，并没有实现完整的生产网络在线服务或实际机器人板卡部署。

### 2.2 训练与部署的技术区别

| 维度        | 模型训练               | 模型部署与推理              |
| --------- | ------------------ | -------------------- |
| 目的        | 学习模型参数             | 使用已有参数               |
| 反向传播      | 需要                 | 通常不需要                |
| Optimizer | 需要                 | 通常不需要                |
| 关注指标      | Loss、泛化能力          | 准确性、延迟、吞吐量、内存        |
| 常用工具      | PyTorch、TensorFlow | PyTorch、ORT、TensorRT |
| 最终产物      | 模型权重等              | 可执行模型及运行环境           |

因此，你的项目不仅训练了一个 AI 模型，还进一步研究了模型如何被可靠地保存、加载、转换及测试。

这就是它与普通深度学习课程项目的重要区别。

## 3. 模型结构、参数、权重和 Checkpoint（P0）

这是学习部署时最容易混淆的几个概念。

### 3.1 模型结构和模型权重有什么区别？

以你的 Autoencoder 为例：

```python
self.encoder = nn.Sequential(
    nn.Conv1d(1, 8, 5, padding=2),
    nn.ReLU(),
    nn.AvgPool1d(2),
    nn.Conv1d(8, 4, 5, padding=2),
    nn.ReLU(),
    nn.AvgPool1d(2),
    nn.Flatten(),
    nn.Linear(n * 4, 12),
    nn.Tanh(),
)
```

这段代码定义了**模型结构（Model Architecture）**。

它告诉计算机：

- 第一层是什么类型的运算。
- 输入和输出有多少个通道。
- 卷积核大小是多少。
- 各层如何连接。
- 最终如何得到12维潜在表示。

但它并没有指定训练完成后的具体权重数值。

**模型结构**

规定有哪些层、如何连接、如何计算。

**模型权重**

训练后学习得到的具体数值，图中数值仅为示意。

数学上可以这样理解：

$$
y=f_{\theta}(x)
$$

其中：

- $f$：模型结构，决定计算方式。
- $\theta$：模型参数，决定具体计算结果。
- $x$：输入数据。
- $y$：输出结果。

模型结构相同、权重不同，预测结果也可能完全不同。

### 3.2 Parameter、Weight、Buffer、state_dict

结合你的项目：

| 概念         | 含义                    | 项目中的例子                    |
| ---------- | --------------------- | ------------------------- |
| Parameter  | 注册为模型参数的张量，通常参与训练     | 卷积核、Bias                  |
| Weight     | 狭义指权重矩阵，广义常指模型学习得到的参数 | `encoder.0.weight`        |
| Buffer     | 模型需要保存、但不作为可训练参数的状态   | `mask`                    |
| state_dict | 参数及持久化 Buffer 组成的字典   | `net.state_dict()`        |
| Checkpoint | 保存模型或训练状态的快照          | `weights.pt` 属于仅保存模型状态的快照 |

回忆上一节课中的代码：

```python
mask = torch.ones(1, 1, window)
mask[:, :, -8:] = 0
self.register_buffer("mask", mask)
```

因为 `mask` 是默认持久化的 Buffer，所以它同样会进入 `state_dict()`。

尽管它不通过反向传播更新，但它会影响模型的前向计算，因此恢复模型时必须保证它正确。

### 3.3 你的 state_dict 到底长什么样？

根据真实 `Autoencoder` 的层定义，可以推导出以下字典内容。这里展示的是部分键及对应的 Shape，不是虚构的权重数值。

| Key                | Tensor Shape | 含义         |
| ------------------ | ------------ | ---------- |
| `mask`             | `[1, 1, 96]` | 遮挡最后8个时间点  |
| `encoder.0.weight` | `[8, 1, 5]`  | 第一层卷积核     |
| `encoder.0.bias`   | `[8]`        | 第一层 Bias   |
| `encoder.3.weight` | `[4, 8, 5]`  | 第二层卷积核     |
| `encoder.7.weight` | `[12, 96]`   | 压缩到12维的线性层 |
| `decoder.0.weight` | `[96, 12]`   | 恢复到96维的线性层 |
| `decoder.2.weight` | `[4, 8, 4]`  | 第一层转置卷积核   |
| `decoder.4.weight` | `[8, 1, 4]`  | 第二层转置卷积核   |

`state_dict()` 返回一个有序的、字典式的映射对象，通常可以理解为：

```python
{
    "mask": Tensor(...),
    "encoder.0.weight": Tensor(...),
    "encoder.0.bias": Tensor(...),
    ...
}
```

其中 Key 是字符串，Value 是 `torch.Tensor`。

为什么 ReLU、Pooling、Flatten 没有出现在表中？

因为这些层在你的模型里没有需要保存的参数或持久化 Buffer。

### 3.4 Checkpoint 和 state_dict 有什么区别？

Checkpoint 是一个更宽泛的概念。

如果想中断训练后继续训练，通常会保存如下内容：

```python
# 通用示例，不是当前项目的实现
checkpoint = {
    "epoch": epoch,
    "model_state_dict": net.state_dict(),
    "optimizer_state_dict": opt.state_dict(),}
torch.save(checkpoint, "checkpoint.pt")
```

因为 Adam 不仅依赖当前模型参数，还依赖历史梯度统计量。

而你的项目仅保存：

```python
torch.save(model.state_dict(), path)
```

因此：

**当前项目的 weights.pt 主要用于模型恢复、推理和测试，而不是精确恢复完整的训练过程。**

它没有保存 Optimizer 状态、当前 Epoch 和完整随机数生成器状态。

## 4. Registry 是什么？为什么需要它？（P0）

源码：[registry.py](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/src/ai_model_testbench/registry.py?utm_source=chatgpt.com)

### 4.1 三个必须掌握的概念

| 概念       | 中文            | 作用                     |
| -------- | ------------- | ---------------------- |
| Artifact | 制品            | 训练或转换过程产生的文件           |
| Manifest | 清单、元数据文件      | 记录制品是什么、如何使用及如何校验      |
| Registry | 模型注册表、模型仓库管理器 | 统一管理模型版本、文件路径、保存、加载和转换 |

假设没有 Registry，你的各个测试文件可能到处出现：

```python
torch.load("weights.pt")
torch.load("../models/model_v1.pt")
torch.load("models/latest.pt")
```

这会产生很多问题：不知道加载的是哪个版本、不知道模型对应什么数据、不同测试可能加载不同权重、模型更新后需要修改大量路径。

更重要的是，模型不仅需要权重，还需要标准化参数、异常检测阈值、输入输出规格等信息。

即使权重正确，如果配错了标准化参数或者异常阈值，最终结果仍然可能是错误的。

Registry 的作用就是将这些信息统一管理。

### 4.2 你的项目实际生成的目录

```text
artifacts/
└── models/
    └── conv1d/
        └── v1/
            ├── weights.pt
            ├── model.onnx
            └── manifest.json
```

| 文件              | 内容                       |
| --------------- | ------------------------ |
| `weights.pt`    | PyTorch 模型参数和持久化 Buffer  |
| `model.onnx`    | ONNX 计算图及模型权重等信息         |
| `manifest.json` | 版本、数据、预处理参数、阈值、哈希、输入输出规格 |

这里有一点需要注意：真实的 `artifacts/models/` 已被项目的 `.gitignore` 排除，因此 GitHub 仓库主要保存生成这些文件的代码及实验记录，而不是实际的模型二进制制品。

### 4.3 Registry 全部七个核心方法

| 方法           | 职责                          |
| ------------ | --------------------------- |
| `__init__()` | 确定模型名称、版本和目录                |
| `metadata()` | 读取并校验 Manifest              |
| `path()`     | 获取指定后端的制品路径并校验完整性           |
| `record()`   | 记录制品文件名及 SHA256             |
| `save()`     | 保存 PyTorch 模型状态及初始 Manifest |
| `model()`    | 构建并恢复 PyTorch 模型            |
| `export()`   | 将 PyTorch 模型转换为 ONNX        |

接下来按照实际执行顺序进行源码走读，而不是机械地按照文件顺序讲解。

## 5. 真实源码走读：从训练到模型保存

### 5.1 程序的入口

文件：`scripts/train_autoencoder.py`

```python
from ai_model_testbench.cli import config
from ai_model_testbench.training import train
if __name__ == "__main__":
    train(config())
```

这段代码只有几行，但涉及两个不同的模块。

`config()` 来自项目自己的 `cli.py`，它通过 Python 的 `argparse` 接收命令行参数，然后读取 YAML 文件。

配置加载的核心代码是：

```python
def load_config(path: Path) -> dict:
    return validate(yaml.safe_load(path.read_text(encoding="utf8")))
```

执行过程：

```text
configs/eon.yaml
    ↓
读取文件内容（str）
    ↓
yaml.safe_load()（dict）
    ↓
validate()（配置校验）
    ↓
train(cfg)
```

实际配置文件的一部分如下：

```yaml
task: anomaly
dataset: EON1-Cell-U
model: conv1d
version: v1
device: cpu
backends: [torch, ort]
batch_sizes: [1, 32]
training:
  kpi: A
  window: 96
  seed: 791136
  epochs: 24
  batch: 64
  lr: 0.003
  quantile: 0.98
```

注意，这里存在两个不同的 Batch：

| 参数               | 数值        | 作用                     |
| ---------------- | --------- | ---------------------- |
| `training.batch` | 64        | 模型训练时的 Batch Size      |
| `batch_sizes`    | `[1, 32]` | 模型自动化测试时使用的 Batch Size |

训练 Batch Size 并不会直接限制 ONNX 模型的推理 Batch Size。

### 5.2 训练结束后保存了什么？

文件：`training.py`，以下为训练函数最后几行真实源码。

```python
with torch.inference_mode():
    scores = eon.scores(c.numpy(), net.eval()(c).numpy())
params["threshold"] = float(np.quantile(scores, t["quantile"]))
Registry(cfg).save(net, params)
```

这里的 `params` 很容易让人误解。

**它不是神经网络参数，而是业务相关的预处理和异常检测参数字典。**

根据仓库实际保存的 `experiments/raw_results/b1/manifest.json`，本次训练对应的参数为：

```python
params = {
    "mean": 3399.156746031746,
    "std": 2176.6187894068485,
    "threshold": 1.428100347518921
}
```

传入 `save()` 的数据：

| 参数       | 类型               | 内容            |
| -------- | ---------------- | ------------- |
| `cfg`    | `dict`           | 模型名称、版本、训练配置等 |
| `net`    | `Autoencoder` 对象 | 训练完成的神经网络     |
| `params` | `dict`           | 均值、标准差、异常阈值   |

这三个对象最终共同构成一个可供测试平台使用的模型版本。

### 5.3 Registry.init()：确定模型位置

真实源码：

```python
def __init__(self, cfg: dict, root: Path = Path("artifacts/models")):
    if cfg["model"] != "conv1d" or not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["version"]):
        raise ValueError("unknown model or invalid version")
    self.cfg = cfg
    self.root = root / cfg["model"] / cfg["version"]
    self.manifest = self.root / "manifest.json"
```

逐行理解：

**①** `root: Path = Path("artifacts/models")`

`Path` 来自 Python 标准库 `pathlib`，代表文件系统路径对象。

在 `Path` 中，`/` 运算符被重载，用于拼接路径。

```python
Path("artifacts/models") / "conv1d" / "v1"
```

结果相当于：

```text
artifacts/models/conv1d/v1
```

**②** `re.fullmatch()`

Python 标准库 `re` 提供正则表达式功能。

```python
re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["version"])
```

规定版本名称只能使用英文字母、数字、下划线和连字符，并且不能为空。

| 版本名称           | 校验结果 |
| -------------- | ---- |
| `v1`           | 通过   |
| `v2-candidate` | 通过   |
| `release_2026` | 通过   |
| `../bad`       | 拒绝   |
| `v1/model`     | 拒绝   |

这样可以防止通过版本名称构造非法路径，包括简单的目录穿越攻击（Path Traversal）。

**③ 创建实例属性**

执行：

```python
reg = Registry(cfg)
```

此时 `reg` 内部主要包含：

```python
reg.cfg       # 完整配置字典
reg.root      # artifacts/models/conv1d/v1
reg.manifest  # artifacts/models/conv1d/v1/manifest.json
```

注意：构造函数只确定路径，并没有立即加载模型，也没有创建目录。

这是后面理解模型加载和资源生命周期的基础。

### 5.4 Registry.save()：保存完整模型制品

真实源码：

```python
def save(self, model: nn.Module, params: dict) -> None:
    self.root.mkdir(parents=True, exist_ok=True)
    path = self.root / "weights.pt"
    torch.save(model.state_dict(), path)
    shape = ["batch", 1, self.cfg["training"]["window"]]
    spec = dict(shape=shape, dtype="float32")
    m = {k: self.cfg[k] for k in ("model", "version", "dataset", "training")}
    m.update(
        **params, files={}, data_sha=SHA, data_rev=REV,
        inputs={"kpi": spec}, outputs={"reconstruction": spec},
    )
    self.record(m, "torch", path)
```

仅压缩了原始代码中的换行，逻辑保持不变。

分为四个步骤。

**第一步：创建目录**

```python
self.root.mkdir(parents=True, exist_ok=True)
```

- `parents=True`：父目录不存在时一起创建。
- `exist_ok=True`：目标目录已存在时，不因此报错。

**第二步：保存模型状态**

```python
torch.save(model.state_dict(), path)
```

`torch.save()` 是 PyTorch 提供的序列化 API。

序列化（Serialization）就是将内存中的对象转换为可以持久化保存的字节数据。

反序列化（Deserialization）则是将文件恢复为程序可以使用的对象。

**内存中的模型**

state_dict

**weights.pt**

磁盘中的二进制文件

torch.save()：序列化　｜　torch.load()：反序列化

需要特别注意：`torch.load()` 可以恢复字典，但并不会仅凭这份字典自动重建你的 Autoencoder 结构。

**第三步：定义输入输出规格**

```python
shape = ["batch", 1, self.cfg["training"]["window"]]
spec = dict(shape=shape, dtype="float32")
```

实际生成：

```python
spec = {
    "shape": ["batch", 1, 96],
    "dtype": "float32"
}
```

这里的 `shape` 不是某个实际 Tensor 的 Shape，而是**描述合法 Tensor 的规格（Specification）**。

其中字符串 `"batch"` 表示动态维度，具体值可以由推理输入决定。

接下来：

```python
inputs={"kpi": spec}
outputs={"reconstruction": spec}
```

定义模型的输入名 `kpi` 和输出名 `reconstruction`。

为什么需要名字？因为自动化测试平台必须知道如何向模型传递数据，以及如何取得正确的输出。对于多输入、多输出模型，这尤其重要。

**第四步：构造 Manifest 并登记文件**

```python
m = {k: self.cfg[k] for k in ("model", "version", "dataset", "training")}
```

这是 Python 字典推导式，从完整配置中提取四个相关字段。

```python
m.update(**params, files={}, data_sha=SHA, data_rev=REV,
         inputs={"kpi": spec}, outputs={"reconstruction": spec})
```

`**params` 将字典展开成关键字参数，相当于将 `mean`、`std`、`threshold` 直接加入 `m`。

最后：

```python
self.record(m, "torch", path)
```

这里调用了 Registry 的另一个方法 `record()`。

### 5.5 Registry.record()：登记文件并计算 SHA256

```python
def record(self, m: dict, backend: str, file: Path) -> None:
    m["files"][backend] = dict(name=file.name, sha256=digest(file.read_bytes()))
    dump(self.manifest, m)
```

首先理解输入：

```python
m        # 模型元数据字典
backend  # "torch" 或 "ort"
file     # Path 对象
```

执行：

```python
file.read_bytes()
```

将整个模型文件读取为 Python `bytes` 对象。

然后调用 `io_utils.py` 中的：

```python
def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
```

其中 `hashlib` 是 Python 标准库。

SHA256 将任意长度的字节内容转换为256位哈希值，使用十六进制表示时是64个字符。

真实实验中，`weights.pt` 的哈希值为：

```text
4d7d78fab7f87dce68dd537dbe255d844a00ca7eb6b84acaa4259857d69d86fe
```

最终构造出：

```python
m["files"] = {
    "torch": {
        "name": "weights.pt",
        "sha256": "4d7d78fa..."  # 这里只展示摘要
    }
}
```

然后将整个字典写入 JSON 文件。

`io_utils.py` 的真实写入函数：

```python
def dump(path: Path, obj: object) -> None:
    raw = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw + "\n", encoding="utf8")
```

关键参数：

| 参数                   | 含义                           |
| -------------------- | ---------------------------- |
| `indent=2`           | 使 JSON 更容易阅读                 |
| `ensure_ascii=False` | 保留中文等字符                      |
| `allow_nan=False`    | 拒绝 NaN、Infinity 等非标准 JSON 数值 |
| `encoding="utf8"`    | 使用 UTF-8 编码保存                |

这就是模型训练结束后，`weights.pt` 和 `manifest.json` 的完整生成流程。

## 6. 真实源码走读：如何加载模型

假设现在训练程序已经结束，内存中的 `net` 对象不存在了。

推理平台如何重新获得训练好的模型？

### 6.1 Registry.metadata()：先读取并验证 Manifest

```python
def metadata(self) -> dict:
    m = read(self.manifest)
    if (
        any(m[k] != self.cfg[k] for k in ("model", "version", "dataset", "training"))
        or m["data_sha"] != SHA
    ):
        raise ValueError("manifest mismatch")
    return m
```

`read()` 来自项目的 `io_utils.py`：

```python
def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))
```

处理流程：

```text
manifest.json → 文件内容 str → JSON 解析 → Python dict
```

这里的 `any()` 是 Python 内置函数，只要迭代对象中有一个元素为真，就返回 `True`。

例如你修改配置：

```python
cfg["training"]["window"] = 128
```

但是仍然尝试加载之前窗口长度为96的 `v1` 模型，就会因为训练配置不一致而触发：

```python
ValueError("manifest mismatch")
```

项目采用的是**严格配置一致性策略**，而不是发现参数不一致后自动尝试修复。

注意，这里并不是完整的 Manifest Schema 校验，它主要验证指定配置字段及固定数据哈希。其他字段会在后续任务和后端加载过程中进一步检查。

### 6.2 Registry.path()：定位制品并验证完整性

```python
def path(self, backend: str) -> Path:
    m = self.metadata()
    path = self.root / m["files"][backend]["name"]
    if path.resolve().parent != self.root.resolve():
        raise ValueError("model outside registry")
    verify(path, m["files"][backend]["sha256"])
    return path
```

假设执行：

```python
reg.path("torch")
```

它首先查找：

```python
m["files"]["torch"]["name"]
```

得到 `"weights.pt"`，拼接成：

```text
artifacts/models/conv1d/v1/weights.pt
```

接下来进行两个检查。

**检查一：文件必须处于正确的版本目录内。**

`path.resolve()` 将路径解析为绝对路径，同时处理 `..` 和符号链接等情况。

`path.resolve().parent` 必须等于当前版本目录的绝对路径。

**检查二：文件的 SHA256 必须与 Manifest 一致。**

```python
def verify(path: Path, expected: str) -> None:
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
```

如果文件在复制、下载或存储过程中被截断、损坏或修改，哈希通常就会改变。

这比仅检查文件是否存在更可靠。

### 6.3 Registry.model()：真正恢复神经网络

这是本节必须能够独立写出来的函数。

```python
def model(self) -> nn.Module:
    net = Autoencoder(self.metadata()["training"]["window"])
    net.load_state_dict(
        torch.load(self.path("torch"), map_location="cpu", weights_only=True),
        strict=True
    )
    return net.eval()
```

为了便于学习，将这段源码等价地展开：

```python
def model(self) -> nn.Module:
    meta = self.metadata()
    net = Autoencoder(meta["training"]["window"])
    path = self.path("torch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval()
```

这不是新增功能，只是将嵌套调用拆开。

| 步骤 | 作用 |
|---|---|
| **Autoencoder(96)** | 创建模型结构，初始化参数 |
| **torch.load()** | 读取训练完成的 state_dict |
| **net.load_state_dict()** | 将训练后的参数及 Buffer 加载到对应位置 |
| **net.eval()** | 得到可供推理使用的 PyTorch 模型 |

这里有三个面试常问参数。

**①** `map_location="cpu"`

即使模型权重原来存储于 CUDA 设备，也可以将反序列化的张量存储映射到 CPU。

当前项目所有核心推理实验都是 CPU，因此显式指定 CPU，有利于环境一致性。

**②** `weights_only=True`

限制反序列化过程中允许构造的对象类型，主要面向 Tensor、基本类型及受允许的对象，降低任意 Python 对象反序列化带来的安全风险。

它并不意味着只能读取神经网络 Weight，Buffer 等状态也可以加载；同时，它也不是完整的安全沙箱，仍不应随意加载不可信来源的模型文件。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation+1

**③** `strict=True`

要求 `state_dict` 中的键与模型所需的键严格对应，缺失参数或出现额外参数都会报错。

例如模型需要：

```python
"encoder.0.weight"  # Shape [8, 1, 5]
```

但是文件中只有：

```python
"encoder.0.weight"  # Shape [1, 1, 5]
```

加载会失败。

还要注意：即使设置 `strict=False`，同名参数的 Shape 不匹配通常仍然会导致 `RuntimeError`。`strict=False` 主要放宽缺失键和额外键的限制，并不意味着任意权重都能加载。

最后的 `net.eval()` 将模型设置为评估模式，但不会自动关闭梯度计算。关闭梯度计算仍需使用 `torch.inference_mode()` 等机制。

下一节 Backend 课程会看到它们如何配合使用。

## 7. ONNX 是什么？（P0）

### 7.1 ONNX 是文件格式、标准还是推理框架？

ONNX（Open Neural Network Exchange）是一种开放的神经网络模型表示标准，同时定义了模型的文件格式、计算图结构和算子规范。

**ONNX 不是推理引擎，它描述模型应该如何计算，而不是负责实际执行计算。**

| 技术           | 本质              | 主要作用                |
| ------------ | --------------- | ------------------- |
| PyTorch      | 深度学习框架          | 训练与推理               |
| ONNX         | 模型表示标准          | 描述和交换模型             |
| ONNX Runtime | 推理引擎            | 加载并执行 ONNX 模型       |
| TensorRT     | NVIDIA 推理优化 SDK | 针对 NVIDIA 硬件优化和执行模型 |

```mermaid
flowchart TD
  A["PyTorch 模型"]
  B["TensorFlow 模型"]
  C["## ONNX<br/>统一计算图、算子规范与模型参数"]
  D["model.onnx"]
  E["ONNX Runtime"]
  F["TensorRT"]
  G["其他兼容引擎"]
  A & B --> C --> D
  D --> E & F & G
```

不同引擎需要满足相应的算子、OpSet、数据类型及硬件兼容要求，并不是所有 ONNX 模型都可以在所有引擎中直接运行。

### 7.2 为什么不直接使用 weights.pt？

比较一下两种文件。

| 对比               | 项目的 weights.pt | 项目的 model.onnx        |
| ---------------- | -------------- | --------------------- |
| 模型权重             | 有              | 有                     |
| 模型计算结构           | 没有完整计算图        | 有                     |
| Mask             | 持久化 Buffer     | 包含等价的图计算及常量           |
| 需要 Autoencoder 类 | 是              | 否                     |
| 推理必须依赖 PyTorch   | 当前加载方式需要       | 不需要                   |
| 跨语言推理            | 当前方式不方便        | 支持兼容的 Python、C++ 等运行时 |
| 输入输出规格           | 依赖外部描述         | 图中包含相关信息              |

你的 PyTorch 模型恢复过程是：

```python
net = Autoencoder(96)
net.load_state_dict(torch.load("weights.pt", weights_only=True))
```

而使用 ONNX Runtime：

```python
import onnxruntime as ort
session = ort.InferenceSession("model.onnx")
```

ORT 不需要知道原来的 `Autoencoder` Python 类是如何定义的。

它根据 ONNX 文件中的计算图，确定每一步需要执行什么运算。

但是，ONNX 文件不会自动包含整个异常检测业务。你的标准化、滑动窗口生成、重构误差计算、异常阈值判断仍然由其他代码和 Manifest 管理。

这也是第6课 Task Adapter 存在的原因。

## 8. ONNX 计算图的基础知识

### 8.1 什么是计算图（Computational Graph）？

回到你项目中的真实模型：

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.decoder(self.encoder(x * self.mask))
```

对于人类，这是一行 Python 代码。

对于推理引擎，可以将其展开成一系列数学运算及其依赖关系，这就是计算图。

根据真实 Autoencoder 结构绘制的简化计算图，并非实际导出的 ONNX 节点清单

```mermaid
flowchart TD
  A["Input: kpi<br/>[B, 1, 96]<br/>输入张量"]
  B["Mul<br/>[B, 1, 96]<br/>乘以 Mask，最后8点置零"]
  C["Conv → ReLU → AveragePool<br/>[B, 8, 48]<br/>第一层卷积与池化"]
  D["Conv → ReLU → AveragePool<br/>[B, 4, 24]<br/>第二层卷积与池化"]
  E["Flatten<br/>[B, 96]<br/>展平"]
  F["Linear → Tanh<br/>[B, 12]<br/>12维潜在表示"]
  G["Linear → Unflatten<br/>[B, 4, 24]<br/>恢复特征图"]
  H["ConvTranspose → ReLU<br/>[B, 8, 48]<br/>第一次上采样"]
  I["ConvTranspose<br/>[B, 1, 96]<br/>第二次上采样"]
  J["Output: reconstruction<br/>[B, 1, 96]<br/>输出重构序列"]
  A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

图中的边表示张量数据的传递关系，节点表示数学运算。

推理引擎沿着计算图的依赖关系执行运算，最终得到输出。ONNX 实际导出时可能还包含额外的 Shape、Constant、Reshape 等节点。

### 8.2 六个必须认识的 ONNX 概念

| 概念          | 白话解释        | 项目对应内容             |
| ----------- | ----------- | ------------------ |
| Graph       | 完整运算流程      | Autoencoder 的前向计算图 |
| Operator    | 一种数学运算的规范   | Conv、Relu、Mul      |
| Node        | 某个算子的具体使用实例 | 第一层卷积              |
| Tensor      | 多维数组数据      | `[B,1,96]` 输入      |
| Initializer | 图中预先存储的张量   | 卷积权重、Bias 等        |
| OpSet       | 算子规范的版本集合   | 项目使用17             |

Operator 和 Node 的区别值得注意。

你的 Autoencoder 有两层普通卷积。它们使用相同类型的 ONNX 算子 `Conv`，但是对应不同的计算节点，各自具有不同的权重和输入。

推理引擎知道 Conv 算子的数学含义，就可以使用输入 X、权重 W 和 Bias b 完成卷积计算。

### 8.3 为什么需要 OpSet？

OpSet 是 Operator Set 的简称。

随着 ONNX 标准演进，同一个算子的参数、行为和支持的数据类型可能发生变化。

因此，推理引擎需要知道：

> 这份模型使用的是哪个版本的算子规范？

你的项目指定：

```python
opset_version=17
```

代表导出时以 ONNX 主域的 OpSet 17 作为目标算子规范。

注意，OpSet 17 不等于 ONNX Python 库版本17，也不等于模型版本 `v1`。

| 版本类型             | 当前项目   |
| ---------------- | ------ |
| 模型业务版本           | `v1`   |
| ONNX OpSet       | 17     |
| PyTorch 库版本      | 2.8.0  |
| ONNX 库版本         | 1.19.1 |
| ONNX Runtime 库版本 | 1.23.2 |

这些库版本均来自项目真实的 `pyproject.toml`。

## 9. 真实源码走读：Registry.export()（P0）

这是本节另一段必须能够独立编写的核心代码。

### 9.1 ONNX 导出入口

文件：`scripts/export_models.py`

```python
from ai_model_testbench.cli import config
from ai_model_testbench.registry import Registry
if __name__ == "__main__":
    reg = Registry(config())
    reg.export()
    print(reg.metadata())
```

注意，这里没有重新训练模型。

它只做三件事：读取配置、创建 Registry、加载已经训练好的模型并导出 ONNX。

### 9.2 完整 export() 方法

```python
def export(self) -> None:
    m = self.metadata()
    path = self.root / "model.onnx"
    axes = {n: {0: "batch"} for n in [*m["inputs"], *m["outputs"]]}
    torch.onnx.export(
        self.model(),
        torch.zeros(1, 1, m["training"]["window"]),
        str(path),
        input_names=list(m["inputs"]),
        output_names=list(m["outputs"]),
        opset_version=17,
        dynamic_axes=axes,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(str(path), full_check=True)
    self.record(m, "ort", path)
```

这是仓库中的完整真实方法。

### 9.3 torch.onnx.export() 的工作原理

你可以先将其理解为以下过程：

```text
恢复 PyTorch 模型
        ↓
提供一个示例输入
        ↓
捕获模型的前向计算
        ↓
将 PyTorch 运算转换为 ONNX 运算
        ↓
保存计算图和模型权重
        ↓
生成 model.onnx
```

你的项目使用传统的 ONNX 导出器，通过示例输入捕获模型计算并转换到 ONNX 图表示。

它不是将 `.pt` 文件简单改名为 `.onnx`，也不是将权重矩阵直接复制过去。

### 9.4 每一个参数详解

| 参数              | 实际值                   | 作用                              |
| --------------- | --------------------- | ------------------------------- |
| `model`         | `self.model()`        | 恢复已训练的 Autoencoder              |
| `args`          | `torch.zeros(1,1,96)` | 示例输入                            |
| `f`             | `str(path)`           | ONNX 输出文件路径                     |
| `input_names`   | `["kpi"]`             | 输入张量名称                          |
| `output_names`  | `["reconstruction"]`  | 输出张量名称                          |
| `opset_version` | `17`                  | 目标算子规范                          |
| `dynamic_axes`  | 动态 Batch 字典           | 声明哪些维度可以变化                      |
| `dynamo`        | `False`               | 使用传统导出器                         |
| `external_data` | `False`               | 请求将模型数据保存在 ONNX 文件内，不单独使用外部权重文件 |

其中，`self.model()` 会再次触发前面学习过的模型恢复及完整性校验流程。

### 9.5 为什么需要 Dummy Input？

```python
torch.zeros(1, 1, m["training"]["window"])
```

实际等价于：

```python
dummy = torch.zeros(1, 1, 96)
```

默认环境下，这会生成一个 CPU 上的 `float32` Tensor，所有元素为0。

Dummy Input 是用于帮助导出器捕获模型计算过程的示例输入。

它有几个重要作用：

- 提供模型输入的 Rank、Shape 和 Dtype。
- 触发模型的前向计算路径。
- 帮助导出器捕获不同运算之间的依赖关系。

它不是训练数据，也不会重新训练模型。

对于你的 Autoencoder，由于前向计算没有依赖输入数值的 Python 分支，使用全零示例输入是合理的。

但对于存在复杂数据依赖控制流的模型，仅使用一个示例输入的传统追踪方法可能无法正确表示所有执行路径。这是传统导出器的局限之一。

## 10. 动态 Batch 与固定窗口长度（P0）

### 10.1 这行代码是什么意思？

```python
axes = {n: {0: "batch"} for n in [*m["inputs"], *m["outputs"]]}
```

先理解：

```python
m["inputs"] = {"kpi": spec}
m["outputs"] = {"reconstruction": spec}
```

对字典使用 `*` 解包时，会取得它的 Key。

因此：

```python
[*m["inputs"], *m["outputs"]]
```

结果是：

```python
["kpi", "reconstruction"]
```

再通过字典推导式，得到：

```python
axes = {
    "kpi": {0: "batch"},
    "reconstruction": {0: "batch"}
}
```

含义是：

- 输入张量的第0维动态变化。
- 输出张量的第0维动态变化。
- 两者使用相同的符号维度名称 `batch`。

### 10.2 为什么 Dummy Input 的 Batch 为1，却可以推理32个样本？

因为 `dynamic_axes` 将第0维声明为动态维度。

**动态 Batch 演示**

<InferenceLab mode="batch">

每个窗口96个时间点

B = 1 · B = 4 · B = 32

输入 Shape

**[1, 1, 96]**

输出 Shape

**[1, 1, 96]**

输入元素数量

**96**

输入张量数据大小（FP32）

**384 B**

示意图不代表实际内存分配；未计入模型权重、中间张量及运行时开销。

</InferenceLab>

### 10.3 为什么窗口长度96不能动态变化？

这不仅是 ONNX 导出参数的问题，而是模型结构本身决定的。

回顾：

```python
n = window // 4
nn.Linear(n * 4, 12)
```

对于96点窗口：

```python
n = 24
nn.Linear(96, 12)
```

因此模型线性层的权重 Shape 是 `[12,96]`，而 Mask 的 Shape 是 `[1,1,96]`。

如果改成128点窗口：

- 输入和 Mask 不匹配。
- Flatten 后的特征维度变成128。
- 原来的 Linear 层无法接受128维输入。

| 输入 Shape    | 是否符合当前模型规格 |
| ----------- | ---------- |
| `[1,1,96]`  | 是          |
| `[32,1,96]` | 是          |
| `[64,1,96]` | 是，仍需考虑资源限制 |
| `[1,1,128]` | 否          |
| `[1,2,96]`  | 否          |
| `[0,1,96]`  | 当前平台拒绝     |

**动态维度必须得到模型计算结构的支持，不能仅通过修改 dynamic_axes 让任何维度都变成动态的。**

这也是模型部署岗位非常重要的基础知识。

### 10.4 为什么使用 dynamo=False？

PyTorch 存在传统 ONNX 导出方式和较新的基于 `torch.export` 的导出方式。

| 参数             | 导出方式                | 动态维度配置                |
| -------------- | ------------------- | --------------------- |
| `dynamo=False` | 传统 TorchScript 路径   | `dynamic_axes`        |
| `dynamo=True`  | 较新的 torch.export 路径 | 优先使用 `dynamic_shapes` |

较新的官方文档推荐基于 `torch.export` 的导出器。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch Tutorials 2.15.0+cu132 documentation+2

但是，你项目的 `docs/decisions.md` 已经明确记录了选择传统导出器的原因：保留 PyTorch 2.8 的旧导出器，以确保当前计算图能够复现；升级前需要验证新导出器、动态维度及输出。

所以面试时不要回答成“旧导出器一定比新导出器好”。

正确的工程思维是：**当前项目优先保证可复现性，导出器升级需要经过兼容性验证和回归测试。**

## 11. ONNX Checker 能验证什么？（P0）

导出完成后，项目不会直接将文件登记为可使用的制品。

首先执行：

```python
onnx.checker.check_model(str(path), full_check=True)
```

这个 API 来自 `onnx` 库，而不是 `onnxruntime`。

`full_check=True` 还会运行 Shape Inference Check，即形状推断相关检查。

[image](https://www.google.com/s2/favicons?domain=https://onnx.ai\&sz=32)

ONNX 1.25.0 documentation+1

### 11.1 能验证和不能验证的内容

| 检查内容                 | ONNX Checker |
| -------------------- | ------------ |
| ONNX 模型是否符合基本格式规范    | 能            |
| 计算图的节点引用是否合法         | 能            |
| 算子及相关属性是否符合适用规范      | 能            |
| 部分 Shape 和类型推断问题     | 能            |
| 目标推理引擎是否一定能运行        | 不能保证         |
| PyTorch 和 ORT 输出是否一致 | 不能           |
| 模型异常检测准确率是否达标        | 不能           |
| 推理延迟是否满足要求           | 不能           |
| 模型是否达到业务要求           | 不能           |

一个 ONNX 模型即使结构完全合法，也可能使用错误的权重、错误的计算逻辑，产生完全错误的预测结果。

因此，ONNX 官方同样明确区分了模型结构检查与推理、预测准确性验证。

[image](https://www.google.com/s2/favicons?domain=https://onnx.ai\&sz=32)

Get Started

### 11.2 这正是你的 AI 测试平台存在的理由

模型转换不是以成功生成 ONNX 文件为终点。

还必须依次验证：

| 顺序 | 检查 | 内容 |
|---|---|---|
| 01 | **制品完整性** | Artifact Integrity · 文件存在、版本对应、SHA256一致 |
| 02 | **计算图合法性** | Graph Validation · ONNX Checker |
| 03 | **运行时兼容性** | Runtime Compatibility · ORT 加载、Provider、输入输出规格 |
| 04 | **数值一致性** | Numerical Parity · PyTorch 与 ORT 输出误差 |
| 05 | **业务准确性** | Task Accuracy · 异常检测 F1、Recall、预测一致率 |
| 06 | **性能与鲁棒性** | Performance & Robustness · 延迟、吞吐量、内存及异常输入 |

第1、2项是本节的核心内容，第3项在下一节讲解，第4至6项将在后续自动化测试和质量保障模块详细学习。

### 11.3 你的项目实际转换效果如何？

我核对了仓库中的 [parity.csv](https://github.com/corefrank/AI-Model-TestBench/blob/148e887d0cb90854e63e8dfa02ea55f6dbcefe0e/experiments/p0/summaries/parity.csv?utm_source=chatgpt.com)，以及 `tests/model/test_validation.py` 中真实的一致性测试代码。

异常预测一致率

**100%**

2785个测试窗口

最大绝对输出误差

**1.19 × 10⁻⁶**

低于 10⁻⁵ 的配置门限

平均绝对输出误差

**7.62 × 10⁻⁸**

F1 与 Recall 差异

**0**

注意：预测一致率100%不代表模型异常检测准确率100%，也不代表浮点输出完全一样。

它表示在当前固定测试集、FP32 模型和实验环境下，两种后端最终给出的异常分类结果完全一致。

## 12. 最终 Manifest 长什么样？（P0）

ONNX Checker 执行成功后，调用：

```python
self.record(m, "ort", path)
```

于是 Manifest 新增了 ORT 制品记录。

以下基于仓库真实实验 Manifest 展示，省略部分训练参数并缩短 SHA256 字符串。

```json
{
  "model": "conv1d",
  "version": "v1",
  "dataset": "EON1-Cell-U",
  "training": {
    "kpi": "A",
    "window": 96,
    "epochs": 24
  },
  "mean": 3399.156746031746,
  "std": 2176.6187894068485,
  "threshold": 1.428100347518921,
  "files": {
    "torch": {"name": "weights.pt", "sha256": "4d7d78fa..."},
    "ort": {"name": "model.onnx", "sha256": "8bceaa04..."}
  },
  "data_sha": "b6b4a0ae...",
  "data_rev": "f8a8b418...",
  "inputs": {
    "kpi": {"shape": ["batch", 1, 96], "dtype": "float32"}
  },
  "outputs": {
    "reconstruction": {"shape": ["batch", 1, 96], "dtype": "float32"}
  }
}
```

你需要理解 Manifest 的四大作用：

| 作用      | 相关字段                                       |
| ------- | ------------------------------------------ |
| 模型身份与版本 | `model`、`version`                          |
| 数据与训练追溯 | `dataset`、`data_sha`、`data_rev`、`training` |
| 业务计算参数  | `mean`、`std`、`threshold`                   |
| 制品与接口规范 | `files`、`inputs`、`outputs`                 |

**Manifest 是连接训练、模型部署、推理后端和自动化测试平台的重要数据契约。**

例如下一节的 Backend 会读取：

```python
meta = registry.metadata()
self.inputs = meta["inputs"]
self.outputs = meta["outputs"]
```

然后根据这些规格对真正的输入输出 Tensor 进行检查。

## 13. 工程可靠性：模型损坏了怎么办？

这是特别适合爱立信测试平台岗位面试的部分。

### 13.1 项目的多层检查机制

| 故障               | 检查位置                  | 异常                |
| ---------------- | --------------------- | ----------------- |
| 非法模型版本           | `Registry.__init__()` | ValueError        |
| Manifest 不存在     | `read()`              | FileNotFoundError |
| JSON 格式错误        | `json.loads()`        | JSONDecodeError   |
| 配置与 Manifest 不一致 | `metadata()`          | ValueError        |
| 指定后端未登记          | `path()`              | KeyError          |
| 文件路径越界           | `path()`              | ValueError        |
| 权重文件不存在          | `verify()`            | FileNotFoundError |
| 权重文件被截断          | `verify()`            | ValueError        |
| 权重尺寸不匹配          | `load_state_dict()`   | RuntimeError      |
| ONNX 图结构不合法      | ONNX Checker          | ValidationError   |

当前实现采用 **Fail Fast（快速失败）** 策略：尽可能在执行模型推理之前暴露异常，而不是继续运行并生成不可信的结果。

### 13.2 真实故障注入案例 F07、F08

我进一步阅读了 `src/ai_model_testbench/faults.py`。

项目确实针对模型制品设计了两类不同的故障。

**F07：权重文件损坏**

真实源码：

```python
elif case == "F07":
    reg.path("torch").write_bytes(b"truncated")
```

这行代码将隔离实验目录中的正常权重文件替换成几个字节。

随后平台再次加载文件时，SHA256 校验失败。

**F08：模型结构不兼容**

真实源码：

```python
elif case == "F08":
    path = reg.path("torch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    state["encoder.0.weight"] = state["encoder.0.weight"][:1]
    torch.save(state, path)
    reg.record(meta, "torch", path)
```

这是一个很有价值的工程测试设计。

原始卷积核：

```python
[8, 1, 5]
```

经过切片 `[:1]`：

```python
[1, 1, 5]
```

但是，代码在修改权重后重新调用：

```python
reg.record(meta, "torch", path)
```

重新计算并记录了 SHA256。

为什么故意这么做？

因为如果不更新哈希，错误会在 SHA256 检查阶段被拦截，根本无法验证结构兼容性检查是否有效。

| 故障 | 操作 | 检查结果 | 目的 |
|---|---|---|---|
| **F07：文件损坏** | 修改文件内容 | SHA256 校验失败 | 验证完整性检查 |
| **F08：结构错误** | 修改权重并更新哈希 | SHA256 校验通过 → 权重加载失败 | 验证结构兼容性检查 |

这就是软件测试中隔离故障原因的思想。

**设计一个测试时，不仅要验证系统能报错，还要证明预期的检查机制确实发挥了作用。**

第13课会进一步详细讲解故障注入。

### 13.3 当前 Registry 的局限

这些也是面试官可能追问的地方。

| 当前实现            | 局限与改进方向               |
| --------------- | --------------------- |
| 本地文件系统 Registry | 不支持远程集中式模型仓库          |
| SHA256          | 验证文件一致性，但不能证明来源可信     |
| `strict=True`   | 验证参数加载兼容性，但不能保证模型语义正确 |
| Manifest 字段检查   | 没有完整的 Schema 验证体系     |
| `save()` 直接写入文件 | 不是事务式或原子化发布           |
| 同版本可以重新保存       | 没有强制版本不可变             |
| `read_bytes()`  | 每次完整读取，大模型需要考虑流式哈希及开销 |

尤其要理解：如果有人同时替换模型文件和 Manifest 中的哈希，SHA256 本身无法识别这套文件是否可信。因此生产系统还可能需要数字签名、可信来源、访问控制等机制。

不要在面试中把这个本地 Registry 描述为完整的企业级 MLOps 模型仓库。

## 14. 实际代码练习（必须完成）

建议你真正打开 IDE 进行操作，而不是只阅读下面的代码。

### 练习一：观察真实 state_dict（3分钟）

在项目根目录运行 Python，环境需已安装项目依赖并生成模型制品。

```python
from pathlib import Path
from ai_model_testbench.config import load_config
from ai_model_testbench.registry import Registry
cfg = load_config(Path("configs/eon.yaml"))
reg = Registry(cfg)
net = reg.model()
for name, tensor in net.state_dict().items():
    print(name, tuple(tensor.shape), tensor.dtype)
```

要求能够回答：为什么 Mask 在其中？为什么 ReLU 没有参数？Linear 层的输入维度为什么是96？

如果本地还没有生成模型文件，需要在准备好 EON 数据后执行：

```bash
python scripts/train_autoencoder.py --config configs/eon.yaml
python scripts/export_models.py --config configs/eon.yaml
```

如果已经存在正式的 `v1` 制品，不要随意重复训练覆盖它们。

### 练习二：独立保存、恢复和导出模型（7分钟）

不看 `Registry` 的实现，在临时目录中完成以下任务：

**独立编码任务**

<StudyList name="m2-4-practice" total="7">

<label><input type="checkbox"> 实例化 Autoencoder(96)</label>

<label><input type="checkbox"> 使用 state_dict 和 torch.save 保存权重</label>

<label><input type="checkbox"> 重新实例化 Autoencoder 并恢复权重</label>

<label><input type="checkbox"> 使用 torch.inference_mode 比较恢复前后的输出</label>

<label><input type="checkbox"> 导出 ONNX，设置输入名和输出名</label>

<label><input type="checkbox"> 设置动态 Batch</label>

<label><input type="checkbox"> 运行 ONNX Checker</label>

</StudyList>

> [!note]+ 粘贴稿说明
> “查看练习参考代码”后的折叠内容未随原文复制。

### 练习三：检查实际 ONNX 计算图（5分钟）

```python
import onnx
from pathlib import Path
path = Path("artifacts/models/conv1d/v1/model.onnx")
model = onnx.load(str(path))
print("OpSet:", model.opset_import)
print("Inputs:", model.graph.input)
print("Outputs:", model.graph.output)
for node in model.graph.node:
    print(node.op_type, list(node.input), list(node.output))
for init in model.graph.initializer:
    print(init.name, list(init.dims))
```

理解对象层级：

| 对象                        | 类型及内容           |
| ------------------------- | --------------- |
| `model`                   | ONNX ModelProto |
| `model.graph`             | GraphProto      |
| `model.graph.node`        | 计算节点集合          |
| `node.op_type`            | 算子类型字符串         |
| `node.input`              | 节点输入名称集合        |
| `node.output`             | 节点输出名称集合        |
| `model.graph.initializer` | 模型初始张量集合        |

也可以使用可视化工具 [Netron](https://netron.app/?utm_source=chatgpt.com) 在本地打开 `model.onnx`，查看导出的真实计算图。

[Raw data in Protobuf  · Issue #2825 · onnx/onnx · GitHub](https://images.openai.com/static-rsc-4/ToLi6sdKywdg0tDJJ9XF1MRGZBS-4hFdCuhMijiJDtNejaZ2b8-ybULxKtPA5U2nA659j4VM5xs28zAbSuPfspYaYajyAVkj6d5eOBx9ghb9GgF7I9tGiKPl2xWbFgEK4A3rXgZ666BeNt3jG4Fi5uSDxat_ndAanbnmyBXAOtE?purpose=inline)

[github.com](https://github.com/onnx/onnx/issues/2825?utm_source=chatgpt.com)

Netron 通用界面示例，并非你的项目实际计算图。

### 练习四：新增自己的测试（选做，P1）

项目已经有文件损坏及权重结构错误测试，你可以尝试新增一个真正独立的测试，例如：

**Manifest 中的制品路径指向模型目录外时，Registry 是否拒绝加载？**

建议使用 Pytest 的 `tmp_path` 构造隔离目录，不修改正式的 `v1` 制品。

完成并通过测试后，这才是你能够明确说明由自己编写、执行和验证的新增工程贡献。

Pytest Fixture 的具体实现将在模块三讲解。

## 15. 问题与参考回答

### Q1：介绍一下你的模型部署流程。

**P0，必须掌握。**

我的项目使用 PyTorch 训练用于通信 KPI 异常检测的 1D-CNN Autoencoder。训练完成后，通过自定义 Registry 保存模型的 state_dict，并生成包含模型版本、训练配置、数据哈希、标准化参数、异常阈值及输入输出规格的 Manifest。

随后恢复 PyTorch 模型，使用 torch.onnx.export 将其转换为 ONNX 格式，并支持动态 Batch。导出后通过 ONNX Checker 验证计算图合法性，将模型文件及其 SHA256 登记到 Manifest。

测试阶段分别通过 PyTorch 和 ONNX Runtime 执行推理，并验证两种后端的准确性、数值一致性、鲁棒性及性能。

### Q2：为什么你的项目需要 Model Registry？

因为 AI 模型测试不仅依赖模型权重，还依赖正确的模型结构、版本、预处理参数、异常检测阈值以及输入输出规格。

Registry 将这些信息统一管理，并在加载模型前检查配置一致性、文件路径和 SHA256，避免测试过程中使用错误版本或损坏的制品，提高测试的可靠性和可追溯性。

### Q3：ONNX 和 ONNX Runtime 有什么区别？

ONNX 是开放的模型表示标准，用于描述计算图、算子和模型权重；ONNX Runtime 是推理引擎，用于加载并执行 ONNX 模型。

我通过 ONNX 将 PyTorch 模型转换为与原始 Python 模型定义相对独立的计算图，再通过 ONNX Runtime 执行推理。

### Q4：如何证明模型成功转换了？

首先使用 ONNX Checker 检查模型结构，再通过目标推理引擎实际加载模型，检查输入输出契约。

之后使用相同的输入数据分别执行 PyTorch 和 ORT 推理，比较张量误差、预测一致率以及 F1 和 Recall。

在项目记录的固定2785个测试窗口上，两种后端的最大绝对输出误差约为1.19×10⁻⁶，异常预测一致率为100%，F1 和 Recall 没有变化。

这些结论仅适用于当前模型、固定数据集和实验环境。

### Q5：为什么既需要 SHA256，又需要 strict=True？

SHA256 验证的是模型文件内容是否与登记的内容一致，而 `strict=True` 主要保证权重字典的键与模型结构严格对应，加载过程还会检查参数尺寸是否兼容。

即使一个错误的权重文件拥有正确登记的 SHA256，它仍然可能与模型结构不兼容。因此需要两层独立的检查机制。

项目还通过文件截断和修改卷积核尺寸的故障注入，分别测试了这两类检查。

### Q6：这个项目哪些代码是你自己完成的？

这需要根据真实参与程度回答。

你可以说明项目需求、架构目标、技术选型方向、实验规范及开发任务书由你制定，初始实现和实验主要借助 Codex 完成。目前通过源码走读、独立复现、修改及新增测试掌握系统实现。

如果完成了本节的独立代码和新增测试，再具体说明自己完成了哪些功能、观察到什么结果。

不要把 AI 生成的全部代码描述成个人独立完成。

## 16. 可能的连续追问

|追问                 | 回答关键词                     |
| --------------------- | ------------------------- |
| state_dict 保存模型结构吗？   | 不包含完整模型计算结构               |
| Mask 会被保存吗？           | 持久化 Buffer 会              |
| Checkpoint 能恢复训练吗？    | 取决于保存内容，当前没有 Optimizer 状态 |
| strict=False 就不会报错吗？  | 同名参数 Shape 不匹配仍可能报错       |
| eval() 会关闭梯度吗？        | 不会                        |
| 为什么 Dummy Input 使用全零？ | 捕获计算结构，不是重新训练             |
| 为什么 Batch 可以动态变化？     | 模型支持且导出声明动态第0维            |
| 为什么不能输入128点窗口？        | Mask 和 Linear 层结构固定       |
| ONNX Checker 通过就能部署吗？ | 还需要运行时、准确性和性能验证           |
| ONNX 一定比 PyTorch 快吗？  | 不一定，必须实际 Benchmark        |
| SHA256 能证明模型可信吗？      | 不能证明来源可信                  |
| Manifest 为什么保存阈值？     | 阈值属于模型业务决策的一部分            |
| 为什么不把预处理也导出到 ONNX？    | 当前选择任务逻辑和推理计算解耦           |
| 能否直接迁移至 TensorRT？     | 需要确认算子、硬件和运行时兼容性          |

## 17. 主动回忆测试

建议关闭前面的讲解，先独立回答，再点击查看答案。

**第4课自测**

<StudyList name="m2-4-recall" total="8">

> [!question]- 1. 模型训练结束后，net.state_dict() 中具体有什么？
> 模型参数及持久化 Buffer，不包含完整的 forward 计算逻辑。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 2. 如何仅使用 weights.pt 恢复模型？
> 先实例化对应结构的 Autoencoder，再 torch.load 和 load_state_dict，最后设置 eval。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 3. ONNX 和 ONNX Runtime 的本质区别是什么？
> 前者描述模型及计算图，后者执行模型推理。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 4. Dummy Input 为 [1,1,96]，为什么可以使用 [32,1,96] 推理？
> 因为模型支持批量计算，导出时动态声明了第0维。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 5. ONNX Checker 能证明预测结果正确吗？
> 不能，必须执行推理并比较模型输出及任务准确性。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 6. F08 为什么修改权重后还要重新计算 SHA256？
> 让完整性检查通过，单独验证模型结构兼容性检查。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 7. Registry.save()、model()、export() 分别负责什么？
> 保存制品、恢复 PyTorch 模型、导出并登记 ONNX 模型。

<label><input type="checkbox"> 我能够独立回答</label>

> [!question]- 8. 为什么 ONNX 模型之外还需要 Manifest？
> 业务版本、数据追溯、预处理参数、异常阈值及制品哈希等需要额外管理。

<label><input type="checkbox"> 我能够独立回答</label>

</StudyList>

## 18. 本节课考前速记

以下是本节课最值得记忆的内容。

| 技术              | 一句话记忆             |
| --------------- | ----------------- |
| Deployment      | 让训练完成的模型在目标环境可靠运行 |
| state_dict      | 参数和持久化 Buffer 字典  |
| Checkpoint      | 模型或训练状态快照         |
| torch.save      | 序列化保存             |
| torch.load      | 反序列化读取            |
| load_state_dict | 将状态加载到模型结构中       |
| weights_only    | 限制反序列化对象          |
| strict          | 严格匹配模型状态键         |
| map_location    | 指定张量存储加载设备        |
| ONNX            | 模型计算图表示标准         |
| ONNX Runtime    | ONNX 模型推理引擎       |
| OpSet           | 算子规范版本            |
| Dummy Input     | 用于导出时捕获模型计算的示例输入  |
| Dynamic Axes    | 声明动态维度            |
| Checker         | 验证 ONNX 模型合法性     |
| Registry        | 模型制品统一管理          |
| Manifest        | 模型元数据和使用规范        |
| Artifact        | 模型相关制品文件          |
| SHA256          | 文件完整性校验           |

**最后，只记住这一条核心调用链：**

```text
# 训练
train(cfg)
    → Registry(cfg).save(net, params)
        → torch.save(model.state_dict(), path)
        → record()

# 模型转换
Registry(cfg).export()
    → model()
        → metadata()
        → path("torch")
        → verify()
        → torch.load()
        → load_state_dict()
        → eval()
    → torch.onnx.export()
    → onnx.checker.check_model()
    → record()
```

上面是调用链伪代码，并非可直接执行的 Python 程序。

本节所有关键实现均已根据仓库提交 `148e887d` 的源码核对，实验数值来自仓库真实记录。我没有重新运行训练、导出和测试，因此不会将已有实验描述为本次独立复现结果。

**第4课结束。**

下一节是 **第5课：Backend 抽象层与 ONNX Runtime（90分钟）**。

那一节将重点解决软件架构中的抽象、接口、继承、多态、工厂模式和解耦，并结合你的 `backends.py` 全部核心源码，让你能够独立编写一个同时支持 PyTorch 和 ONNX Runtime 的统一推理后端。这也是模块二中工程价值最高、最贴近爱立信测试平台岗位的一节课。

<script setup>
import InferenceLab from "../InferenceLab.vue"
import StudyList from "../StudyList.vue"
</script>
