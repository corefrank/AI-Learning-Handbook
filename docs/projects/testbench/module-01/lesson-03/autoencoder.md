---
title: 模块一 · 第3课：1D-CNN Autoencoder 与异常检测原理
label: 1D-CNN Autoencoder 与异常检测原理
order: 1
tags:
  - PyTorch
  - CNN
  - Autoencoder
  - Anomaly Detection
archive: assets/autoencoder.html.txt
---
# 模块一 · 第3课：1D-CNN Autoencoder 与异常检测原理

| 课程信息 | 内容 |
|---|---|
| 优先级 | P0 |
| 建议时间 | 75分钟 |
| 核心源码 | `registry.py`、`training.py`、`eon.py` |
| 课程定位 | 理解被测试的 AI 模型 |
| 服务于后续课程 | ONNX 导出、模型契约、准确性测试、鲁棒性测试 |

本节课我们需要弄明白四件事：模型是如何构建的、如何训练的、如何判断异常的，以及如何验证模型的准确性。

由于我们的主要目标是应聘爱立信 AI 测试平台开发岗位，不需要深入研究卷积神经网络的数学证明，但必须理解模型内部的数据流和工作原理，否则无法合理地设计 AI 模型测试用例。

---

## 一、为什么 Autoencoder 可以检测异常？

### 1.1 什么是 Autoencoder？

Autoencoder（自编码器）是一种尝试将输入数据压缩，再重新恢复输入数据的神经网络。

它由三个部分组成：

- Encoder（编码器）：提取特征、压缩信息。
- Latent Representation（潜在表示）：压缩后的核心特征。
- Decoder（解码器）：根据压缩后的信息恢复原始数据。

![自编码器结构](assets/autoencoder.svg)

自编码器通过不断缩小输入与重构输出之间的差距，学习数据中的规律。

其数学表达式非常简单：

$$
z=Encoder(x)
$$

$$
\hat{x}=Decoder(z)
$$

其中：

- $x$：原始输入。
- $z$：压缩后的特征。
- $\hat{x}$：模型重构的结果。

模型训练的目标是让重构结果尽量接近原始输入。

### 1.2 为什么能够用于异常检测？

你的模型在训练时只使用正常的通信 KPI 数据。

因此，模型主要学习的是正常数据的变化规律。当遇到不符合已学规律的数据时，模型可能无法很好地恢复这些数据，产生较大的重构误差。

![正常数据与异常数据的重构效果](assets/reconstruction.svg)

原理示意，并非实际实验曲线。正常数据也可能被错误重构，异常数据也可能被很好地重构。

这就是利用 Autoencoder 进行异常检测的基本思想。

不过，你的项目并不是最普通的 Autoencoder，而是一个**遮挡式重构自编码器（Masked Autoencoder）**。稍后会重点解释这个特殊设计。

---

## 二、从基础开始理解 CNN

### 2.1 什么是卷积？

CNN 是 Convolutional Neural Network（卷积神经网络）。

普通全连接层通常将所有输入同时用于计算，而卷积层使用一个较小的卷积核，在数据上不断移动，提取局部特征。

在你的项目中，输入是一维时间序列，所以使用的是 `Conv1d`，即一维卷积。

假设我们用一个长度为3的卷积核处理标准化后的 KPI 序列。

#### 交互演示：一维卷积

输入时间序列：`[0.2, 0.4, 0.6, 0.8, 0.1, -0.3, -0.5]`；卷积核：`[-1, 0, 1]`。

![一维卷积](assets/convolution.svg)

初始位置 1/5：

$$
(0.2)\times(-1)+(0.4)\times0+(0.6)\times1=0.4
$$

在独立 HTML 中可以向左移动或向右移动卷积核，观察每个位置的计算结果。

为方便理解，使用长度3的固定卷积核。实际项目使用长度5、通过训练自动学习的卷积核，并包含偏置。

上面的卷积核 `[-1, 0, 1]` 实际上可以提取局部变化趋势。

在真正的神经网络中，不需要我们手动设计卷积核的数值，而是通过训练和反向传播自动学习这些参数。

对于通信 KPI 数据，卷积核可能学到上升趋势、下降趋势、局部波动、周期性变化等特征。

### 2.2 什么是 Channel？

Channel（通道）可以理解为一种数据或一种特征的维度。

在你的项目中：

```python
nn.Conv1d(1, 8, 5, padding=2)
```

| 参数 | 数值 | 含义 |
|---|---:|---|
| `in_channels` | 1 | 输入有1个通道，即 KPI A |
| `out_channels` | 8 | 输出8种特征 |
| `kernel_size` | 5 | 每次观察5个连续位置 |
| `padding` | 2 | 左右分别补2个位置 |
| `stride` | 默认1 | 卷积核每次移动1个位置 |

![Conv1d通道示意](assets/channels.svg)

输入只有一种 KPI 数据，但模型可以从中提取8种不同的特征，因此输出有8个通道。

这些特征的具体含义由训练决定，并不是人为指定某个通道代表趋势、另一个通道代表波动。

### 2.3 什么是 Padding 和 Stride？

Padding 是在输入序列两侧填充数据，通常填0；Stride 是卷积核每次移动的距离。

#### Conv1d 输出长度计算器

默认输入长度96，卷积核大小5，Padding（单侧）2，Stride 1。

$$
L_{out}=\left\lfloor\frac{96+2\times2-5}{1}\right\rfloor+1=96
$$

独立 HTML 提供输入长度（12–120，步长4）、卷积核大小（3、5、7）、Padding（0–4）、Stride（1、2、3）和恢复项目参数按钮。

公式假设 dilation=1，与项目中的普通卷积设置一致。

你只需要记住：项目使用 `kernel_size=5, padding=2, stride=1`，因此卷积前后时间序列长度保持不变。

### 2.4 什么是 ReLU？

真实模型中大量使用：

```python
nn.ReLU()
```

它是一种激活函数：

$$
ReLU(x)=\max(0,x)
$$

![ReLU函数图像](assets/relu.svg)

例如 `[-2, -1, 0, 1, 2]` 经过 ReLU 后得到 `[0, 0, 0, 1, 2]`。

它的主要作用是引入非线性，使神经网络能够学习更复杂的数据关系。

ReLU 不改变张量形状。

### 2.5 什么是 Pooling？

你的项目采用：

```python
nn.AvgPool1d(2)
```

AvgPool1d（平均池化）将相邻的若干数值取平均，用于降低时间序列的长度。

![平均池化示意](assets/pooling.svg)

每两个相邻数值计算一次平均值，默认步长也是2，因此长度从8变成4。

所以你的模型经过：

```python
nn.AvgPool1d(2)
```

张量形状从 `[B,8,96]` 变为 `[B,8,48]`。

注意 Pooling 在这里改变的是时间维度，不是通道数量。

---

## 三、正式阅读你的 Autoencoder 源码

打开：[registry.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/registry.py)。

真实模型定义如下：

```python
class Autoencoder(nn.Module):
    def __init__(self, window: int):
        super().__init__()
        n = window // 4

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

        self.decoder = nn.Sequential(
            nn.Linear(12, n * 4),
            nn.Unflatten(1, (4, n)),
            nn.ConvTranspose1d(4, 8, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(8, 1, 4, stride=2, padding=1),
        )

        mask = torch.ones(1, 1, window)
        mask[:, :, -8:] = 0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x * self.mask))
```

下面逐步理解。

### 3.1 Python 与 PyTorch 基础

| 代码 | 含义 |
|---|---|
| `nn.Module` | PyTorch 所有神经网络模块的基础类 |
| `class Autoencoder(nn.Module)` | 自定义模型继承 PyTorch 模型基类 |
| `super().__init__()` | 初始化父类，使 PyTorch 能够管理模型参数和子模块 |
| `nn.Sequential()` | 按照定义顺序依次执行内部网络层 |
| `forward()` | 定义输入数据如何经过神经网络 |
| `net(x)` | 调用模型，通常由 PyTorch 进一步调用 `forward(x)` |

例如：

```python
net = Autoencoder(window=96)
```

这一步创建神经网络对象，但还没有完成训练。

```python
x = torch.randn(32, 1, 96)
out = net(x)
```

这里 `x` 是32个窗口组成的张量，`out` 是模型对32个窗口的重构结果，形状也是 `[32,1,96]`。

### 3.2 Encoder 完整数据流

![编码器逐层张量变化](assets/encoder.svg)

| 网络层 | Shape |
|---|---|
| 原始输入 | `[B, 1, 96]` |
| Conv1d + ReLU | `[B, 8, 96]` |
| AvgPool1d | `[B, 8, 48]` |
| Conv1d + ReLU | `[B, 4, 48]` |
| AvgPool1d | `[B, 4, 24]` |
| Flatten | `[B, 96]` |
| Linear + Tanh | `[B, 12]` |

每个窗口的96个原始数值最终压缩为12维潜在表示，中间卷积层会先扩展特征数量。

这里有两个新的 API。

`nn.Flatten()`：将后面的维度展平。

```python
[B, 4, 24] → [B, 96]
```

`nn.Linear(96, 12)`：全连接层，将96维特征转换为12维特征。

$$
z=Wx+b
$$

其中权重矩阵 $W$ 的形状为 `[12,96]`，输出为12维。

最后使用 `nn.Tanh()`，将输出限制在 -1 到1之间（有限输入时严格处于两者之间），不改变张量形状。

这12个数字就是 Latent Representation，即模型学习到的压缩特征。

### 3.3 Decoder 完整数据流

编码器已经将一个窗口压缩成12个数字，解码器需要将其恢复成96个时间点。

| 网络层 | 输入 Shape | 输出 Shape |
|---|---|---|
| `Linear(12,96)` | `[B,12]` | `[B,96]` |
| `Unflatten(1,(4,24))` | `[B,96]` | `[B,4,24]` |
| `ConvTranspose1d(4,8,4,...)` | `[B,4,24]` | `[B,8,48]` |
| `ReLU()` | `[B,8,48]` | `[B,8,48]` |
| `ConvTranspose1d(8,1,4,...)` | `[B,8,48]` | `[B,1,96]` |

其中 `Unflatten()` 是 Flatten 的形状恢复操作。

```python
nn.Unflatten(1, (4, 24))
```

表示将索引为1的维度，即96维特征，拆分成 `[4,24]`。

### 3.4 什么是 ConvTranspose1d？

ConvTranspose1d（转置卷积）是一种具有可学习参数的运算，常用于扩大特征序列的空间或时间长度。

![转置卷积长度扩大示意](assets/transpose.svg)

在项目中的参数：

```python
nn.ConvTranspose1d(4, 8, 4, stride=2, padding=1)
```

其输出长度公式为（默认 dilation=1、output_padding=0）：

$$
L_{out}=(L_{in}-1)\times stride-2\times padding+kernel
$$

代入：

$$
(24-1)\times2-2\times1+4=48
$$

因此，两次转置卷积将长度从24恢复到48，再恢复到96。

注意：转置卷积并不是普通卷积的精确逆运算，无法保证恢复被丢弃的信息。它需要通过训练学习如何重构。

---

## 四、项目最重要的算法设计：Mask 遮挡机制

**这是本节课需要重点掌握的算法亮点。**

普通 Autoencoder 存在一个潜在问题：如果模型学习到了近似复制输入的能力，那么即便输入包含异常数据，也可能被很好地重构。

这会导致异常检测失败。

你的项目采用了一种解决思路：遮挡输入窗口的最后8个时间点，让模型根据前面的历史信息尝试恢复被遮挡的数据。

真实源码：

```python
mask = torch.ones(1, 1, window)
mask[:, :, -8:] = 0
self.register_buffer("mask", mask)
```

### 4.1 Mask 是如何工作的？

![项目真实 Mask 机制](assets/mask.svg)

启用最后8个时间点遮挡：模型无法直接读取最后8个原始数值，需要根据未遮挡部分重构这些数值。

关闭遮挡后，模型可以直接读取完整窗口。这是用于对照理解的假设，并非项目默认行为。可在独立 HTML 中切换启用状态。

EON 每隔15分钟记录一次 KPI，最后8个观测点对应两小时的采样数量。

模型利用前88个时间点的输入，学习恢复完整窗口，尤其是被遮挡的末尾部分。

### 4.2 什么是广播机制 Broadcasting？

Mask 的形状是：

```python
mask.shape  # [1, 1, 96]
```

而实际输入可能是：

```python
x.shape     # [32, 1, 96]
```

执行：

```python
x * self.mask
```

PyTorch 会自动沿 Batch 维度广播 Mask，将相同的遮挡规则应用到32个窗口。

| 张量 | Shape |
|---|---|
| 输入 | `[32,1,96]` |
| Mask | `[1,1,96]` |
| 相乘结果 | `[32,1,96]` |

不需要手动创建32份 Mask。

### 4.3 什么是 register_buffer？

为什么不直接写：

```python
self.mask = mask
```

而使用：

```python
self.register_buffer("mask", mask)
```

因为神经网络中存在两类需要管理的张量。

| 类型 | Parameter | Buffer |
|---|---|---|
| 典型对象 | 卷积核权重、偏置 | Mask、BatchNorm运行统计量 |
| 是否通常参与梯度更新 | 是 | 否 |
| 是否属于模型状态 | 是 | 是 |
| 是否可以随模型迁移设备 | 是 | 是 |
| 是否默认保存在 `state_dict()` | 是 | 持久化 Buffer 是 |

你的 Mask 是固定规则，不需要通过训练学习，因此使用 Buffer。

这样设计具有三个好处：能够跟随模型迁移设备、随模型权重一起保存，并且不会被优化器更新。

这也为后面的模型导出、Checkpoint 检查、缓存状态检测提供了基础。

### 4.4 模型最终如何执行？

整个模型的前向传播实际上只有一行核心逻辑：

```python
def forward(self, x):
    return self.decoder(self.encoder(x * self.mask))
```

```mermaid
flowchart TD
 A["原始窗口 x：B × 1 × 96"] --> B["乘以 Mask：B × 1 × 96，最后8点置零"]
 B --> C["Encoder：提取特征、压缩至 B × 12"]
 C --> D["Decoder：恢复至 B × 1 × 96"]
 D --> E[输出 reconstruction：完整窗口的重构结果]
```

一个非常重要的问题：**模型能够看到未来的信息吗？**

不能。每个窗口都截至当前待检测时间点，模型前向传播时还会遮挡最后8个点。它既没有使用当前点之后的数据，也没有直接使用最后8个观测值进行重构。

但是在计算异常评分时，需要使用已经观测到的当前真实 KPI 值，与模型重构值进行比较。

因此，这是异常检测，而不是在当前数据尚未出现时就完成未来异常预测。

---

## 五、模型是如何训练的？

打开：[training.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/training.py)。

### 5.1 训练配置

来自实际的 `configs/eon.yaml`：

```yaml
training:
  kpi: A
  window: 96
  seed: 791136
  epochs: 24
  batch: 64
  lr: 0.003
  quantile: 0.98
```

| 参数 | 含义 |
|---|---|
| `window` | 窗口长度96 |
| `seed` | 随机种子 |
| `epochs` | 完整训练数据学习24轮 |
| `batch` | 每批最多64个窗口 |
| `lr` | 学习率0.003 |
| `quantile` | 使用校准误差的98%分位数确定阈值 |

### 5.2 准备训练数据

真实源码：

```python
fit, cal, _ = eon.split(eon.load())
k = t["kpi"]
params = eon.scaler(fit, k)

x, c = [
    torch.from_numpy(
        eon.windows(frame[k].to_numpy(), dict(training=t, **params))
    )
    for frame in (fit, cal)
]
```

结合上一节课，应该能够读懂这段代码。

| 变量 | 数据 | Shape |
|---|---|---|
| `fit` | 训练集 | `[2016,21]` |
| `cal` | 校准集 | `[672,21]` |
| `params` | 训练集均值、标准差 | Python dict |
| `x` | 训练窗口 | `[1921,1,96]` |
| `c` | 校准窗口 | `[577,1,96]` |

这里的 `torch.from_numpy()` 是将 NumPy 数组转换为 PyTorch Tensor 的 API，在兼容情况下二者共享底层内存。

训练阶段没有使用四月份测试集。

### 5.3 训练循环

这是项目中的实际代码：

```python
net = Autoencoder(t["window"])
opt = torch.optim.Adam(net.parameters(), lr=t["lr"])

for epoch in range(t["epochs"]):
    total = 0.0

    for batch in x[torch.randperm(len(x))].split(t["batch"]):
        opt.zero_grad()

        err = (net(batch) - batch).square()
        loss = err.mean() + err[:, :, -8:].mean()

        loss.backward()
        opt.step()
        total += loss.item() * len(batch)
```

先理解各个 API：

| API | 作用 |
|---|---|
| `net.parameters()` | 获取模型的可学习参数 |
| `torch.optim.Adam()` | 创建 Adam 优化器 |
| `torch.randperm(len(x))` | 生成随机排列的训练窗口索引 |
| `.split(64)` | 将训练窗口切成多个 Batch |
| `opt.zero_grad()` | 清空上一轮梯度 |
| `net(batch)` | 前向传播 |
| `loss.backward()` | 反向传播，计算梯度 |
| `opt.step()` | 根据梯度更新模型参数 |
| `loss.item()` | 将单元素 Tensor 转换为 Python 数值 |

这里虽然打乱了训练窗口的顺序，但每个窗口内部的96个时间点仍然保持时间顺序，而且训练、校准、测试划分没有被打乱。

### 5.4 什么是损失函数？为什么有两个 MSE？

你的项目最值得关注的是这两行：

```python
err = (net(batch) - batch).square()
loss = err.mean() + err[:, :, -8:].mean()
```

假设：

```python
batch.shape       # [64,1,96]
net(batch).shape  # [64,1,96]
err.shape         # [64,1,96]
```

`err` 保存了每个时间点的平方重构误差。

MSE（Mean Squared Error，均方误差）的数学表达式：

$$
MSE=\frac{1}{N}\sum_{i=1}^{N}(x_i-\hat{x}_i)^2
$$

但是你的项目额外增加了一个损失项：

$$
Loss=MSE_{\text{全部96点}}+MSE_{\text{末尾8点}}
$$

![损失函数的设计](assets/loss.svg)

为什么这样设计？

因为最终异常检测主要依赖窗口最后一个时间点的重构结果。

如果只计算96个时间点的平均误差，那么最后8个点的误差可能被前面88个点稀释。

增加第二项后，训练会更加关注末尾部分。

在其他条件相同的情况下，末尾每个时间点在该损失中的直接权重，是前88个点中单个时间点的13倍：

$$
\frac{1/96+1/8}{1/96}=13
$$

这是由现有损失函数可以直接推导出的结果，不是额外的实验发现。它的实际效果是否优于普通 MSE，还需要消融实验验证。

---

## 六、模型是如何确定异常阈值的？

训练结束后，我们已经获得了神经网络，但还不知道误差多大才算异常。

这就是校准集存在的意义。

### 6.1 什么是异常评分 Anomaly Score？

真实源码，来自 `eon.py`：

```python
def scores(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    return np.square(x[:, 0, -1] - out[:, 0, -1])
```

注意这里不是对完整窗口计算平均误差，而是只计算**最后一个时间点的平方重构误差**。

```python
x[:, 0, -1]
```

分别表示：

- `:`：所有窗口。
- `0`：第一个 KPI 通道。
- `-1`：最后一个时间点。

因此：

```python
x.shape       # (2785,1,96)
out.shape     # (2785,1,96)

score.shape   # (2785,)
```

每个窗口最终产生一个异常评分。

### 6.2 什么是 Quantile 分位数？

项目在正常校准数据上计算577个异常评分，然后选择它们的98%分位数作为阈值。

真实源码：

```python
with torch.inference_mode():
    scores = eon.scores(c.numpy(), net.eval()(c).numpy())

params["threshold"] = float(np.quantile(scores, t["quantile"]))
```

`np.quantile(scores, 0.98)` 表示计算评分的98%分位数。直观上，大约98%的校准评分位于该阈值以下或等于该阈值。

![P98分位数](assets/quantile.svg)

分位数原理示意图，不是实际校准误差分布。

根据仓库实验记录，实际获得的阈值约为：

$$
Threshold=1.42810035
$$

为什么使用正常数据的98%分位数？

因为项目希望将异常定义为明显超出正常重构误差范围的数据。这是一种基于校准数据的经验阈值设置方法。

但它不保证未来测试集的误报率一定是2%。

### 6.3 模型最终如何判断异常？

真实源码来自 `tasks.py`：

```python
def postprocess(self, x: TensorDict, out: TensorDict) -> tuple:
    score = eon.scores(x["kpi"], out["reconstruction"])
    return score, score > self.meta["threshold"]
```

#### 交互演示：异常判定

使用项目实际阈值，输入数值为教学模拟的标准化 KPI。

默认当前真实值2.50，模型重构值0.80：

$$
Score=(2.50-0.80)^2=2.8900
$$

冻结阈值1.4281，异常评分2.8900，判定为异常（True）。独立 HTML 中可以调整两个值（-4 至 4，步长0.1），观察正常和异常区域。

![异常判定数轴](assets/threshold.svg)

项目采用严格大于阈值的规则，评分恰好等于阈值时判为正常。

到这里，你已经理解了整个模型从输入到最终异常判定的完整过程。

---

## 七、模型准确性：Precision、Recall、F1、AP

**这部分对于爱立信岗位非常重要。** 因为测试工程师不能只知道模型如何运行，还必须知道如何评价模型的输出。

### 7.1 什么是混淆矩阵？

你的项目实际测试了2785个时间点，其中33个是真实异常。

![项目实际异常检测结果](assets/confusion.svg)

来源：仓库 experimental_results.md，KPI A，固定测试数据和阈值。

| 名称 | 含义 |
|---|---|
| TP | 真实异常，模型成功发现 |
| FP | 真实正常，模型错误报警 |
| FN | 真实异常，模型没有发现 |
| TN | 真实正常，模型正确判断 |

### 7.2 Precision 精确率

模型发出的所有报警中，有多少是真的异常？

$$
Precision=\frac{TP}{TP+FP}
$$

$$
=\frac{25}{25+59}=29.76\%
$$

也就是说，模型报警84次，但只有25次是真实异常，误报比较严重。

### 7.3 Recall 召回率

全部真实异常中，模型成功找出了多少？

$$
Recall=\frac{TP}{TP+FN}
$$

$$
=\frac{25}{25+8}=75.76\%
$$

33个异常时间点中，成功检测25个，漏掉8个。

### 7.4 F1 Score

F1 用来综合衡量 Precision 和 Recall。

$$
F1=\frac{2PR}{P+R}
$$

项目结果：

$$
F1=0.42735
$$

#### 交互理解：模型评价指标

默认正确检出的异常 TP=25/33，误报数量 FP=59。Precision=29.76%，Recall=75.76%，F1=0.4274，Accuracy=97.59%。

固定真实异常数量与测试规模，模拟不同的检出和误报结果。独立 HTML 可调整 TP（0–33）和 FP（0–150），并恢复项目实际结果。

现在试着将正确检出数量和误报数量都调为0。

你会发现，模型的 Accuracy（整体分类准确率）仍然高达98.82%，但 Recall 和 F1 都是0。

原因是整个数据集绝大部分都是正常数据。

**这就是为什么异常检测不能单纯使用 Accuracy 衡量模型性能。**

### 7.5 AP 和 FPR 是什么？

| 指标 | 含义 | 项目结果 |
|---|---|---:|
| Precision | 报警中真正异常的比例 | 29.76% |
| Recall | 真实异常被检出的比例 | 75.76% |
| F1 | 综合精确率与召回率 | 0.42735 |
| AP | 不同阈值下的精确率与召回率综合排序表现 | 0.48203 |
| FPR | 正常数据被误报为异常的比例 | 2.14% |

其中 AP（Average Precision，平均精确率）与固定阈值下的 F1 不同，它通过不同评分阈值对应的 Precision 和 Recall 来评价模型对异常样本的排序能力。

FPR（False Positive Rate，假阳性率）的计算公式：

$$
FPR=\frac{FP}{FP+TN}=\frac{59}{59+2693}
$$

对应真实源码：

```python
def metrics(y, score, threshold):
    p = score > threshold
    return dict(
        n=len(y),
        positives=int(y.sum()),
        precision=float(precision_score(y, p, zero_division=0)),
        recall=float(recall_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        ap=float(average_precision_score(y, score)),
        fpr=float(p[y == 0].mean()),
    )
```

以上 `precision_score`、`recall_score`、`f1_score`、`average_precision_score` 都来自 `sklearn.metrics`。

`zero_division=0` 表示遇到指标分母为0的情况时，返回0。

注意 AP 接收的是连续异常评分 `score`，而不是阈值处理后的二分类结果 `p`。

---

## 八、模型训练与模型推理有什么区别？

这个知识将直接用于下一模块的 ONNX 模型部署。

| 比较项 | Training 训练 | Inference 推理 |
|---|---|---|
| 目的 | 学习模型参数 | 使用已经学习的参数 |
| 前向传播 | 有 | 有 |
| 反向传播 | 有 | 通常没有 |
| 更新模型权重 | 是 | 否 |
| 优化器 | 需要 | 通常不需要 |
| 梯度追踪 | 需要 | 通常关闭 |
| 资源消耗 | 通常较大 | 通常较小 |

### 8.1 `net.eval()` 是什么？

```python
net.eval()
```

将模型及其子模块切换到评估模式。

对于 Dropout、BatchNorm 等网络层，训练模式和评估模式的行为存在区别。

你的当前 Autoencoder 不包含这两类网络层，但统一调用 `eval()` 是合理的推理工程实践。

注意，`eval()` 本身不会关闭梯度计算。

### 8.2 `torch.inference_mode()` 是什么？

```python
with torch.inference_mode():
    output = net(x)
```

这是 PyTorch 提供的上下文管理器，用于关闭梯度追踪以及部分自动微分相关开销。

因为模型推理只需要计算输出，不需要进行反向传播和更新参数。

你的项目在校准、PyTorchBackend 推理等环节都使用了这一机制。

面试中经常会问：

**`model.eval()` 和 `torch.inference_mode()` 有什么区别？**

前者改变模型中某些网络层的运行行为，后者关闭自动微分相关机制。两者解决不同的问题，正式推理时通常配合使用。

## 九、将所有内容串起来：完整算法 Pipeline

```mermaid
flowchart TD
 subgraph T[阶段一：训练]
  A[2016个正常时间点 → 标准化 → 1921个窗口] --> B[Mask → Encoder → Decoder → 双重 MSE]
  B --> C[更新模型权重，共24轮]
 end
 subgraph K[阶段二：校准]
  D[672个正常时间点 → 577个窗口] --> E[计算最后一个时间点的重构误差]
  E --> F[P98 → 冻结阈值 1.4281]
 end
 subgraph S[阶段三：测试]
  G[2880个测试时间点 → 2785个窗口] --> H[模型推理 → 异常评分 → 阈值判断]
  H --> I[与真实标签比较 → Precision / Recall / F1 / AP]
 end
 C --> D
 F --> G
```

这是模块一最重要的知识总结。

## 十、作为测试工程师，我们如何测试这个模型？

现在你已经知道模型内部如何工作，就可以开始思考应该如何设计测试。

| 测试需求 | 设计理由 |
|---|---|
| 输入必须是 float32 | 保证模型输入数据类型正确 |
| 输入时间维度必须为96 | 模型结构依赖固定窗口长度 |
| 输出形状必须与输入相同 | 自编码器需要恢复完整窗口 |
| 输出不能包含 NaN 或 Inf | 保证模型数值有效性 |
| 相同输入重复推理结果一致 | 验证当前确定性推理的稳定性 |
| Batch 变化不影响单个窗口的预测 | 验证批量推理正确性 |
| F1、Recall 达到规定下限 | 验证模型业务能力 |
| 输入存在噪声或缺失 | 验证模型鲁棒性 |
| ONNX 输出接近 PyTorch 输出 | 验证模型转换正确性 |
| 权重结构必须匹配网络 | 防止错误 Checkpoint 被加载 |

这些测试不是凭空想出来的，而是根据模型的结构、数据协议和业务目标制定的。

这正是爱立信 JD 所要求的：理解 AI 算法和模型，并基于测试需求建设 AI 测试平台。

## 十一、动手实践：观察模型每一层的输出

建议创建临时学习文件 `learn_model.py`，直接使用现有模型类，不修改正式项目。

```python
import torch
from ai_model_testbench.registry import Autoencoder

net = Autoencoder(window=96).eval()
x = torch.randn(2, 1, 96)

with torch.inference_mode():
    h = x * net.mask
    print("Mask后:", h.shape)

    for layer in net.encoder:
        h = layer(h)
        print(type(layer).__name__, h.shape)

    for layer in net.decoder:
        h = layer(h)
        print(type(layer).__name__, h.shape)

    print("最终输出:", h.shape)
```

这里的 `type(layer).__name__` 用于获取当前网络层的类名。

预期输出：

```text
Mask后:                 [2, 1, 96]
Conv1d                  [2, 8, 96]
ReLU                    [2, 8, 96]
AvgPool1d               [2, 8, 48]
Conv1d                  [2, 4, 48]
ReLU                    [2, 4, 48]
AvgPool1d               [2, 4, 24]
Flatten                 [2, 96]
Linear                  [2, 12]
Tanh                    [2, 12]
Linear                  [2, 96]
Unflatten               [2, 4, 24]
ConvTranspose1d         [2, 8, 48]
ReLU                    [2, 8, 48]
ConvTranspose1d         [2, 1, 96]
```

这个实验只用于学习模型结构，使用的是随机初始化权重和随机输入，不能用于评价实际异常检测能力。本轮未在你的本地环境执行该练习。

## 十二、面试问题与主动回忆

> [!question]- Q1：为什么选择 Autoencoder 进行异常检测？
> 因为异常样本通常较少，而正常历史数据相对容易获取。Autoencoder 可以仅利用正常数据学习规律，通过重构误差识别偏离正常模式的数据。它不保证所有异常都有较大误差，因此仍需要真实标签验证。

> [!question]- Q2：为什么采用 Conv1d，而不是普通全连接网络？
> 通信 KPI 是时间序列，Conv1d 能够利用局部时间关系，通过共享卷积核提取不同位置的特征。池化和瓶颈结构还可以压缩特征。

> [!question]- Q3：为什么要遮挡最后8个时间点？
> 为了减少模型直接复制当前异常输入的可能性，使其根据较早的历史信息恢复末尾数据，再比较当前真实值与重构值。

> [!question]- Q4：为什么损失函数包含两个 MSE？
> 完整窗口的 MSE 保证整体重构能力，末尾8个点的 MSE 强化模型对被遮挡部分的学习，因为异常判定最终依赖最后一个时间点。

> [!question]- Q5：为什么模型仅使用正常数据训练，却仍然需要标签？
> 训练阶段通过输入自身作为重构目标，不需要异常分类标签，但测试阶段必须使用真实标签，才能评价漏检、误报、Precision、Recall 和 F1。

> [!question]- Q6：为什么使用 P98 作为阈值？
> 它提供了一种基于正常校准数据重构误差分布的经验报警规则，避免在最终测试集上调参。但未来数据分布可能变化，P98 不能保证测试误报率恰好为2%。

> [!question]- Q7：为什么模型输出形状与输入完全相同？
> 因为任务是重构输入序列，而不是直接进行二分类。重构输出需要经过异常评分与阈值判断，才能得到最终异常标签。

> [!question]- Q8：为什么模型的 F1 不高，项目却通过了测试？
> 测试平台主要验证模型是否满足预先定义的质量要求。当前最低 F1 为0.2，最低 Recall 为0.15，模型满足项目设置的最低要求，但不代表满足实际生产要求。较高误报率本身就是值得报告的测试发现。

> [!question]- Q9：如何判断 Mask 设计真的有效？
> 需要进行消融实验：在相同数据划分、训练预算和评估条件下，比较普通 Autoencoder、遮挡式 Autoencoder，以及有无末尾额外损失项的模型表现。目前不能仅凭设计原理证明 Mask 必然带来性能提升。

> [!question]- Q10：eval() 和 inference_mode() 有什么区别？
> eval() 切换网络模块的评估行为，inference_mode() 关闭自动微分相关机制。两者职责不同，在正式推理时通常同时使用。

---

## 十三、本节课考前速记

| 知识点 | 必须掌握的内容 |
|---|---|
| Autoencoder | 压缩输入，再恢复输入 |
| Conv1d | 提取局部时间序列特征 |
| Channel | 不同输入或特征通道 |
| Padding | 控制卷积输出长度 |
| Pooling | 压缩时间维度 |
| Latent | 将窗口压缩为12维特征 |
| Decoder | 使用转置卷积恢复原始长度 |
| Mask | 遮挡最后8个时间点 |
| Loss | 全窗口 MSE + 末尾8点 MSE |
| Score | 最后一个点的重构误差平方 |
| Threshold | 正常校准数据的 P98 |
| Precision | 报警中有多少是真异常 |
| Recall | 真异常中有多少被发现 |
| F1 | 综合衡量 Precision 和 Recall |

## 模块一学习进度

- [x] 第1课：项目架构与完整 Pipeline
- [x] 第2课：EON 数据处理与数据质量
- [x] 第3课：CNN Autoencoder 与异常检测

课程讲解进度：3/15（20%），实际掌握程度仍需练习验收。

至此，模块一的基础知识已经讲解完成。

**下一节课进入模块二：模型部署与多后端推理架构。**

第4课将从零开始讲解什么是模型部署、Checkpoint、`state_dict`、ONNX、计算图、OpSet、动态 Batch、Model Registry 和 Manifest，以及为什么训练好的 PyTorch 模型需要进行格式转换。

从下一节开始，我们将逐渐从 AI 算法知识转向 AI 工程、模型部署和自动化测试平台开发，这些也是你当前最需要补齐的技术能力。
