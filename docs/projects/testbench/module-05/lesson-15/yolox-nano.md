---
title: 模块五 · 第15课：YOLOX-Nano 与视觉模型推理原理
label: YOLOX-Nano 与视觉模型推理原理
order: 1
---
# 模块五 · 第15课：YOLOX-Nano 与视觉模型推理原理

本节课已经实际读取 [AI Model TestBench](https://github.com/corefrank/AI-Model-TestBench?utm_source=chatgpt.com) 的 GitHub `main` 分支源码、模型配置及视觉实验记录。

本节课的核心目标是：**彻底理解一张图片如何经过 YOLOX-Nano，最终变成一组带有类别、坐标和置信度的检测框。**

| 优先级   | 学习内容                                       |
| ----- | ------------------------------------------ |
| P0 核心 | 图像预处理、模型输入输出、Stride、Grid、Decode、NMS、完整推理链路 |
| P1 补充 | CSPDarknet、PAFPN、深度可分离卷积、COCO 数据结构         |
| P2 暂缓 | YOLOX 模型训练、损失函数、SimOTA、其他 YOLO 版本          |

知识依赖：第15课视觉推理原理 → 第16课视觉模型自动化测试与平台扩展。

## 一、从 EON 异常检测到目标检测

你之前学习的 EON 模型是一个时间序列重构模型，而现在的 YOLOX-Nano 是一个目标检测模型（Object Detection Model）。

[Building an Image Classifier Web App with Gradio and TensorFlow | by Surya S S | Medium](https://images.openai.com/static-rsc-4/KojNKe1TpKWBvz3ic7vBwlBger2X7MC5pJMQwWPrlufJrMs7mWHnYPzUtitpxxsa-xFqcbkT9J_WJS00JtXGj5wCQ7ZcVCCu9wCS6rILQMcb5coBOD2AjgGm6A2LqHiJIxOt_7WypTJ7hhSGomPvy3x_g5Gboa6daUKJ7-83g1U?purpose=inline)

**Image Classification（图像分类）**

回答：图片中是什么？

输出：类别及概率。

[计算机视觉和机器视觉有什么区别？](https://images.openai.com/static-rsc-4/daqrDuMF5th-F0ZJZ9hjYEofIcVpt_LG7fs3wSn1jf_YkALMBFnv5h23oWBWYSWB--NupImv8i4J3yEQHDfSEczqz1texuHG0gB03Zzucg6lqvFCFsu7nvQemuUrq04xbXI1hNj9ELqYQZZVCy4EaglfSt7FZmdYRemo3NbWkX0?purpose=inline)

**Object Detection（目标检测）**

回答：有什么物体？分别在哪里？

输出：类别、检测框及置信度。

例如，对于目标检测，一张图片经过模型和后处理之后，可以得到：

```python
[
    {"class": "person", "bbox": [100, 50, 80, 200], "score": 0.92},
    {"class": "car", "bbox": [300, 80, 180, 100], "score": 0.87}]
```

这里的 `bbox` 是 Bounding Box（边界框）。

你的项目采用 COCO 格式，即 `[x, y, width, height]`，其中 `x, y` 是左上角坐标。

两种任务虽然业务不同，但是从平台视角看，高度相似：

|      | EON 异常检测    | YOLOX 目标检测      |
| ---- | ----------- | --------------- |
| 原始数据 | KPI 时间序列    | 图像              |
| 模型输入 | `[B,1,96]`  | `[1,3,416,416]` |
| 模型输出 | 重构序列        | 3549组候选预测       |
| 后处理  | 计算异常分数、阈值判决 | 坐标解码、置信度过滤、NMS  |
| 最终结果 | 正常或异常       | 检测框、类别、置信度      |

这正是你的 TestBench 平台能够复用推理后端的基础。

## 二、COCO 数据集与模型制品准备

源码：[scripts/prepare_vision.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/prepare_vision.py?utm_source=chatgpt.com)、[artifacts.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/artifacts.py?utm_source=chatgpt.com)

### 1. COCO 数据集

COCO（Common Objects in Context）是一个包含常见物体及其标注信息的视觉数据集。你的项目使用 COCO val2017 中按照 `image_id` 升序排列的前20张图像。

第一张图像的 ID 为 `139`，文件名为 `000000000139.jpg`。

[Building a Minimal Vision-Language Model from Scratch – Nipun Batra Blog](https://images.openai.com/static-rsc-4/jf3UiHxwAvN18AJ6CvV-p7cKcG0pZrovFWsxl0R602al2ex8zzgQCg4rJ0MnPG-soiS6niZDQ7KIIEtWRjvHXZuZs3FFXOziCBLUIXKeagp-gbv-LsMrk7GZsVMlzXqstxICIMXuS7az0Ds06D6Te33o-2kQqvbQjGIIUy7us58?purpose=inline)

[nipunbatra.github.io](https://nipunbatra.github.io/blog/posts/2025-12-24-minimal-vlm-from-scratch.html?utm_source=chatgpt.com)

COCO image 139 的检索示意，实际测试图像由仓库配置中的文件哈希校验确定。

COCO 的标注文件 `instances_val2017.json` 主要包含以下数据结构（简化示例）：

```python
{
    "images": [{"id": 139, "file_name": "000000000139.jpg", ...}],
    "annotations": [{"image_id": 139, "category_id": 1,
                     "bbox": [100, 50, 80, 200], ...}],
    "categories": [{"id": 1, "name": "person"}, ...]}
```

- `images`：图片及尺寸信息。
- `annotations`：人工标注的真实目标。
- `categories`：类别编号和名称。

人工标注又称 Ground Truth（真实标注），后续模型准确性测试需要用它与预测结果进行对比。

### 2. 模型制品准备

你的项目不是重新训练 YOLOX，而是下载并验证官方预训练权重，再导出 ONNX 模型。

`VisionRegistry.model()` 的真实源码：

```python
def model(self) -> Nano:
    state = torch.load(self.path("torch"), map_location="cpu",
                       weights_only=True)["model"]
    model = Nano()
    model.load_state_dict(state, strict=True)
    return model.eval()
```

执行过程：

1. 加载官方 `nano.pth` 权重。
2. 创建 `Nano()` 模型架构。
3. `load_state_dict()` 将预训练参数加载到模型中。
4. `strict=True` 要求权重参数名称等与模型匹配。
5. `eval()` 切换到推理模式。

随后 `VisionRegistry.export()` 将模型导出为 ONNX，实际配置为：

```python
torch.onnx.export(
    self.model(),
    torch.zeros(1, 3, 416, 416),
    str(target),
    input_names=["images"],
    output_names=["predictions"],
    dynamo=False,
    opset_version=17,
)
```

仓库中的 [manifest.json](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/vision/manifest.json?utm_source=chatgpt.com) 明确记录了输入输出契约：

| 张量名称          | Shape           | dtype   |
| ------------- | --------------- | ------- |
| `images`      | `[1,3,416,416]` | float32 |
| `predictions` | `[1,3549,85]`   | float32 |

当前视觉 ONNX 模型采用固定输入形状，Batch Size 为1，并没有配置动态 Batch。

## 三、图像预处理：如何得到 [1,3,416,416]

源码：[detection.py — ObjectDetectionTask](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/detection.py?utm_source=chatgpt.com)

### 1. OpenCV 读取图像

```python
im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
```

- `np.fromfile()`：读取 JPG 文件的原始二进制数据。
- `cv2.imdecode()`：将压缩的 JPG 数据解码成像素矩阵。
- `cv2.IMREAD_COLOR`：以三通道彩色图像读取。

例如，一张宽640、高480的图像，解码之后：

```python
im.shape  # (480, 640, 3)
im.dtype  # uint8
```

这就是 HWC（Height、Width、Channels，高、宽、通道）格式。

需要注意，OpenCV 默认使用 BGR 通道顺序，而不是 RGB。

### 2. 项目真实预处理代码

```python
def preprocess(self, raw: np.ndarray) -> dict:
    h, w = raw.shape[:2]
    self.ratio = 416 / max(h, w)
    resized = cv2.resize(
        raw, (int(w * self.ratio), int(h * self.ratio)),
        interpolation=cv2.INTER_LINEAR
    )
    chw = np.full((1, 3, 416, 416), 114, dtype=np.float32)
    chw[0, :, :resized.shape[0], :resized.shape[1]] = resized.transpose(2, 0, 1)
    return {"images": chw}
```

假设输入图像为 `[480,640,3]`。

首先计算缩放比例：

```python
h, w = 480, 640
ratio = 416 / 640  # 0.65
```

等比例缩放之后得到 `[312,416,3]`，但模型要求输入高宽均为416，因此剩余区域使用像素值114进行填充。

这种方法类似 Letterbox（保持宽高比的缩放与填充）。

你的项目将图像放置在左上角，**不是居中填充**。这一点直接影响后续检测框坐标还原。

接下来：

```python
resized.transpose(2, 0, 1)
```

将 HWC 转换为 CHW（Channels、Height、Width）。

transpose 只改变张量维度排列，并不会将 BGR 转换成 RGB。

完整的 Shape 变化：

| 操作          | Shape           |
| ----------- | --------------- |
| 原始图像        | `[480,640,3]`   |
| 等比例缩放       | `[312,416,3]`   |
| 转换为 CHW     | `[3,312,416]`   |
| 填充并放入 Batch | `[1,3,416,416]` |

最终返回：

```python
{"images": np.ndarray(...)}  # float32, shape=(1,3,416,416)
```

**一个非常重要的工程问题：** 你的项目没有进行 RGB 转换，也没有除以255归一化，而是保留 BGR 和 0～255 的像素范围。

这不是遗漏，而是当前模型所使用的预处理约定。不能因为其他视觉模型需要归一化，就擅自修改这里，否则可能破坏模型输入分布。

## 四、YOLOX-Nano 模型架构与 3549×85 的来源

这是本节课最重要的部分。

源码：[nano/**init**.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/nano/__init__.py?utm_source=chatgpt.com)、[darknet.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/nano/darknet.py?utm_source=chatgpt.com)、[yolo_pafpn.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/nano/yolo_pafpn.py?utm_source=chatgpt.com)

### 1. Backbone、Neck、Head

YOLOX-Nano 的架构可以理解为三个部分：

- **Backbone（骨干网络）**：负责特征提取，例如边缘、纹理、形状及高级语义。
- **Neck（特征融合网络）**：将不同分辨率的特征图融合。
- **Head（检测头）**：预测物体的位置、类别以及存在物体的可能性。

你的项目中的真实源码非常简洁：

```python
class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = YOLOPAFPN(0.33, 0.25, depthwise=True)
        self.head = NanoHead()        # 此处省略 BatchNorm 参数设置
    def forward(self, x):
        return self.head(self.backbone(x))
```

这里虽然成员变量命名为 `self.backbone`，但实际上 `YOLOPAFPN` 内部同时包含了 CSPDarknet 骨干网络和 PAFPN 特征融合网络。

其中：

- `0.33`：Depth Multiplier（深度系数）。
- `0.25`：Width Multiplier（宽度系数）。
- `depthwise=True`：使用深度可分离卷积降低计算成本。

这些设计使 Nano 模型更加轻量。

### 2. Stride 与 Feature Map

Stride（步幅）在这里表示特征图相对于原始模型输入图像的空间缩小倍数。

模型最终产生三个不同尺度的 Feature Map（特征图）：

| 特征图 | Stride | 预测位置 |
|---|---|---|
| **52×52** | 8 | 2704 |
| **26×26** | 16 | 676 |
| **13×13** | 32 | 169 |

| Stride | 特征图形状           | 预测位置数    |
| ------ | --------------- | -------- |
| 8      | `[1,64,52,52]`  | 2704     |
| 16     | `[1,128,26,26]` | 676      |
| 32     | `[1,256,13,13]` | 169      |
| 合计     |                 | **3549** |

计算过程：

$$
52^2+26^2+13^2=3549
$$

为什么需要三个尺度？

- 高分辨率特征图保留更多空间细节，有利于检测小目标。
- 低分辨率特征图包含更丰富的高级语义，有利于检测大目标。
- 中间尺度兼顾二者。

这些不是严格限定每个尺度只能检测某一种尺寸的目标，而是多尺度检测的总体设计。

### 3. 为什么每个位置有85个输出值？

每个预测位置的85维输出（示意非比例绘制）

$$
85=4+1+80
$$

| 字段                | 索引   | 含义         |
| ----------------- | ---- | ---------- |
| `tx,ty,tw,th`     | 0～3  | 尚未解码的边界框参数 |
| Objectness        | 4    | 物体存在分数     |
| Class Probability | 5～84 | 80个类别的预测概率 |

YOLOX 使用 Anchor-Free（无预设锚框）检测方式，每个网格位置产生一组候选预测。

### 4. NanoHead 真实源码解析

初始化时分别创建三个预测分支：

```python
for branch, classes in (("cls", 80), ("reg", 4), ("obj", 1)):
    setattr(
        self, branch + "_preds",
        nn.ModuleList(nn.Conv2d(64, classes, 1) for _ in range(3))
    )
```

`setattr()` 是 Python 内置函数，用于动态创建对象属性。执行之后，相当于创建了：

```python
self.cls_preds   # 3个分类预测层
self.reg_preds   # 3个坐标预测层
self.obj_preds   # 3个物体存在预测层
```

每个尺度都有一套自己的预测层。

实际前向传播：

```python
def forward(self, features):
    predictions = []
    for i, f in enumerate(features):
        stem = self.stems[i](f)
        loc = self.reg_convs[i](stem)
        cls = self.cls_convs[i](stem)
        outputs = (
            self.reg_preds[i](loc),
            self.obj_preds[i](loc).sigmoid(),
            self.cls_preds[i](cls).sigmoid(),
        )
        predictions.append(torch.cat(outputs, 1).flatten(2))
    return torch.cat(predictions, 2).transpose(1, 2)
```

以第一个尺度为例：

| 操作                      | 输出 Shape       |
| ----------------------- | -------------- |
| `reg_preds`             | `[1,4,52,52]`  |
| `obj_preds`             | `[1,1,52,52]`  |
| `cls_preds`             | `[1,80,52,52]` |
| `torch.cat(outputs, 1)` | `[1,85,52,52]` |
| `.flatten(2)`           | `[1,85,2704]`  |

最后将三个尺度的结果拼接：

```python
torch.cat(predictions, 2)  # [1,85,3549]
```

交换最后两个维度：

```python
.transpose(1, 2)           # [1,3549,85]
```

这就是整个模型输出张量的真实形成过程。

尤其要注意：**Objectness 与类别预测已经在模型内部执行 Sigmoid，但坐标参数尚未解码。**

## 五、后处理：Grid、Bounding Box Decode 与 NMS

源码仍然是 [detection.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/detection.py?utm_source=chatgpt.com)。

3549组候选预测，并不意味着图片里有3549个物体。必须经过过滤与解码，才能得到真正的检测结果。

### 1. Grid（网格）构建

`ObjectDetectionTask.__init__()` 中存在以下源码：

```python
cells = []
for stride in (8, 16, 32):
    n = 416 // stride
    y, x = np.indices((n, n))
    cells.append(np.stack([x.ravel(), y.ravel(),
                           np.full(n * n, stride)], axis=1))
self.cells = np.vstack(cells).astype(np.float32)
```

`np.indices((n,n))` 用于生成网格中每个位置的行列坐标。

例如：

```python
y, x = np.indices((2, 2))
# y = [[0,0], [1,1]]
# x = [[0,1], [0,1]]
```

`ravel()` 将二维矩阵展开为一维数组。

最终 `self.cells.shape` 为 `(3549,3)`，存储每个预测位置对应的 `[grid_x, grid_y, stride]`。

```python
self.cells[:4]
# [[0, 0, 8],
#  [1, 0, 8],
#  [2, 0, 8],
#  [3, 0, 8]]
```

它与模型输出的3549个预测位置一一对应。

### 2. 置信度计算与过滤

真实源码：

```python
a = out["predictions"][0]
cls = np.argmax(a[:, 5:], axis=1)
score = a[:, 4] * a[np.arange(len(a)), 5 + cls]
keep = score > self.policy["score"]
```

`a.shape` 为 `(3549,85)`。

- `a[:, 5:]`：所有候选位置的80维类别概率。
- `np.argmax(..., axis=1)`：找出每行概率最高的类别索引。
- `a[:,4]`：每个候选位置的 Objectness。
- `score`：每个候选位置的最终置信度。

假设某个网格位置：

```python
objectness = 0.9
class_probs = [0.8, 0.05, 0.02, ...]
```

最高类别概率是0.8，则：

$$
Confidence=0.9\times0.8=0.72
$$

你的 [yolox.yaml](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/yolox.yaml?utm_source=chatgpt.com) 使用：

```python
policy: {score: 0.1, nms: 0.45, atol: 0.001, rtol: 0.001, map_delta: 0.005}
```

因此置信度大于0.1的预测才会进入解码过程。

### 3. Bounding Box Decode（边界框解码）

这是最容易困惑的地方。

模型预测的四个数并不是原始图片中的 `x, y, width, height`，而是相对于对应网格的参数。

实际源码：

```python
offsets = a[keep, :4]
grid = self.cells[keep]
cls, score = cls[keep], score[keep]
scale = grid[:, 2:3] / self.ratio
wh = np.exp(offsets[:, 2:]) * scale
boxes = np.column_stack(
    ((offsets[:, :2] + grid[:, :2]) * scale - wh * 0.5, wh))
```

所对应的数学公式为：

$$
c_x=\frac{(t_x+g_x)s}{r},\quad c_y=\frac{(t_y+g_y)s}{r}
$$

$$
w=\frac{e^{t_w}s}{r},\quad h=\frac{e^{t_h}s}{r}
$$

其中：

- $g_x,g_y$：Grid 网格坐标。
- $s$：Stride。
- $r$：预处理时的缩放比例。
- $t_x,t_y,t_w,t_h$：模型预测的四个原始参数。

检测框的中心坐标最终转换为左上角坐标：

$$
x=c_x-\frac{w}{2},\quad y=c_y-\frac{h}{2}
$$

用一个教学示例说明。假设：

```python
grid = [10, 15, 8]                # x, y, stride
offsets = [0.5, 0.5, 0.6931, 1.0986]
ratio = 0.5
```

解码过程：

```python
scale = 8 / 0.5          # 16
cx = (10 + 0.5) * 16     # 168
cy = (15 + 0.5) * 16     # 248
w = exp(0.6931) * 16     # 约32
h = exp(1.0986) * 16     # 约48
bbox = [152, 224, 32, 48]
```

这段代码的本质就是把**网格坐标系中的预测参数，转换成原始图像像素坐标系中的检测框**。

由于项目采用左上角填充，因此通过除以 `ratio` 就可以还原坐标，不需要减去居中 Padding 的偏移量。

### 4. IoU 与 NMS

同一个物体可能被附近多个网格预测出来。假设模型对同一辆车生成了三个相互重叠的预测框，我们通常只想保留其中最可靠的一个。

IoU（Intersection over Union，交并比）衡量两个检测框的重叠程度。

**IoU = 0.00** · **IoU = 0.41** · **IoU = 0.85**

$$
IoU=\frac{Area(A\cap B)}{Area(A\cup B)}
$$

NMS（Non-Maximum Suppression，非极大值抑制）的基本流程：

1. 按照置信度从高到低选择候选框。
2. 保留最高置信度的候选框。
3. 删除与该框 IoU 超过阈值的其他候选框。
4. 重复处理剩余候选框。

NMS 前：三个重复检测框

NMS 后：保留最高置信度检测框

你的真实源码调用 OpenCV 完成 NMS：

```python
idx = cv2.dnn.NMSBoxes(
    boxes.tolist(), score.tolist(),
    self.policy["score"], self.policy["nms"])
idx = np.asarray(idx, dtype=int).ravel()
return boxes[idx], score[idx], cls[idx]
```

`NMSBoxes()` 返回的是被保留下来的检测框的索引，而不是检测框本身。

最终返回一个 Tuple：

```python
(
    boxes,  # [N,4]
    score,  # [N]
    cls     # [N]
)
```

这里有一个值得关注的工程细节：**当前项目执行的是 Class-Agnostic NMS（类别无关的非极大值抑制）**，因为所有类别的候选框被一起传入 `NMSBoxes()`，并没有根据类别分别执行 NMS。

另外，目前代码也没有将检测框裁剪至图像边界。两者都是后续可以研究和改进的方向，但不能未经实验就认定为错误。

## 六、完整真实调用链与测试示例

核心源码：

- [vision_tests/test_detection.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/vision_tests/test_detection.py?utm_source=chatgpt.com)
- [src/testbench_vision/detection.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/detection.py?utm_source=chatgpt.com)
- [src/ai_model_testbench/backends.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/backends.py?utm_source=chatgpt.com)

### 1. 从原始图像到最终预测结果

视觉测试的 `vision` Fixture 中存在以下真实代码：

```python
for i, img in task.images.items():
    x = task.preprocess(img)
    outs = {k: s.infer(x) for k, s in sessions.items()}
    errors.append(compare(outs["torch"], outs["ort"], cfg["policy"]))
    for k in sessions:
        predictions[k].extend(
            task.detections(i, task.postprocess(x, outs[k]))
        )
```

假设当前正在处理第一张图片：

```python
i = 139
img = np.ndarray(...)  # 原始图像，HWC格式
```

首先执行预处理：

```python
x = task.preprocess(img)
```

返回：

```python
x = {
    "images": np.ndarray(...)  # [1,3,416,416], float32
}
```

然后分别调用两个推理后端：

```python
outs = {k: s.infer(x) for k, s in sessions.items()}
```

展开之后相当于：

```python
outs = {
    "torch": sessions["torch"].infer(x),
    "ort": sessions["ort"].infer(x)}
```

实际返回结构：

```python
outs = {
    "torch": {"predictions": np.ndarray(...)},
    "ort": {"predictions": np.ndarray(...)}}
```

两个 `predictions` 的 Shape 都是 `[1,3549,85]`。

接下来比较两个后端的原始输出：

```python
errors.append(compare(outs["torch"], outs["ort"], cfg["policy"]))
```

注意，这里比较的是**尚未执行坐标解码和 NMS 的原始模型输出**。

最后，分别执行后处理：

```python
result = task.postprocess(x, outs["torch"])
```

假设检测出了两个物体，返回结果可能是：

```python
result = (
    np.array([[100, 50, 80, 200], [300, 80, 180, 100]]),  # boxes
    np.array([0.92, 0.87]),  # scores
    np.array([0, 2])         # classes
)
```

这里的数值是用于理解数据结构的教学示例，并非实验记录中的真实检测框。

### 2. 将检测结果转换为 COCO 格式

真实源码：

```python
def detections(self, image_id: int, result: tuple) -> list:
    return [
        dict(
            image_id=image_id,
            category_id=self.classes[int(label)],
            bbox=box.tolist(),
            score=float(p),
        )
        for box, p, label in zip(*result)
    ]
```

重点理解：

```python
zip(*result)
```

这里的 `*result` 将 Tuple 中的三个数组拆开，相当于：

```python
boxes, scores, classes = resultzip(boxes, scores, classes)
```

每次迭代同时获得一个检测框、置信度和类别索引。

最终转换为：

```python
[
    {
        "image_id": 139,
        "category_id": 1,
        "bbox": [100, 50, 80, 200],
        "score": 0.92
    },
    {
        "image_id": 139,
        "category_id": 3,
        "bbox": [300, 80, 180, 100],
        "score": 0.87
    }]
```

为什么不能直接使用模型预测的 `label` 作为 `category_id`？

因为 YOLOX 的80个类别索引是从0到79连续排列的，但 COCO 官方类别 ID 并不连续。

因此，初始化时需要建立映射：

```python
self.classes = sorted(self.gt.cats)
```

后处理时进行转换：

```python
category_id = self.classes[int(label)]
```

最后使用 `extend()` 将当前图像的所有预测结果加入列表，积累20张图像的完整检测结果。

### 3. 模型评估

所有图片推理完成后：

```python
for k in sessions:
    scores[k] = task.evaluate(task.ids, predictions[k])
```

`evaluate()` 内部调用 COCOeval：

```python
ev = COCOeval(self.gt, self.gt.loadRes(result), "bbox")
ev.params.imgIds = idsev.evaluate()
ev.accumulate()
ev.summarize()
```

| API                       | 作用               |
| ------------------------- | ---------------- |
| `self.gt.loadRes(result)` | 加载模型预测结果         |
| `COCOeval(...)`           | 创建真实标注与预测结果的评估对象 |
| `ev.params.imgIds = ids`  | 限定评估的图像范围        |
| `ev.evaluate()`           | 执行逐图像、逐类别的检测匹配   |
| `ev.accumulate()`         | 累积评估结果           |
| `ev.summarize()`          | 汇总准确率指标          |

Precision、Recall、AP、AP50 和 mAP 的详细原理将在第16课讲解。

### 4. 真实测试用例：`test_decode()`

这是一个非常值得掌握的测试用例，因为它体现了如何**脱离 AI 模型本身，独立验证视觉后处理算法**。

```python
def test_decode(vision):
    task, *_ = vision
    x = task.preprocess(np.zeros((208, 208, 3), dtype=np.uint8))
    out = np.zeros((1, 3549, 85), dtype=np.float32)
    boxes, _, _ = task.postprocess(x, {"predictions": out})
    assert not len(boxes)
    out[0, :2, 4:6] = 1
    out[0, 1, 0] = -1
    boxes, _, _ = task.postprocess(x, {"predictions": out})
    np.testing.assert_allclose(boxes, [[-2, -2, 4, 4]])
```

#### 第一次：验证置信度过滤

```python
out = np.zeros((1, 3549, 85), dtype=np.float32)
```

人工创建一个模型输出张量，所有预测值均为0。

因此：

```python
score = objectness * class_probability  # 0 * 0 = 0
```

所有候选位置都无法通过0.1的置信度阈值。

```python
assert not len(boxes)
```

验证最终没有检测框。

#### 第二次：验证坐标解码和 NMS

```python
out[0, :2, 4:6] = 1
out[0, 1, 0] = -1
```

第一行将前两个候选位置的 Objectness 和第一个类别的预测概率设置为1。

第二行将第二个候选位置的 `tx` 设置为-1。

| 参数                | 候选位置0 | 候选位置1 |
| ----------------- | ----- | ----- |
| Grid X            | 0     | 1     |
| Grid Y            | 0     | 0     |
| Stride            | 8     | 8     |
| `tx`              | 0     | -1    |
| `ty`              | 0     | 0     |
| `tw`              | 0     | 0     |
| `th`              | 0     | 0     |
| Objectness        | 1     | 1     |
| Class Probability | 1     | 1     |

由于输入图像为208×208：

```python
ratio = 416 / 208  # 2
scale = 8 / 2      # 4
```

两个候选框的中心坐标分别为：

```python
cx_0 = (0 + 0) * 4   # 0
cx_1 = (1 - 1) * 4   # 0
cy = 0
```

宽高为：

```python
w = np.exp(0) * 4  # 4
h = np.exp(0) * 4  # 4
```

因此两个候选位置最终都解码为相同的检测框：

```python
boxes = [
    [-2, -2, 4, 4],
    [-2, -2, 4, 4]]
```

两个框完全重叠，IoU 为1，超过 NMS 阈值0.45，因此只保留一个框。

```python
np.testing.assert_allclose(boxes, [[-2, -2, 4, 4]])
```

这个测试同时验证了四个功能：

- 置信度过滤。
- Grid 与 Stride 坐标解码。
- 原始图像坐标还原。
- NMS 重复框抑制。

**工程设计思想：通过构造具有确定性预期结果的人工张量，测试后处理算法，而不依赖神经网络实际预测结果。**

这一思想也适用于其他视觉模型、语音模型和时间序列模型的自动化测试。

## 七、视觉任务与 EON 任务的架构对比

完整调用链如下：

```text
原始图像
    ↓
ObjectDetectionTask.preprocess()
    ↓
命名张量 {"images": [1,3,416,416]}
    ↓
Backend.infer()
    ├── PyTorchBackend
    └── ONNXRuntimeBackend
    ↓
命名张量 {"predictions": [1,3549,85]}
    ↓
ObjectDetectionTask.postprocess()
    ├── Confidence Filter
    ├── Bounding Box Decode
    └── NMS
    ↓
ObjectDetectionTask.detections()
    ↓
ObjectDetectionTask.evaluate()
    ↓
COCO 评估指标
```

对比此前学习的 EON 任务：

| 模块            | EON           | YOLOX                    | 是否复用 |
| ------------- | ------------- | ------------------------ | ---- |
| 原始数据          | 时间序列          | 图像                       | 否    |
| Preprocess    | 标准化、滑动窗口      | Resize、Padding、Transpose | 各自实现 |
| Backend       | PyTorch / ORT | PyTorch / ORT            | 是    |
| Postprocess   | 重构误差与阈值判决     | Decode、NMS               | 各自实现 |
| Evaluate      | F1、AP、FPR     | mAP、AP50                 | 各自实现 |
| Benchmark     | 推理计时          | 推理计时                     | 是    |
| Pytest Engine | 测试编排          | 测试编排                     | 是    |
| Report        | 测试报告          | 测试报告                     | 是    |

这就是 Task、Backend、Test Engine 三层解耦的实际价值。

**新增模型时，主要开发任务特有的业务逻辑，而不需要重新开发整套测试平台。**

#### 当前实现的两个可扩展点

1. 当前 NMS 是 Class-Agnostic NMS（类别无关的非极大值抑制），可以进一步研究 Class-Aware NMS（类别感知的非极大值抑制）对模型结果的影响。
2. `ObjectDetectionTask` 使用 `self.ratio` 保存当前图片的缩放比例。它适用于当前串行、Batch 1 推理，但如果未来支持多线程并发推理，就需要将缩放比例作为每个请求的独立上下文传递，避免共享状态被覆盖。

## 八、面试问题与参考答案

**Q1：为什么 YOLOX-Nano 输出** `[1,3549,85]`**？**

输入图像为416×416，模型通过三个不同尺度的特征图进行预测，分别为52×52、26×26和13×13，共3549个候选位置。每个位置包含4个边界框回归参数、1个 Objectness 和80个类别概率，共85维。

**Q2：为什么模型输出不能直接作为检测结果？**

模型输出的边界框参数需要结合 Grid、Stride 和图像缩放比例进行解码，转换为原始图片中的像素坐标。同时还需要通过置信度过滤和 NMS 去除低质量预测及重复检测框。

**Q3：为什么要保持相同的预处理与后处理？**

为了保证不同推理后端具有可比性。如果 PyTorch 和 ONNX Runtime 使用不同的归一化、坐标解码或 NMS 策略，即使最终结果不同，也无法确定差异究竟来自模型推理还是任务处理逻辑。

**Q4：如何测试目标检测模型的后处理逻辑？**

可以通过构造具有明确预期结果的人工预测张量，独立验证坐标解码、置信度过滤和 NMS 等功能。这样可以将后处理算法的正确性与神经网络的预测准确性分开验证。

**Q5：项目是如何将视觉模型接入原有测试平台的？**

通过实现 `ObjectDetectionTask` 和 `VisionRegistry`，将视觉数据处理、模型制品管理、坐标解码和准确性评估封装在任务层，同时复用现有的推理后端、测试编排、性能评估和报告机制，验证了平台的跨任务扩展能力。

**本节课最重要的源码：**

| 优先级 | 文件                  | 必须掌握的内容                                       |
| --- | ------------------- | --------------------------------------------- |
| P0  | `detection.py`      | `preprocess()`、`postprocess()`、`detections()` |
| P0  | `nano/__init__.py`  | Head 如何产生3549×85的输出                           |
| P0  | `test_detection.py` | `test_decode()`                               |
| P1  | `artifacts.py`      | 模型加载与导出                                       |
| P1  | `yolo_pafpn.py`     | 多尺度特征融合                                       |
| P2  | `network_blocks.py` | CSP、Focus、SPP 等底层网络模块的具体实现                    |

以上仍基于本节课已读取的真实仓库源码，没有重新执行实验或修改代码。

**下一课：第16课《视觉模型测试与平台跨任务扩展》。** 重点学习14项视觉测试的实际实现、COCO 评估指标、跨后端一致性、鲁棒性测试，以及如何独立扩展视觉测试用例。
