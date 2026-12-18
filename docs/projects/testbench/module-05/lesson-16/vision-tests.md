---
title: 模块五 · 第16课：视觉模型测试与平台跨任务扩展
label: 视觉模型测试与平台跨任务扩展
order: 1
---
# 模块五 · 第16课：视觉模型测试与平台跨任务扩展

本节课已重新访问 [AI Model TestBench](https://github.com/corefrank/AI-Model-TestBench?utm_source=chatgpt.com)，读取视觉测试源码、`conftest.py`、Benchmark、准确率及回归实验记录。

**这是模块五中与爱立信 AI 测试平台开发岗位匹配度最高的一节课。**

| 优先级 | 学习内容                            |
| --- | ------------------------------- |
| P0  | 测试框架扩展、测试矩阵、视觉评估指标、跨后端一致性、鲁棒性测试 |
| P1  | 视觉性能分析、实验结果与测试局限                |
| P2  | COCOeval 内部源码、大规模视觉数据集评估        |

前置知识：第8～10课自动化测试平台、第11课 Benchmark、第15课视觉模型推理。

## 一、如何将视觉模型接入原有测试平台

假设你的平台最初只支持 EON 异常检测，现在公司要求新增目标检测模型。

如果平台设计不合理，你可能需要重新开发数据处理、模型加载、测试编排、性能分析和报告生成。

但你的项目采用了 Task、Backend、Test Engine 三层解耦设计，因此很多功能可以直接复用。

| 组件          | EON 原有实现      | 视觉扩展实现                   |
| ----------- | ------------- | ------------------------ |
| Registry    | `Registry`    | 新增 `VisionRegistry`      |
| Task        | EON 任务适配器     | 新增 `ObjectDetectionTask` |
| Backend     | PyTorch / ORT | 直接复用                     |
| Benchmark   | `measure()`   | 直接复用                     |
| 数值一致性       | `compare()`   | 直接复用                     |
| Test Engine | `conftest.py` | 新增视觉配置支持                 |
| 测试用例        | `tests/`      | 新增 `vision_tests/`       |
| 报告系统        | `report.py`   | 直接复用                     |

### 为什么 Backend 不需要重新实现？

回顾 [backends.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/backends.py?utm_source=chatgpt.com)：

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

Backend 根本不关心输入是时间序列还是图片，它只关心：

- 输入张量名称。
- 输入张量 Shape。
- 数据类型 dtype。
- 模型推理。
- 输出张量是否满足契约。

对于 EON，输入可能是 `[B,1,96]` 的时间序列；对于 YOLOX，则是：

```python
{
    "images": np.ndarray(...)  # [1,3,416,416]
}
```

Backend 会从对应 Registry 的 `metadata()` 获取输入输出规范。

这属于 Python 中的 Duck Typing（鸭子类型）：对象不一定需要继承相同的类，只要能够提供调用者要求的接口，就可以被使用。

例如，你的 `VisionRegistry` 没有继承原来的 `Registry`，但是实现了 Backend 所需要的 `metadata()`、`model()`、`path()`，并持有 `cfg` 属性。

**真正有价值的不是使用了多少设计模式，而是新增一个业务完全不同的 AI 模型时，核心推理引擎不需要重写。**

## 二、配置驱动的视觉测试矩阵

核心源码：[configs/yolox.yaml](https://github.com/corefrank/AI-Model-TestBench/blob/main/configs/yolox.yaml?utm_source=chatgpt.com)、[conftest.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/conftest.py?utm_source=chatgpt.com)。

真实 YAML 配置：

```yaml
task: detection
model: yolox-nano
version: 0.1.1rc0
device: cpu
dataset: COCO-val2017-first20
backends: [torch, ort]

benchmark: {warmup: 5, iterations: 30, repeats: 3, threads: [1]}

policy: {score: 0.1, nms: 0.45, atol: 0.001, rtol: 0.001, map_delta: 0.005}

perturbations: {blur: [7], brightness: [0.6], noise: [15], resolution: [0.5]}

seed: 791136
```

### 1. 根据任务类型加载配置

`pytest_configure()` 中的真实代码：

```python
raw = yaml.safe_load(path.read_text(encoding="utf8"))
if isinstance(raw, dict) and raw.get("task") == "detection":    # 此处检查模型、版本、设备、数据集及后端是否合法
    config.bench = raw
else:
    config.bench = load_config(path)
```

新增视觉任务后，测试引擎通过 `task` 字段区分目标检测与 EON 异常检测，并将配置保存在 `config.bench` 中。

需要注意，目前视觉配置仅允许指定的 YOLOX-Nano、COCO20、CPU 和两个后端，并非已经支持任意视觉模型的通用配置系统。

### 2. 动态生成测试用例

`pytest_generate_tests()` 中与视觉任务直接相关的代码：

```python
if "engine" in names:
    metafunc.parametrize("engine", c["backends"])
if "change" in names:
    cases = [(k, v) for k, levels in c["perturbations"].items()
             for v in levels]
    metafunc.parametrize("change", cases,
                         ids=[f"{k}-{v}" for k, v in cases])
if "pair" in names:
    metafunc.parametrize("pair", [("torch", "ort")],
                         ids=["torch-to-ort"])
```

`cases` 的真实生成结果：

```python
[
    ("blur", 7),
    ("brightness", 0.6),
    ("noise", 15),
    ("resolution", 0.5)]
```

当测试函数同时声明 `engine` 和 `change`：

```python
def test_robustness(vision, engine, change, cfg, record):
    ...
```

Pytest 自动生成两个后端与四种扰动的笛卡尔积，即8项测试。

### 3. 14项视觉测试是怎么来的？

| 测试类别             | 测试函数               | 参数组合      | 数量     |
| ---------------- | ------------------ | --------- | ------ |
| Smoke 冒烟测试       | `test_decode`      | 固定用例      | 1      |
| Accuracy 准确性测试   | `test_coco`        | 2个后端      | 2      |
| Parity 一致性测试     | `test_parity`      | 1组后端对比    | 1      |
| Robustness 鲁棒性测试 | `test_robustness`  | 2个后端×4种扰动 | 8      |
| Performance 性能测试 | `test_performance` | 2个后端      | 2      |
| 合计               |                    |           | **14** |

也就是说，**实际只编写了5个测试函数，却通过配置与参数化生成了14项测试用例。**

## 三、视觉测试 Fixture 与资源生命周期

源码：[vision_tests/test_detection.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/vision_tests/test_detection.py?utm_source=chatgpt.com)。

```python
@pytest.fixture(scope="session")
def vision(pytestconfig):
    cfg = pytestconfig.bench
    cv2.setNumThreads(1)
    task = ObjectDetectionTask(cfg)
    reg = VisionRegistry(cfg)
    with ExitStack() as stack:
        sessions = {
            k: stack.enter_context(backend(k, reg))
            for k in cfg["backends"]
        }
        scores = {}
        errors = []
        predictions = {k: [] for k in sessions}
        for i, img in task.images.items():
            x = task.preprocess(img)
            outs = {k: s.infer(x) for k, s in sessions.items()}
            errors.append(compare(outs["torch"], outs["ort"], cfg["policy"]))
            for k in sessions:
                predictions[k].extend(
```

> **粘贴稿说明**　这段 Fixture 代码在 `predictions[k].extend(` 处中断，后续语句未包含在原稿中。

这是整套视觉测试的资源初始化中心。

### 1. `ExitStack` 是什么？

```python
from contextlib import ExitStack
```

它是 Python 标准库提供的上下文管理工具，用于动态管理多个 Context Manager（上下文管理器）。

例如：

```python
with ExitStack() as stack:
    torch_session = stack.enter_context(backend("torch", reg))
    ort_session = stack.enter_context(backend("ort", reg))
```

近似等价于：

```python
with backend("torch", reg) as torch_session:
    with backend("ort", reg) as ort_session:
        ...
```

区别在于，`ExitStack` 可以通过循环动态创建数量不固定的上下文管理器，并在离开上下文时按逆序清理已经进入的资源。

因此：

```python
sessions = {
    k: stack.enter_context(backend(k, reg))
    for k in cfg["backends"]}
```

最终得到：

```python
sessions = {
    "torch": PyTorchBackend(...),
    "ort": ONNXRuntimeBackend(...)}
```

这两个 Backend 此时已经完成模型加载。

### 2. Fixture 最终返回什么？

```python
yield task, sessions, scores, errors
```

返回一个包含四个元素的 Tuple。

| 索引          | 对象         | 含义            |
| ----------- | ---------- | ------------- |
| `vision[0]` | `task`     | 视觉任务对象        |
| `vision[1]` | `sessions` | 两个已加载推理后端     |
| `vision[2]` | `scores`   | 两个后端的准确性指标    |
| `vision[3]` | `errors`   | 20张图像的数值一致性结果 |

例如：

```python
scores = {
    "torch": {"map": 0.371818, "ap50": 0.580028, ...},
    "ort":   {"map": 0.371818, "ap50": 0.580028, ...}}
```

由于使用 `scope="session"`，上述初始化阶段在一次正常的视觉测试会话中只执行一次。

```text
Pytest Session 开始
    ↓
加载20张图片
构建 Grid
加载 PyTorch 和 ORT 模型
完成干净图像推理和评估
    ↓
yield task, sessions, scores, errors
    ↓
多个视觉测试复用资源及评估结果
    ↓
Pytest Session 结束
    ↓
ExitStack 清理推理后端
```

注意，性能测试会为了测量模型加载及冷启动而主动重新创建后端，不属于上述共享会话的简单复用。

同时，目前视觉任务使用的是独立的 session Fixture，并没有直接接入之前 EON 任务的 `Pool` 资源池。

## 四、视觉模型准确性评估：Precision、Recall、AP 与 mAP

这是视觉模型测试最重要的基础知识。

### 1. Precision 与 Recall

假设一张图片中真实存在10个物体，模型预测出了8个检测框，其中6个预测正确。

那么：

- TP（True Positive，真正例）= 6。
- FP（False Positive，假正例）= 2。
- FN（False Negative，假负例）= 4。

$$
Precision=\frac{TP}{TP+FP}=\frac{6}{8}=75\%
$$

$$
Recall=\frac{TP}{TP+FN}=\frac{6}{10}=60\%
$$

与之前 EON 异常检测不同的是，目标检测中判断 TP 通常需要同时满足：

- 预测类别正确。
- 预测框与真实框的 IoU 达到指定阈值。
- 对应真实目标没有被其他预测框重复匹配。

### 2. AP（Average Precision，平均精度）

Precision 和 Recall 会随着 Confidence Threshold（置信度阈值）的变化而改变。

通常：

- 提高阈值：预测减少，可能提高 Precision，但降低 Recall。
- 降低阈值：预测增多，可能提高 Recall，但降低 Precision。

下面是一个示意性的 P-R 曲线。

AP 衡量一个类别在不同 Recall 水平下的整体检测表现。COCO 评估采用插值 Precision，并在101个 Recall 采样点上进行平均。

### 3. AP50 与 mAP

首先区分两个完全不同的阈值：

| 阈值                   | 作用            |
| -------------------- | ------------- |
| Confidence Threshold | 判断是否保留模型预测    |
| IoU Threshold        | 判断预测框与真实框是否匹配 |

AP50 表示在 IoU 阈值为0.50时，对各有效类别的 AP 进行平均。

COCO 通常所说的 mAP，则是在不同 IoU 阈值下进一步进行平均：

$$
mAP=\frac{AP_{50}+AP_{55}+\cdots+AP_{95}}{10}
$$

每个 $AP$ 又包含对有效类别的平均。

因此，目标检测模型不仅要识别出目标，还需要准确定位目标。

假设检测框与真实框的 IoU 为0.70：

- 在 IoU=0.50 时可以满足匹配条件。
- 在 IoU=0.75 时则不能满足匹配条件。

这也是为什么通常 AP50 会高于 COCO mAP，因为后者包含更严格的定位要求。

### 4. 项目的 COCOeval 真实实现

源码：[detection.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/testbench_vision/detection.py?utm_source=chatgpt.com)。

```python
ev = COCOeval(self.gt, self.gt.loadRes(result), "bbox")
ev.params.imgIds = idsev.evaluate()
ev.accumulate()
ev.summarize()
```

`ev.stats` 保存 COCO 的汇总评估指标。

项目直接提取：

```python
return dict(
    map=float(ev.stats[0]),
    ap50=float(ev.stats[1]),
    precision50=tp / max(tp + fp, 1),
    recall50=tp / positives,
    images=len(ids),
    gt=positives,
    detections=len(result),
)
```

其中 `precision50` 和 `recall50` 是项目根据 COCOeval 的匹配记录自行计算的在 IoU=0.5 下的汇总指标，而不是直接从 `ev.stats` 获得。

已核实的真实实验结果：

| 指标          | PyTorch  | ONNX Runtime |
| ----------- | -------- | ------------ |
| mAP         | 0.371818 | 0.371818     |
| AP50        | 0.580028 | 0.580028     |
| Precision50 | 0.557047 | 0.557047     |
| Recall50    | 0.584507 | 0.584507     |
| 图像数量        | 20       | 20           |
| 有效真实目标数     | 142      | 142          |
| 输出检测框数量     | 173      | 173          |

注意，计算 Precision 时，COCOeval 会考虑被忽略的目标和预测框，因此不能简单地将173直接作为 Precision 的分母。

对应的准确性测试：

```python
@pytest.mark.accuracy
def test_coco(vision, engine, record):
    result = vision[2][engine]
    record(**result)
    assert result["images"] == 20 and 0 < result["map"] <= 1
```

**当前测试的局限：** 这里只验证评估流程能够正确运行，结果处于有效范围，并没有设置正式的绝对精度门禁。因此不能说通过该测试就证明视觉模型准确率达到了生产要求。

## 五、跨后端一致性与鲁棒性测试

### 1. Parity Test（跨后端一致性测试）

你的项目从两个不同层面验证一致性：

- Tensor Level（张量层）：原始模型输出能否在浮点误差容许范围内保持一致。
- Business Level（业务层）：执行后处理后的最终 mAP 是否保持一致。

真实源码：

```python
@pytest.mark.parity
def test_parity(vision, pair, cfg, record):
    task, _, scores, errors = vision
    delta = abs(scores[pair[0]]["map"] - scores[pair[1]]["map"])
    record(ids=task.ids, errors=errors, delta=delta)
    assert all(row["allclose"] for row in errors)
    assert delta <= cfg["policy"]["map_delta"]
```

其中：

```python
pair = ("torch", "ort")
```

第一次断言来自之前学习的 `compare()`：

```python
np.allclose(b, a, rtol=0.001, atol=0.001)
```

两者允许的误差满足：

$$
|b-a|\leq atol+rtol\times |a|
$$

再次核对 [results.json](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/vision/results.json?utm_source=chatgpt.com) 中20张图片的全部对比结果：

| 指标                | 实验结果        |
| ----------------- | ----------- |
| 最大原始输出绝对误差        | 0.000208259 |
| 通过 `allclose` 的图像 | 20/20       |
| mAP 差值            | 0           |
| mAP 差值容许上限        | 0.005       |

为什么既需要比较原始张量，又需要比较 mAP？

因为即使原始浮点误差很小，也可能造成置信度跨过阈值，或者影响 NMS 对重叠框的选择。

反过来，mAP 相同也不意味着所有检测框和原始张量都完全一致。

因此两个层面的测试互相补充。

### 2. Robustness Test（鲁棒性测试）

现实环境中的摄像头输入经常不是高质量图片。

例如：

[Motorists braces for NCAP return | Daily Tribune](https://images.openai.com/static-rsc-4/Q67-PZJcr-KNVTkDUXe7PVplU7DN1CYbVktgDvq2YG7PPx8cA4iRn52uuWxluuIYy6UUGuhyf2UmNgexP6NIosz08OnIPAVm5zwto5C2UJmnrSe1kCdL1wXKdrEuB_izNKfFXytSbpgMEvVOKOwNAd7aNfsREJH_sEDBg32XxH0?purpose=inline)

**Blur（模糊）**

摄像头晃动、失焦。

[1080P WDR Network IP License Plate Capture Lpr Security Camera - Lpr Camera and Security Camera](https://images.openai.com/static-rsc-4/Pjxi3sZedbgndlqGCcvHbo8VIfVAEs_CZ1atHg-Y5LVpcwN5aS2Fa5o5OiewMtzyj6Y6Pl0q-nSA4LAZNwuUzXh9JpWhpNnzUsDd0plQzdKzc4ZjGfsn8s8gMJUfdSXOpERtKCpLbvLOknNK2xiKMQsMGZq6H3T7yvI4bKE0dVg?purpose=inline)

**Brightness（亮度变化）**

夜间、光照不足。

[Birds Sleep Outdoors - Please Demand Wildlife Friendly LED Streetlights Below 3000K | birdsarepeople.org](https://images.openai.com/static-rsc-4/Ps865pv-CWxpGKjIZ6vQxKyKsxFr41XyTIAj5WYdrTgeyCGAm2t6hPolxCBRPYk8IdDiDLxuXPD796s4DZK-KDSuSR9hrsNZXaH7lnVnD-yDRCzC4TMkfoWbY5-EmyGL98X7e5lA5y9Yy14VVIOwW5v3sGrzNceiY8DJ1ua_9rY?purpose=inline)

**Noise（噪声）**

传感器噪声及图像质量下降。

[Davao, Manila, Caloocan LGUs say they're addressing traffic woes - DWRS Commando Radio, Ti Kapipigsaan Nga Istasyon Ti Radyo Iti Intero Nga Ilocandia.](https://images.openai.com/static-rsc-4/qDaJRl98JkFajgBdVz_r7uIIsx344EITsXdRej7PQVgY9tS3erUan4yN-gF52E72DTDZG0fWXNYTITmNldCl9R6t3VtIF_R7Sa2D3AdoMjdpVgqrVknaPiAA5Kum1BFVsyddmWTmQMaouxjT8SfMSU3tGSesP10FRXdLP0DOq4Y?purpose=inline)

**Resolution（分辨率下降）**

低分辨率摄像头或图像压缩场景。

你的项目在 `ObjectDetectionTask.perturb()` 中实现了四种图像扰动：

```python
if kind == "noise":
    rng = np.random.default_rng(self.seed + image_id)
    return np.clip(
        img + rng.normal(0, amount, img.shape), 0, 255
    ).astype(np.uint8)
if kind == "blur":
    return cv2.GaussianBlur(img, (amount, amount), 0)
if kind == "brightness":
    return cv2.convertScaleAbs(img, alpha=amount)
if kind == "resolution":
    reduced = cv2.resize(img, None, fx=amount, fy=amount,
                         interpolation=cv2.INTER_AREA)
    return cv2.resize(reduced, img.shape[1::-1])
```

| 扰动参数             | 实际含义                |
| ---------------- | ------------------- |
| `blur=7`         | 使用7×7高斯卷积核进行模糊      |
| `brightness=0.6` | 像素亮度缩放至约60%         |
| `noise=15`       | 添加标准差为15的高斯噪声       |
| `resolution=0.5` | 图像宽高缩小至50%，随后恢复原始尺寸 |

分辨率扰动中为什么要重新恢复原始尺寸？

因为它模拟的是图像细节损失，而不是改变检测任务的标注坐标系。恢复尺寸之后，仍然能够使用原来的 COCO 标注进行评估。

噪声使用：

```python
rng = np.random.default_rng(self.seed + image_id)
```

这意味着每一张图片的随机噪声能够复现，并且 PyTorch 与 ORT 对同一张图片施加相同的噪声，避免对比不公平。

### 3. 真实测试与实验分析

测试核心代码：

```python
for i in task.ids:
    x = task.preprocess(task.perturb(i, *change))
    out = sessions[engine].infer(x)
    detections.extend(task.detections(i, task.postprocess(x, out)))
result = task.evaluate(task.ids, detections)
```

从 [accuracy.csv](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/vision/accuracy.csv?utm_source=chatgpt.com) 核实的结果：

| 条件               | mAP    | 相对干净图像的变化 |
| ---------------- | ------ | --------- |
| Clean 原始图像       | 0.3718 | —         |
| Blur 模糊          | 0.3312 | -4.06个百分点 |
| Resolution 分辨率下降 | 0.3430 | -2.89个百分点 |
| Noise 噪声         | 0.3580 | -1.39个百分点 |
| Brightness 亮度下降  | 0.3883 | +1.65个百分点 |

两个推理后端在上述实验中得到相同的评估指标。

为什么亮度降低后，mAP 反而提高了？

可能是部分图片中的过曝区域、背景干扰发生变化，也可能是20张图像的小样本波动。当前实验无法确定具体原因，更不能证明降低亮度能够普遍提高模型性能。

还有一个重要细节：鲁棒性测试最后的断言只有：

```python
assert 0 <= result["map"] <= 1
```

因此，它目前属于**鲁棒性测量与回归测试基础建设**，不是严格的鲁棒性质量门禁。它记录了性能退化程度，但没有规定退化超过多少必须判定失败。

这个区别在面试中非常重要。

## 六、视觉模型分阶段性能测试

你的视觉任务没有重新编写 Benchmark Engine，而是直接调用之前 EON 使用的 [benchmark.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/src/ai_model_testbench/benchmark.py?utm_source=chatgpt.com)。

```python
@pytest.mark.performance
def test_performance(vision, engine, cfg, record):
    task = vision[0]
    reg = VisionRegistry(cfg)
    b = cfg["benchmark"]
    runs = [
        measure(lambda: backend(engine, reg), task,
                task.images[task.ids[0]], b)
        for _ in range(b["repeats"])
    ]
    record(runs=runs, image_id=task.ids[0])
    assert all(r["batch"] == 1 and r["throughput"] > 0 for r in runs)
```

这里的 Lambda 表达式：

```python
lambda: backend(engine, reg)
```

相当于：

```python
def make_backend():
    return backend(engine, reg)
```

它把创建 Backend 的函数交给 `measure()`，由 Benchmark Engine 负责决定什么时候加载模型、关闭模型。

计时核心源码：

```python
a = clock()
x = task.preprocess(raw)
b = clock()
out = session.infer(x)
c = clock()
task.postprocess(x, out)
d = clock()
```

对应三个阶段：

```text
已解码的原始图像
    ↓ a
Resize + Padding + Transpose
    ↓ b
Backend.infer()
    ↓ c
Decode + Confidence Filter + NMS
    ↓ d
最终检测框
```

- Preprocessing：`b-a`。
- Core Inference：`c-b`，包含 Backend 的输入输出校验，而不是纯算子执行时间。
- Postprocessing：`d-c`。
- End-to-End：`d-a`。

已核实第1轮真实实验：

| 指标       | PyTorch   | ONNX Runtime |
| -------- | --------- | ------------ |
| 模型及会话加载  | 77.80 ms  | 41.34 ms     |
| 预处理 P95  | 0.90 ms   | 1.30 ms      |
| 核心推理 P95 | 39.52 ms  | 20.27 ms     |
| 后处理 P95  | 0.80 ms   | 0.82 ms      |
| 端到端 P95  | 41.03 ms  | 22.11 ms     |
| 吞吐量      | 26.30 张/秒 | 49.17 张/秒    |

端到端延迟降低：

$$
\frac{41.03-22.11}{41.03}\approx46.10\%
$$

三轮实验的 P95 分别为：

| 实验轮次 | PyTorch  | ONNX Runtime |
| ---- | -------- | ------------ |
| 第1轮  | 41.03 ms | 22.11 ms     |
| 第2轮  | 41.57 ms | 22.79 ms     |
| 第3轮  | 40.25 ms | 21.33 ms     |

可以发现，主要提速来自模型推理阶段，而不是图像预处理或后处理。

这就是分阶段 Profiling（性能剖析）的意义：**不仅知道系统变快了，还能确定速度提升发生在哪个阶段。**

但这里的数据有三个边界：

- 仅 CPU 单线程、Batch 1、FP32。
- 对已经解码的单张图片重复推理。
- 不包含真实摄像头采集、视频解码、数据传输和完整实时视频流处理。

所以49.17张/秒不能直接宣称为机器人端侧部署的实时 FPS。

## 七、独立扩展测试用例与面试准备

### 1. 实战练习：新增更强的噪声扰动测试

**题目：** 如果希望同时测试标准差15和30的高斯噪声，应该如何修改代码？

参考答案：不需要修改测试函数，仅修改 `configs/yolox.yaml`。

```yaml
perturbations:
  blur: [7]
  brightness: [0.6]
  noise: [15, 30]
  resolution: [0.5]
```

Pytest 会自动增加：

```text
test_robustness[torch-noise-30]
test_robustness[ort-noise-30]
```

因此视觉测试总数从14增加到16。

执行测试：

```bash
python -m pytest vision_tests --config configs/yolox.yaml --results reports/vision.json
```

只运行鲁棒性测试：

```bash
python -m pytest vision_tests --config configs/yolox.yaml -m robustness
```

这正是配置驱动测试平台的优势。

### 2. 如何验证新增视觉任务没有破坏原有 EON 任务？

这需要执行 Regression Testing（回归测试）。

视觉测试和 EON 测试分别使用独立配置：

```bash
python -m pytest vision_tests --config configs/yolox.yaml
python -m pytest tests --config configs/eon.yaml
```

目前 `conftest.py` 还会检查测试目录与任务配置是否匹配，防止有人使用 EON 配置运行视觉测试，或者反过来。

已核实的 EXP09 实验记录：

| 测试套件   | 通过数     | 失败数   |
| ------ | ------- | ----- |
| 原有 EON | 142     | 0     |
| 新增视觉   | 14      | 0     |
| 合计     | **156** | **0** |

来源：[视觉测试报告](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/vision/results.json?utm_source=chatgpt.com)、[EON 回归报告](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/vision/eon-regression.json?utm_source=chatgpt.com)。

这证明在已覆盖的142项 EON 测试范围内，视觉扩展没有引入回归问题。

### 3. 核心面试问题

**Q1：如何验证测试平台具有可扩展性？**

我选择了与原有时间序列异常检测业务不同的目标检测模型 YOLOX-Nano，新增视觉任务适配器和模型制品管理模块，并复用原有推理后端、Benchmark、Pytest 参数化机制和报告系统。新增14项视觉测试全部通过，同时原有142项 EON 回归测试全部通过。

**Q2：AI 模型测试与传统软件测试有什么不同？**

传统软件通常具有相对确定的预期输出，而 AI 模型具有统计性和浮点数值误差。因此除了功能测试，还需要准确性评估、数值一致性测试、鲁棒性测试、性能测试及模型回归测试。

**Q3：为什么不能只比较 PyTorch 和 ORT 的 mAP？**

因为聚合后的业务指标相同，不代表底层输出完全一致。原始输出误差可能被后处理掩盖，也可能在后续数据中触发阈值或 NMS 判决变化，因此需要同时验证张量层和业务层的一致性。

**Q4：如何客观评价当前视觉测试平台？**

当前项目已经验证了跨任务架构复用、模型后处理正确性、跨后端数值一致性、视觉准确性评估、图像扰动测试和分阶段性能分析。但数据规模只有20张图像，准确率和鲁棒性测试也尚未建立正式生产门禁，因此更适合定位为可扩展的 AI 模型测试平台原型及工程验证项目。

本节课最重要的能力是：**当公司要求接入一个新 AI 模型时，你能够利用已有测试平台完成模型制品管理、任务适配、配置驱动测试、准确性评估、推理性能测试和原有功能回归。**

本次课程重新核实了源码及实验记录，未重新执行测试，也未修改仓库。教学中的新增噪声测试属于练习方案。

**下一课：第17课《ONNX Runtime Profiling、计算图优化与 INT8 量化》。** 将进入模型部署与推理优化方向的核心实战，重点解释你的量化实验为什么没有获得预期的提速和模型压缩效果。
