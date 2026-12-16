---
title: run_tests.py：自动化测试的总入口
label: run_tests.py
order: 1
tags:
  - Python
  - Pytest
  - argparse
  - subprocess
archive: assets/run-tests.html.txt
---
我们重新开始。这次不按照 Python 标准库来讲，而是按照**这个程序是如何一步一步运行的**来讲。遇到不懂的 Python 语法，我们再就地解释。

本节只学习一个文件：[scripts/run_tests.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/run_tests.py)。

# run_tests.py：自动化测试的总入口

## 1. 为什么需要这个文件？

假设你刚刚从 GitHub 下载了自己的 TestBench 项目，想要执行一次完整的 AI 模型测试。

你可能需要依次在终端输入以下命令：

```bash
python scripts/download_data.py
python scripts/train_autoencoder.py
python scripts/export_models.py
python scripts/freeze_baseline.py
python -m pytest
```

这些命令分别负责：

| 脚本 | 负责什么 |
|---|---|
| `download_data.py` | 下载测试所需的数据集 |
| `train_autoencoder.py` | 训练 PyTorch 模型 |
| `export_models.py` | 将模型导出为 ONNX |
| `freeze_baseline.py` | 保存测试基线，供未来版本对比 |
| `pytest` | 真正执行自动化测试 |

每次都手动输入这些命令，显然比较麻烦。更何况，有些步骤已经完成了，不需要重复执行。

因此，项目编写了一个总指挥程序：`run_tests.py`。

你只需要执行：

```bash
python scripts/run_tests.py --prepare
```

它就会自动检查需要准备哪些东西，然后启动测试。

**这个文件本身不负责训练模型，也不负责具体的模型测试，而是负责组织和调度其他程序。**

这在工程中叫作 Orchestration（任务编排）。

## 2. 整个文件的运行流程

先建立整体认识，不需要记忆其中的技术细节。

```mermaid
flowchart TD
    A["用户输入命令"] --> B["解析命令行参数"]
    B --> C["读取 eon.yaml 配置"]
    C --> D{"是否指定 --prepare"}
    D -->|是| E["下载数据、按需训练模型、导出 ONNX、冻结基线"]
    D -->|否| F["创建报告目录"]
    E --> F
    F --> G{"是否指定 --smoke"}
    G -->|是| H["构造冒烟测试命令"]
    G -->|否| I["构造默认测试及覆盖率统计命令"]
    H --> J["启动 pytest"]
    I --> J
    J --> K{"测试是否成功"}
    K -->|否| L["抛出异常，中止流程"]
    K -->|是| M{"是否为冒烟测试"}
    M -->|是| N["结束"]
    M -->|否| O["生成 summary.json"]
```

下面按照程序的执行顺序，一步一步讲解真实源码。

## 3. 导入工具：import

```python
from pathlib import Path
import argparse
import subprocess
import sys
from ai_model_testbench.config import load_config
from ai_model_testbench.io_utils import dump, read
```

Python 中的 `import` 就是把别人已经写好的工具引入当前程序，供自己使用。

这里一共引入了七个工具。

| 工具 | 来源 | 用来做什么 |
|---|---|---|
| `Path` | Python 标准库 | 操作文件和文件夹路径 |
| `argparse` | Python 标准库 | 理解用户输入的命令 |
| `subprocess` | Python 标准库 | 启动其他程序 |
| `sys` | Python 标准库 | 获取当前 Python 运行环境的信息 |
| `load_config` | 自己的项目 | 读取并校验 YAML 配置 |
| `dump` | 自己的项目 | 写入 JSON 文件 |
| `read` | 自己的项目 | 读取 JSON 文件 |

现在不需要专门学习这些库，我们用到哪个就解释哪个。

## 4. 程序到底从哪里开始运行？

虽然这段代码位于文件的最后，但我们先看它：

```python
if __name__ == "__main__":
    main()
```

Python 有一个内置变量 `__name__`。

当你直接运行这个文件时：

```bash
python scripts/run_tests.py
```

Python 会将当前文件的 `__name__` 设置为 `"__main__"`。

因此：

```python
if __name__ == "__main__":  # 条件成立
    main()                 # 执行 main 函数
```

如果其他 Python 文件只是导入 `run_tests.py` 中的函数，那么这个条件通常不成立，也就不会自动启动测试。

**所以，整个程序的实际业务入口是 `main()` 函数。**

## 5. 第一步：理解用户想干什么（argparse）

### 5.1 为什么需要命令行参数？

我们希望这个程序具有不同的运行模式。

例如：

```bash
# 默认测试
python scripts/run_tests.py

# 准备数据和模型，再进行测试
python scripts/run_tests.py --prepare

# 只执行少量基础测试
python scripts/run_tests.py --smoke

# 指定测试报告保存位置
python scripts/run_tests.py --out reports/debug
```

这些命令执行的都是同一个文件，但是用户的需求不同。

问题是：Python 如何知道用户输入了 `--prepare` 或者 `--smoke` 呢？

这就是 `argparse` 的作用。

### 5.2 创建参数解析器

```python
def main() -> None:
    parser = argparse.ArgumentParser()
```

- `def main()`：定义一个名为 `main` 的函数。
- `-> None`：类型注解，表示这个函数没有需要返回的业务结果。
- `argparse.ArgumentParser()`：创建一个参数解析器对象。
- `parser`：用来保存这个对象的变量。

你可以把 `parser` 理解成一个负责理解命令行的工具。不过，现在它还不知道你的项目允许用户输入哪些参数。

因此，我们需要告诉它规则。

### 5.3 注册三个参数

真实源码如下：

```python
parser.add_argument(
    "--prepare",
    action="store_true",
    help="Create missing data/model/baseline for a fresh checkout",
)

parser.add_argument("--out", type=Path, default=Path("reports"))
parser.add_argument("--smoke", action="store_true")
```

`add_argument()` 就是向解析器注册一条规则。

**第一个参数：`--prepare`**

```python
parser.add_argument("--prepare", action="store_true", help="...")
```

`action="store_true"` 表示这是一个布尔开关。

用户输入 `--prepare`，它就是 `True`；用户不输入，它就是 `False`。

`help` 只是这个参数的文字说明。当用户输入 `--help` 时，Python 会显示它。

**第二个参数：`--out`**

```python
parser.add_argument("--out", type=Path, default=Path("reports"))
```

这个参数不是一个开关，而是需要接收一个具体的值。

例如：

```bash
python scripts/run_tests.py --out reports/debug
```

- `type=Path`：将用户输入的字符串转换成 `Path` 路径对象。
- `default=Path("reports")`：如果用户没有指定路径，就默认使用 `reports` 文件夹。

**第三个参数：`--smoke`**

```python
parser.add_argument("--smoke", action="store_true")
```

同样是一个布尔开关，用来决定是否仅执行 Smoke Test（冒烟测试）。

冒烟测试就是先执行少量关键测试，快速判断系统的基本功能是否正常，而不是立刻执行所有测试。

### 5.4 真正解析用户输入

```python
args = parser.parse_args()
```

注意，前面的 `add_argument()` 只是定义规则。

直到执行 `parse_args()`，程序才真正开始读取用户输入，并按照规则解析。

例如，用户输入：

```bash
python scripts/run_tests.py --prepare --out reports/debug
```

解析结果如下：

```python
Namespace(
    prepare=True,
    out=WindowsPath('reports/debug'),
    smoke=False
)
```

`Namespace` 是 `argparse` 提供的一种对象，用于保存解析结果。我们可以通过点号访问里面的属性：

```python
args.prepare  # True
args.out      # WindowsPath('reports/debug')
args.smoke    # False
```

下面可以模拟一下实际解析效果。

<!-- SIMULATOR_START -->

**argparse 参数解析模拟器（静态示例）**

- [x] --prepare
- [ ] --smoke
- --out 输出目录（留空使用默认值）：空

用户在终端输入的命令：

```bash
python scripts/run_tests.py --prepare
```

parser.parse_args() 返回的对象：

```python
Namespace(
    prepare=True,
    out=WindowsPath('reports'),
    smoke=False
)
```

教学模拟，不会实际执行测试。Markdown 版保留初始状态；配套 HTML 版可以切换参数并实时查看解析结果。

<!-- SIMULATOR_END -->

到这里，程序就知道用户想做什么了。

## 6. 第二步：读取项目的配置文件

```python
cfg = load_config(Path("configs/eon.yaml"))
```

先理解 `Path`。

```python
Path("configs/eon.yaml")
```

这行代码创建了一个路径对象，表示 `configs` 文件夹下的 `eon.yaml` 文件。

它本身并没有读取文件。

真正读取文件的是项目自己编写的 `load_config()` 函数。

你的 `eon.yaml` 中包含类似这样的配置（节选）：

```yaml
task: anomaly
model: conv1d
version: v1
device: cpu
backends: [torch, ort]
batch_sizes: [1, 32]
baseline: artifacts/baselines/v1.json
```

读取后，`cfg` 是一个 Python 字典，可以通过键访问配置：

```python
cfg["model"]       # "conv1d"
cfg["version"]     # "v1"
cfg["backends"]    # ["torch", "ort"]
cfg["batch_sizes"] # [1, 32]
```

这里实际上存在两类参数，不要混淆。

| 参数来源 | 对象 | 决定什么 |
|---|---|---|
| 用户输入的命令行 | `args` | 本次运行要做什么 |
| YAML 配置文件 | `cfg` | 使用什么模型、后端、测试配置 |

例如，用户通过 `args.prepare` 决定是否准备模型，而程序通过 `cfg["model"]` 决定准备哪个模型。

## 7. 第三步：启动其他 Python 程序

在讲解准备数据和模型的代码之前，我们需要认识一个非常重要的函数。

```python
def run(*args: str) -> None:
    print("python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)
```

这个函数只有三行，却是整个脚本的执行核心。

### 7.1 先理解它是干什么的

假设我们调用：

```python
run("scripts/download_data.py")
```

它的作用就是启动另一个 Python 程序，相当于在终端输入：

```bash
python scripts/download_data.py
```

也就是说，我们不再需要亲自输入命令，Python 可以帮我们执行命令。

### 7.2 什么是 `*args`？

```python
def run(*args: str) -> None:
```

普通函数通常接收固定数量的参数，而 `*args` 允许函数接收不固定数量的位置参数。

例如：

```python
run("scripts/download_data.py")
```

函数内部收到：

```python
args = ("scripts/download_data.py",)
```

如果调用：

```python
run("-m", "pytest", "-q")
```

函数内部收到：

```python
args = ("-m", "pytest", "-q")
```

它们都是元组（tuple）。

注意，`main()` 中的 `args` 是 `Namespace` 对象，而 `run()` 中的 `args` 是元组。它们虽然名字相同，但是属于不同函数的局部变量，完全是两回事。

### 7.3 打印即将执行的命令

```python
print("python", *args, flush=True)
```

假设：

```python
args = ("-m", "pytest", "-q")
```

那么 `*args` 会将元组展开，相当于：

```python
print("python", "-m", "pytest", "-q", flush=True)
```

终端输出：

```text
python -m pytest -q
```

`flush=True` 表示立即刷新输出缓冲区，使这条命令尽快显示出来。

注意，此时只是打印命令，尚未真正执行。

### 7.4 真正执行命令：subprocess.run()

```python
subprocess.run([sys.executable, *args], check=True)
```

我们将这行代码拆开看。

首先是：

```python
sys.executable
```

它表示当前 Python 解释器的路径，例如：

```text
D:\AI-Model-TestBench\.venv\Scripts\python.exe
```

为什么需要这个路径？

因为电脑上可能安装了多个 Python 环境，而你的 PyTorch、ONNX Runtime 和 Pytest 都安装在特定环境中。使用当前解释器的路径，可以让新启动的 Python 程序使用相同的解释器。

接下来：

```python
[sys.executable, *args]
```

假设调用的是：

```python
run("scripts/download_data.py")
```

那么构造出来的列表就是：

```python
[
    r"D:\AI-Model-TestBench\.venv\Scripts\python.exe",
    "scripts/download_data.py"
]
```

最后将这个列表交给 `subprocess.run()`。

Python 就会请求操作系统启动一个新的进程来执行下载脚本。

```mermaid
flowchart TD
    A["父进程：run_tests.py"] -->|"subprocess.run()"| B["子进程：download_data.py"]
    B --> C["执行数据下载"]
    C --> D["子进程结束，返回退出码"]
    D --> A
```

父进程会等待子进程执行结束，然后才继续执行后面的代码。

### 7.5 check=True 有什么作用？

假设我们要依次执行：

```python
run("scripts/train_autoencoder.py")
run("scripts/export_models.py")
```

如果训练失败了，还应该继续导出模型吗？

显然不应该。

`check=True` 就是告诉 `subprocess.run()`：如果子进程返回非零退出码，就抛出异常。

| 子进程状态 | 父进程行为 |
|---|---|
| 返回退出码 `0` | 正常继续 |
| 返回非零退出码 | 抛出 `CalledProcessError` |

由于你的 `run_tests.py` 没有捕获这个异常，整个程序也就会中止。

这个设计叫作 **Fail Fast（快速失败）**，防止上游任务失败之后，下游任务继续处理错误数据。

## 8. 第四步：准备测试所需要的资源

现在我们已经理解了 `run()`，可以继续看 `main()` 中的代码。

```python
if args.prepare:
    run("scripts/download_data.py")

    manifest = Path("artifacts/models") / cfg["model"] / cfg["version"] / "manifest.json"

    if not manifest.exists():
        run("scripts/train_autoencoder.py")

    if "ort" not in read(manifest)["files"]:
        run("scripts/export_models.py")

    if not Path(cfg["baseline"]).exists():
        run("scripts/freeze_baseline.py")
```

这一段代码实际上进行了四项检查或操作。

### 8.1 下载数据

```python
if args.prepare:
    run("scripts/download_data.py")
```

如果用户指定了 `--prepare`，就启动数据下载脚本。

至于数据已经存在时是否需要重新下载，由 `download_data.py` 自己负责处理，不是当前文件负责的。

### 8.2 找到模型的 manifest 文件

```python
manifest = Path("artifacts/models") / cfg["model"] / cfg["version"] / "manifest.json"
```

在 `Path` 对象中，`/` 不是数学除法，而是用来拼接路径。

假设：

```python
cfg["model"] = "conv1d"
cfg["version"] = "v1"
```

那么最终得到：

```text
artifacts/models/conv1d/v1/manifest.json
```

什么是 Manifest？

你可以将其理解为**模型的档案文件**，记录模型版本、模型文件、输入输出格式、训练配置、标准化参数、异常检测阈值等信息。

### 8.3 判断是否需要训练模型

```python
if not manifest.exists():
    run("scripts/train_autoencoder.py")
```

`manifest.exists()` 是 `Path` 对象提供的方法，检查对应文件是否存在，返回 `True` 或者 `False`。

| manifest.json 是否存在 | 程序行为 |
|---|---|
| 不存在 | 启动模型训练 |
| 存在 | 跳过模型训练 |

为什么这样设计？

因为模型训练不应该在每次测试时都重新执行。只要已有合适的模型制品，就可以复用。

这里的 Artifact（制品）指训练产生的模型权重、模型描述文件、ONNX 文件等可供后续使用的产物。

### 8.4 判断是否需要导出 ONNX

```python
if "ort" not in read(manifest)["files"]:
    run("scripts/export_models.py")
```

`read()` 是项目自己编写的 JSON 读取函数。

假设读取出的 manifest 内容如下（简化示例）：

```python
{
    "model": "conv1d",
    "version": "v1",
    "files": {
        "torch": {"name": "model.pt"}
    }
}
```

那么：

```python
read(manifest)["files"]
```

得到：

```python
{"torch": {"name": "model.pt"}}
```

其中只有 PyTorch 模型，没有 `ort` 记录。

因此：

```python
"ort" not in read(manifest)["files"]
```

结果为 `True`，程序启动 ONNX 导出脚本。

导出后，模型档案中的 `files` 就会包含 `ort` 对应的文件信息。

### 8.5 判断是否需要生成基线

```python
if not Path(cfg["baseline"]).exists():
    run("scripts/freeze_baseline.py")
```

Baseline（基线）就是当前已认可版本的参考测试结果，例如模型精度、推理延迟和输出结果。

以后模型发生改变时，就可以与基线进行比较，判断新版本有没有退化。

这也是为什么基线不存在时才需要生成。

### 8.6 这一段代码的工程意义

```mermaid
flowchart TD
    A["准备测试资源"] --> B["下载数据"]
    B --> C{"manifest 存在？"}
    C -->|否| D["训练模型"]
    C -->|是| E{"是否有 ort 记录？"}
    D --> E
    E -->|否| F["导出 ONNX"]
    E -->|是| G{"基线文件存在？"}
    F --> G
    G -->|否| H["生成基线"]
    G -->|是| I["准备完成"]
    H --> I
```

这种设计避免了不必要的重复训练、重复导出和重复生成基线。

不过，这里只是进行初步的存在性检查，并不代表文件一定完整、有效。更深入的文件完整性和模型契约检查由项目其他模块负责。

## 9. 第五步：创建测试报告文件夹

```python
target = args.out
target.mkdir(parents=True, exist_ok=True)
```

前面讲过，`args.out` 是用户指定的输出路径。

假设用户没有指定 `--out`，那么：

```python
target = Path("reports")
```

调用 `mkdir()` 可以创建对应文件夹。

| 参数 | 含义 |
|---|---|
| `parents=True` | 如果上级目录不存在，也一起创建 |
| `exist_ok=True` | 如果目录已经存在，不因为这一点报错 |

比如用户指定：

```bash
python scripts/run_tests.py --out reports/experiment01
```

即使 `reports` 文件夹原本不存在，也可以一次性创建：

```text
reports/
└── experiment01/
```

后续测试报告就会保存到该目录。

## 10. 第六步：构造 pytest 测试命令

**这是整个文件与自动化测试框架真正连接起来的地方。**

```python
options = [
    "-m",
    "pytest",
    "-q",
    "--config",
    "configs/eon.yaml",
    "--results",
    str(target / "results.json"),
    f"--html={target / 'eon.html'}",
    "--self-contained-html",
    f"--junitxml={target / 'eon.xml'}",
]
```

不要被这段代码吓到，它本质上只是一个字符串列表。

如果 `target = Path("reports")`，那么这个列表最终表示的命令相当于：

```bash
python -m pytest -q --config configs/eon.yaml --results reports/results.json --html=reports/eon.html --self-contained-html --junitxml=reports/eon.xml
```

每个参数都有自己的用途。

| 参数 | 作用 | 来源 |
|---|---|---|
| `-m pytest` | 将 pytest 作为 Python 模块运行 | Python |
| `-q` | 减少终端输出 | pytest |
| `--config` | 指定项目测试配置 | 项目自定义 |
| `--results` | 指定 JSON 测试结果位置 | 项目自定义 |
| `--html` | 生成 HTML 测试报告 | pytest-html 插件 |
| `--self-contained-html` | 生成尽可能独立的 HTML 报告 | pytest-html 插件 |
| `--junitxml` | 生成机器可读取的 XML 测试报告 | pytest |

这里你可能会有一个疑问：

为什么 pytest 能够识别 `--config` 和 `--results`？

因为你的项目在 `conftest.py` 中注册了这些自定义参数。

这个知识点暂时记住即可，学习 `conftest.py` 时再详细展开。

## 11. 第七步：区分冒烟测试和默认测试

```python
if args.smoke:
    options += ["-m", "smoke"]
else:
    options += [
        "--cov=ai_model_testbench",
        "--cov-branch",
        f"--cov-report=html:{target / 'coverage'}",
        f"--cov-report=json:{target / 'coverage.json'}",
        "--cov-report=term",
    ]
```

`options += [...]` 表示向已有列表追加新的元素。

如果指定了 `--smoke`，就追加：

```python
["-m", "smoke"]
```

最终 pytest 只运行具有 `smoke` 标记的测试用例。

注意，这里存在两个含义不同的 `-m`：

```bash
python -m pytest -m smoke
```

| 位置 | 含义 |
|---|---|
| 第一个 `-m` | Python 的参数：运行指定模块 |
| 第二个 `-m` | Pytest 的参数：筛选指定标记的测试 |

如果没有指定 `--smoke`，则增加代码覆盖率统计相关参数。

| 参数 | 含义 |
|---|---|
| `--cov=ai_model_testbench` | 统计指定代码包的覆盖率 |
| `--cov-branch` | 同时统计分支覆盖率 |
| `--cov-report=html:...` | 生成可视化覆盖率报告 |
| `--cov-report=json:...` | 生成 JSON 覆盖率数据 |
| `--cov-report=term` | 在终端展示覆盖率 |

你简历中的 P0 行覆盖率 97.82%、分支覆盖率 93.69%，就是通过这类覆盖率统计获得的。

覆盖率具体是什么，我们后面学习测试体系的时候再展开。

## 12. 第八步：真正开始测试

前面所有步骤都在进行准备，直到这里才真正启动 pytest。

```python
dump(target / "command.json", ["python", *options])
run(*options)
```

### 保存命令

```python
dump(target / "command.json", ["python", *options])
```

`dump()` 是项目自己的 JSON 写入函数。

它将本次测试的命令参数保存到 `command.json`。

这样做是为了记录这次实验到底是如何执行的，方便后续追踪和复现。

### 执行测试

```python
run(*options)
```

这里再次出现了 `*`，表示将列表中的元素展开成位置参数。

我们已经学过 `run()` 的实现：

```python
def run(*args: str) -> None:
    print("python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)
```

现在将两个函数串起来：

```mermaid
flowchart TD
    A["main()"] --> B["构造 options 列表"]
    B --> C["run(*options)"]
    C --> D["subprocess.run()"]
    D --> E["启动 pytest 子进程"]
    E --> F["pytest 执行测试用例"]
    F --> G["生成测试报告"]
```

到这里，整个测试平台才开始真正运行。

## 13. 第九步：汇总测试结果

最后一段源码：

```python
if not args.smoke:
    report = read(target / "results.json")
    cov = read(target / "coverage.json")["totals"]
    from collections import Counter

    dump(
        target / "summary.json",
        dict(
            statuses=report["summary"],
            groups=dict(Counter(r["group"] for r in report["tests"])),
            parametrized=sum(r["parametrized"] for r in report["tests"]),
            lines=cov["covered_lines"] / cov["num_statements"],
            branches=cov["covered_branches"] / cov["num_branches"],
            commit=report["environment"]["commit"],
        ),
    )
```

这段代码看起来比较复杂，但它只是在做一件事：

**从详细报告中提取重要数据，生成一份简洁的汇总报告。**

首先读取两份报告：

```python
report = read(target / "results.json")
cov = read(target / "coverage.json")["totals"]
```

- `report`：测试执行结果。
- `cov`：代码覆盖率统计结果。

接下来提取六项信息：

| 字段 | 作用 |
|---|---|
| `statuses` | 测试通过、失败等状态汇总 |
| `groups` | 不同测试类别的用例数量 |
| `parametrized` | 参数化测试用例数量 |
| `lines` | 代码行覆盖率 |
| `branches` | 分支覆盖率 |
| `commit` | 本次测试对应的 Git Commit |

其中有几个 Python 基础知识值得解释。

### 13.1 Counter：自动统计数量

```python
Counter(r["group"] for r in report["tests"])
```

假设测试结果中有以下三条记录（教学示例）：

```python
report["tests"] = [
    {"group": "unit"},
    {"group": "unit"},
    {"group": "model"}
]
```

那么：

```python
r["group"] for r in report["tests"]
```

就是依次取出每条测试记录的 `group`。

交给 `Counter()` 后，就会统计每个类别出现的次数：

```python
Counter({"unit": 2, "model": 1})
```

再通过 `dict()` 转换成普通字典：

```python
{"unit": 2, "model": 1}
```

### 13.2 sum：计算参数化测试数量

```python
sum(r["parametrized"] for r in report["tests"])
```

假设三条测试记录的 `parametrized` 分别为：

```python
True, True, False
```

Python 中 `True` 在数值运算中相当于 `1`，`False` 相当于 `0`。

因此：

```python
sum([True, True, False])  # 2
```

就统计出了参数化测试的数量。

### 13.3 计算覆盖率

```python
lines = cov["covered_lines"] / cov["num_statements"]
branches = cov["covered_branches"] / cov["num_branches"]
```

根据项目已有实验记录：

$$
行覆盖率=\frac{762}{779}=97.82\%
$$

$$
分支覆盖率=\frac{193}{206}=93.69\%
$$

最后通过 `dump()` 将这些信息保存为 `summary.json`。

至此，整个程序运行结束。

---

## 14. 最终生成了哪些东西？

默认测试成功运行后，报告目录中包含：

```text
reports/
├── command.json       # 本次运行的命令
├── results.json       # 详细测试结果
├── eon.html           # 可视化测试报告
├── eon.xml            # JUnit XML 测试报告
├── coverage.json      # 代码覆盖率数据
├── coverage/          # HTML 代码覆盖率报告
└── summary.json       # 测试结果汇总
```

这些文件面向不同的使用场景。例如，工程师可以直接阅读 HTML 报告，其他程序可以解析 JSON，而 CI/CD 系统可以消费 JUnit XML 测试报告。

## 15. 重新认识整个代码

现在再回过头看这个文件，你会发现它的逻辑其实很简单。

| 阶段 | 核心代码 | 白话理解 |
|---|---|---|
| ① 接收需求 | `parser.parse_args()` | 用户想干什么？ |
| ② 读取配置 | `load_config()` | 要测试什么模型？ |
| ③ 准备资源 | `if args.prepare` | 数据和模型准备好了吗？ |
| ④ 创建目录 | `target.mkdir()` | 结果放在哪里？ |
| ⑤ 构造命令 | `options = [...]` | 具体如何测试？ |
| ⑥ 执行测试 | `run(*options)` | 开始干活 |
| ⑦ 汇总结果 | `dump(...)` | 测试结果怎么样？ |

## 16. 本节需要掌握的知识

不必现在就学会整个 Pytest 框架，也不必深入学习操作系统进程管理。

| 优先级 | 知识 | 性质 |
|---|---|---|
| P0 | `run_tests.py` 的完整执行流程 | 核心 |
| P0 | `argparse` 如何解析用户命令 | 核心 |
| P0 | `subprocess.run()` 如何启动其他程序 | 核心 |
| P0 | `sys.executable` 与 `check=True` | 工程设计 |
| P0 | 如何构造并执行 pytest 命令 | 核心 |
| P1 | `Path`、`*args`、`Namespace` | 基础知识 |
| P1 | JSON 读写、`Counter`、`sum` | 基础知识 |
| P2 | 更复杂的子进程管理 | 暂不学习 |

## 17. 检验一下自己是否理解了

<!-- QUIZ_START -->

**1. 如果不输入 --prepare，还会重新训练模型吗？**

> [!question]- 查看答案
> 不会。程序直接跳过资源准备分支，进入测试流程。

**2. 为什么 run() 中使用 sys.executable？**

> [!question]- 查看答案
> 让子进程使用当前 Python 解释器，降低环境不一致导致的依赖错误。

**3. 模型训练失败后，程序为什么不会继续导出模型？**

> [!question]- 查看答案
> check=True 会在子进程返回非零退出码时抛出异常，而当前脚本没有捕获该异常。

**4. args 和 cfg 有什么区别？**

> [!question]- 查看答案
> args 保存用户输入的命令行参数，cfg 保存 YAML 文件中的项目配置。

**5. run_tests.py 自己负责执行具体测试用例吗？**

> [!question]- 查看答案
> 不负责。它构造命令并通过 subprocess 启动 pytest，具体测试逻辑由测试框架和测试文件负责。

**6. 为什么要保存 command.json？**

> [!question]- 查看答案
> 记录本次测试使用的命令参数，方便追踪和复现。

<!-- QUIZ_END -->

---

以上讲解基于你 GitHub 仓库中的真实 `run_tests.py` 源码。涉及具体对象、路径和测试记录的简化示例仅用于辅助理解，本次没有重新运行测试。

**你现在最需要建立的认识是：**

`run_tests.py` 是整个自动化测试平台的总指挥，而 `conftest.py` 才是 Pytest 自动化测试机制的核心入口。

前者负责决定什么时候启动测试、如何启动测试；后者负责决定测试启动以后，如何加载配置、准备资源、生成测试用例以及收集测试结果。

这两个文件理解之后，你就真正开始理解 TestBench 的工程架构了。
