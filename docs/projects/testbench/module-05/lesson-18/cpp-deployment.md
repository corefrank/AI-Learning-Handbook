---
title: 模块五 · 第18课：C++ ONNX Runtime 部署与端侧推理基础
label: C++ ONNX Runtime 部署与端侧推理基础
order: 1
---
# 模块五 · 第18课：C++ ONNX Runtime 部署与端侧推理基础

本节课已经重新读取 GitHub 中的 `cpp/main.cpp`、CMake 配置、构建脚本、C++ 自动化测试、Dockerfile 和真实实验报告。

这是整个 AI Model TestBench 项目源码学习的最后一课。

| 优先级 | 学习内容                                       |
| --- | ------------------------------------------ |
| P0  | C++ 推理流程、内存缓冲区、动态 Batch、Python/C++ 数值一致性验证 |
| P1  | C++ 编译与链接、CMake、ORT SDK、Docker、边缘部署基础      |
| P2  | 交叉编译、CUDA Kernel、NPU 驱动、嵌入式开发              |

本节课不系统教授 C++ 语言，而是通过真实项目掌握模型部署所需要的 C++ 基础。

## 一、为什么模型部署需要 C++？

之前的 Python ORT 推理代码：

```python
session = ort.InferenceSession("model.onnx")
output = session.run(["reconstruction"], {"kpi": x})
```

实际上，ONNX Runtime 的核心推理引擎本身就是原生代码实现的。Python API 是调用这个推理引擎的一种方式。

```text
Python 应用                         C++ 应用
     ↓                                  ↓
Python ORT API                      C++ ORT API
     ↓                                  ↓
          ONNX Runtime 核心引擎
                    ↓
           Execution Provider
                    ↓
              CPU / GPU 等
```

为什么还需要直接使用 C++？

- 更容易接入已有的 C++ 软件系统。
- 更灵活地管理内存、线程和数据缓冲区。
- 便于与摄像头、传感器、机器人控制系统集成。
- 在某些环境下减少 Python 运行时依赖和调用封装开销。

但是，**将 Python ORT 改为 C++ ORT，并不意味着模型推理一定会大幅提速**，因为两者可能使用相同的底层推理引擎和算子实现。

你的项目当前验证的是跨语言部署的可行性与正确性，而不是 C++ 相对于 Python 的性能优势。

## 二、C++ 编译、链接与 CMake

核心源码：

- [scripts/build_cpp.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/scripts/build_cpp.py?utm_source=chatgpt.com)
- [cpp/CMakeLists.txt](https://github.com/corefrank/AI-Model-TestBench/blob/main/cpp/CMakeLists.txt?utm_source=chatgpt.com)

### 1. C++ 程序是如何运行的？

Python 通常可以直接运行 `.py` 文件，但是 C++ 源文件需要先经过编译和链接。

```text
main.cpp + 头文件
        ↓ 编译器 Compiler
main.obj 目标文件
        ↓ 链接器 Linker + 库文件
eon_runner.exe
        ↓ 加载动态链接库
运行 C++ 推理程序
```

你的项目最终生成：

```text
build/Release/
├── eon_runner.exe
└── onnxruntime.dll
```

需要区分四种文件：

| 文件     | 作用                       |
| ------ | ------------------------ |
| `.cpp` | C++ 源代码                  |
| `.h`   | 头文件，提供函数、类型、接口声明等        |
| `.lib` | Windows 静态库或动态库导入库       |
| `.dll` | Windows 动态链接库，包含运行时所需的实现 |

以项目中的 ONNX Runtime 为例：

```text
onnxruntime-win-x64-1.23.2/
├── include/
│   ├── onnxruntime_cxx_api.h
│   └── ...
└── lib/
    ├── onnxruntime.lib
    ├── onnxruntime.dll
    └── ...
```

这里的 `.lib` 是用于链接 ORT 动态库的导入库，而 `.dll` 是实际运行所需的动态库。

可以简单理解为：

- 头文件告诉编译器：有哪些接口、应该如何调用。
- 导入库帮助链接器：建立调用外部库的关系。
- DLL 提供实际运行所需的函数实现。

SDK（Software Development Kit，软件开发工具包）则是上述头文件、库文件以及相关开发资源的集合。

### 2. CMake 是什么？

CMake 不是 C++ 编译器，而是一个跨平台构建系统生成工具。

真实源码：

```cmake
cmake_minimum_required(VERSION 3.20)
project(eon_runner LANGUAGES CXX)

set(ORT_ROOT "" CACHE PATH "Extracted ONNX Runtime SDK")

find_library(ORT_LIB NAMES onnxruntime
    PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(eon_runner main.cpp)
target_compile_features(eon_runner PRIVATE cxx_std_17)
target_include_directories(eon_runner PRIVATE "${ORT_ROOT}/include")
target_link_libraries(eon_runner PRIVATE "${ORT_LIB}")
```

逐行理解：

| CMake 指令                       | 作用                       |
| ------------------------------ | ------------------------ |
| `project()`                    | 声明项目名称与语言                |
| `set(ORT_ROOT ...)`            | 定义 ONNX Runtime SDK 路径   |
| `find_library()`               | 查找 ORT 库文件               |
| `add_executable()`             | 创建名为 eon_runner 的可执行程序目标 |
| `target_compile_features()`    | 要求支持 C++17               |
| `target_include_directories()` | 指定头文件搜索路径                |
| `target_link_libraries()`      | 指定链接的库                   |

Windows 下还有一个构建后操作：

```cmake
if(WIN32)
    add_custom_command(TARGET eon_runner POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ORT_ROOT}/lib/onnxruntime.dll"
        "$<TARGET_FILE_DIR:eon_runner>")
endif()
```

它会将 ORT 的 DLL 复制到可执行程序所在目录，从而方便系统在程序启动时加载动态库。

### 3. Python 构建脚本做了什么？

当前项目使用：

```python
NAME = "onnxruntime-win-x64-1.23.2"
```

`build_cpp.py` 自动完成：

1. 从 Microsoft 官方 GitHub Release 下载 ORT SDK。
2. 使用 SHA256 验证下载文件。
3. 解压 SDK。
4. 查找 CMake。
5. 使用 Visual Studio 2022 生成构建系统。
6. 编译 Release 可执行文件。

核心命令：

```python
subprocess.run(
    [
        cmake, "-S", "cpp", "-B", "build",
        "-G", "Visual Studio 17 2022",
        "-A", "x64", f"-DORT_ROOT={sdk}",
    ],
    check=True,
)
subprocess.run(
    [cmake, "--build", "build", "--config", "Release"],
    check=True,
)
```

参数解释：

| 参数                 | 含义                       |
| ------------------ | ------------------------ |
| `-S cpp`           | 源代码及 CMakeLists.txt 所在目录 |
| `-B build`         | 构建文件输出目录                 |
| `-G`               | 指定构建系统生成器                |
| `-A x64`           | 目标体系架构为 x64              |
| `-DORT_ROOT=...`   | 设置 CMake 变量              |
| `--build build`    | 调用实际构建工具进行编译             |
| `--config Release` | 使用 Release 构建配置          |

这些参数与 CMake 官方定义的配置、生成和构建流程一致。

[image](https://www.google.com/s2/favicons?domain=https://cmake.org\&sz=32)

CMake 4.5.1 Documentation

仓库中的 [build.log](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/cpp/build.log?utm_source=chatgpt.com) 确认使用了 MSVC 编译器，并成功生成 `eon_runner.exe`。

## 三、C++ 程序入口与 ONNX Runtime Session

核心源码：[cpp/main.cpp](https://github.com/corefrank/AI-Model-TestBench/blob/main/cpp/main.cpp?utm_source=chatgpt.com)。

### 1. `main()` 与命令行参数

真实代码：

```cpp
int main(int argc, char** argv) try {
    if (argc != 4)
        throw std::invalid_argument(
            "usage: eon_runner model.onnx input.f32 output.f32"
        );
```

假设执行：

```bash
eon_runner.exe model.onnx input.f32 output.f32
```

那么：

```cpp
argc == 4

argv[0]  // "eon_runner.exe"
argv[1]  // "model.onnx"
argv[2]  // "input.f32"
argv[3]  // "output.f32"
```

- `argc`：命令行参数数量。
- `argv`：命令行参数字符串的集合。
- `char**`：指向字符指针的指针，在这里用于访问多个 C 风格字符串。
- `throw`：抛出异常。

这相当于 Python 中：

```python
import sys
if len(sys.argv) != 4:
    raise ValueError("incorrect arguments")
```

### 2. 创建 ORT 环境与 Session

真实代码：

```cpp
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "eon");

Ort::SessionOptions options;
options.SetIntraOpNumThreads(1);
options.SetInterOpNumThreads(1);

const auto model = std::filesystem::u8path(argv[1]);
Ort::Session session(env, model.c_str(), options);
```

这里的 `Ort::` 表示 ONNX Runtime C++ API 所使用的 Namespace（命名空间）。

与 Python API 对比：

| C++                       | Python                     | 作用         |
| ------------------------- | -------------------------- | ---------- |
| `Ort::Env`                | 由 Python API 管理            | 初始化 ORT 环境 |
| `Ort::SessionOptions`     | `ort.SessionOptions()`     | 配置推理会话     |
| `Ort::Session`            | `ort.InferenceSession()`   | 加载模型       |
| `SetIntraOpNumThreads(1)` | `intra_op_num_threads = 1` | 算子内部线程设置   |
| `SetInterOpNumThreads(1)` | `inter_op_num_threads = 1` | 算子间线程设置    |

其中：

```cpp
const auto model = std::filesystem::u8path(argv[1]);
```

- `auto`：由编译器根据右侧表达式推导变量类型。
- `const`：变量初始化之后不能再被修改。
- `std::filesystem::u8path()`：将 UTF-8 字符串转换为文件系统路径对象。
- `model.c_str()`：取得能够传给 ORT 的原生路径字符串。

这段代码对应的 Python 操作大致为：

```python
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession("model.onnx", options)
```

### 3. 从 ONNX 模型中读取输入信息

真实源码：

```cpp
if (session.GetInputCount() != 1 ||
    session.GetOutputCount() != 1)
    throw std::invalid_argument("expected one input and one output");

const auto in_type = session.GetInputTypeInfo(0);
const auto info = in_type.GetTensorTypeAndShapeInfo();
auto shape = info.GetShape();
```

对应 Python：

```python
node = session.get_inputs()[0]
node.name   # "kpi"
node.type   # "tensor(float)"
node.shape  # ["batch", 1, 96]
```

C++ 中读取的 Shape 为：

```cpp
shape = {-1, 1, 96};
```

`-1` 表示动态维度，因此程序在实际运行时可以接收不同数量的窗口。

随后执行输入契约检查：

```cpp
if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
    shape.size() != 3 ||
    shape[0] != -1 ||
    shape[1] != 1 ||
    shape[2] <= 0)
    throw std::invalid_argument("expected dynamic FP32 [B,1,W]");
```

这对应之前平台中的 Tensor Contract（张量契约）：

- 输入必须是 FP32。
- 张量必须是三维。
- 第一维为动态 Batch。
- 通道数必须为1。
- 窗口长度必须为正数。

## 四、Float32 二进制文件、内存缓冲区与指针

这是 C++ 部署方向最重要的基础知识。

### 1. Python 与 C++ 如何交换张量？

Python 中可以直接使用 NumPy 数组，但是独立运行的 C++ 进程无法直接访问 Python 进程的变量。

因此你的项目选择通过 Float32 二进制文件交换数据。

Python：

```python
x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
x.tofile("input.f32")
```

这个文件并不是：

```text
1.0, 2.0, 3.0
```

而是三个浮点数在内存中的二进制表示。

每个 float32 占4字节，因此文件大小为12字节。

**Float32 连续内存布局**

| **1.0** | **2.0** | **3.0** |
|---|---|---|
| 4 bytes | 4 bytes | 4 bytes |

文件共12字节，不保存张量名称、Shape 或 dtype 等元数据。

对于你项目中的输入：

| Batch Size | Shape         | Float32 数量 | 文件字节数   |
| ---------- | ------------- | ---------- | ------- |
| 1          | `[1,1,96]`    | 96         | 384     |
| 32         | `[32,1,96]`   | 3072       | 12288   |
| 2785       | `[2785,1,96]` | 267360     | 1069440 |

### 2. `std::vector` 与动态 Batch 推导

真实源码：

```cpp
const auto bytes = std::filesystem::file_size(argv[2]);

if (!bytes || bytes > 256ULL * 1024 * 1024 ||
    bytes % (sizeof(float) * shape[2]))
    throw std::invalid_argument("incomplete or excessive batch");

std::vector<float> data(bytes / sizeof(float));

shape[0] = static_cast<int64_t>(data.size() / shape[2]);
```

`std::vector<float>` 是 C++ 标准库提供的动态数组，类似 Python List，但它在这里具有以下特点：

- 元素类型统一为 `float`。
- 元素在内存中连续存储。
- 自动管理所拥有的内存。
- 可以通过 `.data()` 获得底层数据指针。

假设文件包含32个窗口：

```cpp
bytes = 12288;
sizeof(float) = 4;

data.size() = 12288 / 4;  // 3072

shape[0] = 3072 / 96;    // 32
```

最终：

```cpp
shape = {32, 1, 96};
```

这里不需要在命令行额外传入 Batch Size，程序可以根据文件大小和模型的窗口长度自动推导。

文件校验负责拒绝：

- 空文件。
- 超过256 MiB的输入文件。
- 无法被一个完整窗口的字节数整除的文件。

256 MiB 是输入文件大小限制，并不意味着整个推理进程的内存使用被限制在256 MiB以内。

### 3. 指针是什么？

假设：

```cpp
std::vector<float> data = {1.0f, 2.0f, 3.0f};
float* ptr = data.data();
```

`ptr` 保存的是第一个浮点数所在的内存地址。

指针常用操作：

```cpp
float* ptr = data.data();

*ptr       // 1.0
*(ptr + 1) // 2.0
*(ptr + 2) // 3.0
```

注意：

- `ptr` 是内存地址。
- `*ptr` 是该地址中的数值。
- `ptr + 1` 向后移动一个 float 元素，也就是4个字节。

在模型部署中，很多 API 并不是让你直接传整个容器，而是需要：

```text
数据指针 + 元素数量 + Shape + 数据类型
```

这样运行时就可以访问你准备好的内存缓冲区。

### 4. 从文件读取到内存缓冲区

真实源码：

```cpp
std::ifstream file(argv[2], std::ios::binary);

if (!file.read(
        reinterpret_cast<char*>(data.data()), bytes))
    throw std::runtime_error("input read failed");
```

- `std::ifstream`：输入文件流。
- `std::ios::binary`：二进制读取模式。
- `file.read()`：将指定数量的字节读入目标内存地址。
- `reinterpret_cast<char*>()`：将原来的浮点数指针解释成字符指针。

为什么要进行这个类型转换？

因为 `file.read()` 的接口要求接收 `char*`，按原始字节写入内存，而 `data.data()` 返回的是 `float*`。

这里并不是把浮点数转换成字符文本，而是改变访问内存的指针类型。

Python 中对应的操作近似为：

```python
data = np.fromfile("input.f32", dtype=np.float32)
```

## 五、创建 ORT Tensor 并执行 C++ 推理

这是整个 C++ 程序最核心的部分。

### 1. `Ort::MemoryInfo` 与 `Ort::Value`

真实源码：

```cpp
auto mem = Ort::MemoryInfo::CreateCpu(
    OrtArenaAllocator, OrtMemTypeDefault
);

auto input = Ort::Value::CreateTensor<float>(
    mem,
    data.data(),
    data.size(),
    shape.data(),
    shape.size()
);
```

`Ort::MemoryInfo` 用于描述内存所在设备及相关内存属性。

`CreateTensor<float>()` 使用已有的用户内存缓冲区创建 ORT Tensor。

[image](https://www.google.com/s2/favicons?domain=https://onnxruntime.ai\&sz=32)

onnxruntime.ai

各参数含义：

| 参数             | 作用        | Batch 32示例     |
| -------------- | --------- | -------------- |
| `mem`          | 内存信息      | CPU            |
| `data.data()`  | 数据起始地址    | 指向3072个float   |
| `data.size()`  | 元素数量      | 3072           |
| `shape.data()` | Shape数据指针 | 指向 `[32,1,96]` |
| `shape.size()` | 维度数量      | 3              |

注意，第三个参数是**元素数量**，不是字节数量。

此处传入用户提供的缓冲区，ORT Tensor 可以使用已有的 `std::vector` 内存作为输入存储，而不需要为了该次 Tensor 封装再次复制全部输入数据。

因此必须保证 `data` 的有效生命周期覆盖 ORT 对输入张量的使用过程。

不过，这并不意味着整个推理过程实现了零拷贝，因为内部算子仍可能进行内存分配、布局转换或其他复制操作。

### 2. 读取输入输出张量名称

```cpp
Ort::AllocatorWithDefaultOptions allocator;

auto in_name = session.GetInputNameAllocated(0, allocator);
auto out_name = session.GetOutputNameAllocated(0, allocator);

const char* inputs[] = {in_name.get()};
const char* outputs[] = {out_name.get()};
```

在当前 EON 模型中：

```text
inputs[0]  = "kpi"
outputs[0] = "reconstruction"
```

为什么不直接硬编码名称？

因为从 ONNX 模型中读取实际名称，可以减少模型文件更新后输入输出名称不同而导致的问题。

`in_name` 与 `out_name` 是管理已分配字符串的智能指针对象，`.get()` 用于获取底层字符指针。

### 3. 执行 `Session.Run()`

真实源码：

```cpp
auto result = session.Run(
    Ort::RunOptions{nullptr},
    inputs,
    &input,
    1,
    outputs,
    1
);
```

| 参数                         | 作用              |
| -------------------------- | --------------- |
| `Ort::RunOptions{nullptr}` | 使用默认运行选项        |
| `inputs`                   | 输入张量名称数组        |
| `&input`                   | 输入 Tensor 对象的地址 |
| `1`                        | 输入张量数量          |
| `outputs`                  | 请求的输出张量名称数组     |
| `1`                        | 输出张量数量          |

它对应于 Python：

```python
result = session.run(
    ["reconstruction"],
    {"kpi": x})
```

两者调用方式虽然不同，但本质上都是按照输入名称提供张量，并请求指定的模型输出。

### 4. 检查并写出推理结果

真实源码：

```cpp
const auto actual = result[0].GetTensorTypeAndShapeInfo();

if (actual.GetElementType() !=
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
    actual.GetShape() != shape)
    throw std::runtime_error("unexpected reconstruction contract");
```

你的 Autoencoder 模型要求输出与输入 Shape 相同，因此输入 `[32,1,96]` 时，输出也必须是 `[32,1,96]`。

最后将模型输出写入文件：

```cpp
std::ofstream out(argv[3], std::ios::binary);

out.write(
    reinterpret_cast<const char*>(
        result[0].GetTensorData<float>()
    ),
    bytes
);
out.close();

if (!out)
    throw std::runtime_error("output write failed");
```

`GetTensorData<float>()` 返回指向模型输出数据的浮点数指针。

`std::ofstream`（输出文件流）则把该内存地址开始的指定字节数写入二进制文件。

完整流程：

```text
Python 已完成标准化的时间序列窗口
    ↓ np.ndarray.tofile()
input.f32
    ↓ C++ std::ifstream
std::vector<float>
    ↓ CreateTensor
Ort::Value
    ↓ Session.Run
Ort::Value 输出张量
    ↓ GetTensorData<float>()
输出内存缓冲区
    ↓ std::ofstream
output.f32
    ↓ Python np.fromfile()
NumPy 输出张量
```

### 5. C++ 对象生命周期

项目末尾使用异常处理：

```cpp
return 0;

} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
```

- `return 0`：程序正常退出。
- `return 1`：程序发生错误。
- `std::cerr`：标准错误输出。
- `std::exception`：标准异常基类。

这里还体现了 C++ 重要的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）思想。

Session、文件流、Vector 等对象使用自动资源管理，在作用域退出或异常传播时，其析构函数负责清理所拥有的资源。

它与 Python 中使用 `with` 管理资源具有一定的设计共性。

## 六、Python 与 C++ 的跨语言一致性测试

核心源码：[cpp_tests/test_runner.py](https://github.com/corefrank/AI-Model-TestBench/blob/main/cpp_tests/test_runner.py?utm_source=chatgpt.com)。

### 1. 数值一致性测试

真实代码：

```python
@pytest.mark.parity
@pytest.mark.parametrize("n", [1, 32, None])
def test_cpp_ort(bench, tmp_path, record, n):
    x = {"kpi": bench.x["kpi"][:n]}
    src, dst = tmp_path / "in.f32", tmp_path / "out.f32"
    x["kpi"].tofile(src)
    info = subprocess.check_output(
        [EXE, bench.reg.path("ort"), src, dst],
        text=True
    ).strip()
    candidate = {
        "reconstruction": np.fromfile(
            dst, dtype=np.float32
        ).reshape(x["kpi"].shape)
    }
    ref = bench.session("ort").infer(x)
```

这个测试完成了以下操作：

1. 从原有 EON 测试资源中读取输入张量。
2. 将输入保存为临时二进制文件。
3. 启动独立的 C++ 推理进程。
4. 获取 C++ 程序的输出。
5. 使用 NumPy 读取 C++ 生成的重构张量。
6. 使用 Python ORT 推理同一输入，作为参考结果。

值得学习的是：

```python
@pytest.mark.parametrize("n", [1, 32, None])
```

当 `n=None` 时：

```python
bench.x["kpi"][:None]
```

相当于选择整个数组，也就是2785个窗口。

因此生成了 Batch Size 为1、32、2785的三个测试用例。

### 2. 调用原有质量门禁

接下来的真实代码：

```python
policy = bench.cfg["policy"]
p, q = [
    bench.task.postprocess(x, out)[1]
    for out in (ref, candidate)]
result = compare(ref, candidate, policy) | dict(
    agreement=float((p == q).mean()))
parity(result, policy)
```

其中：

- `p`：Python ORT 的最终异常判决。
- `q`：C++ ORT 的最终异常判决。
- `compare()`：比较原始重构张量。
- `parity()`：执行数值误差及判决一致率门禁。

需要注意，`parity()` 在这里是真正执行失败断言的质量门禁，而不仅仅是记录结果。

这再次证明原有测试平台可以复用到新的部署环境。

项目还记录以下 SHA256 信息：

```text
exe_sha
input_sha
output_sha
model
```

用于确定进行了测试的可执行程序、输入数据、输出结果及模型版本，增强实验可追溯性。

### 3. 异常输入测试

真实代码：

```python
def test_cpp_rejects_partial(bench, tmp_path):
    src = tmp_path / "in.f32"
    src.write_bytes(b"abc")
    result = subprocess.run(
        [EXE, bench.reg.path("ort"), src, tmp_path / "out.f32"],
        capture_output=True
    )
    assert result.returncode != 0
    assert b"incomplete" in result.stderr
```

这里人为创建了一个只有3字节的输入文件。

而一个 float32 就需要4字节，一个完整窗口需要384字节。

C++ 程序应该拒绝该输入，并通过标准错误输出报告原因。

这是一个典型的 Negative Test（负向测试），验证程序面对非法输入时能否正确失败。

### 4. 已核实的真实实验结果

来源：[experiments/cpp/results.json](https://github.com/corefrank/AI-Model-TestBench/blob/main/experiments/cpp/results.json?utm_source=chatgpt.com)。

| Batch Size | 最大绝对误差 | 异常判决一致率 | 测试结果 |
| ---------- | ------ | ------- | ---- |
| 1          | 0      | 100%    | PASS |
| 32         | 0      | 100%    | PASS |
| 2785       | 0      | 100%    | PASS |
| 残缺输入文件     | —      | —       | PASS |

共4项测试全部通过。

实验环境为 Windows x64、Visual Studio 2022、CMake、ONNX Runtime 1.23.2、Intel i7-14700HX CPU。

这证明了当前模型在已测试的三个 Batch Size 下，Python ORT 与 C++ ORT 的输出数值一致。

但还没有证明 C++ 比 Python 更快，也没有进行真实边缘板卡测试。

## 七、Docker 与真正的端侧推理部署

### 1. Dockerfile 在项目中的作用

源码：[Dockerfile](https://github.com/corefrank/AI-Model-TestBench/blob/main/Dockerfile?utm_source=chatgpt.com)。

```docker
FROM python:3.12-slim
WORKDIR /opt/testbench

ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY pyproject.toml LICENSE ./
COPY src/ src/

RUN python -m pip install --no-cache-dir torch==2.8.0 \
    --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir ".[dev]"

COPY configs/ configs/
COPY scripts/ scripts/
COPY conftest.py ./
COPY tests/ tests/

CMD ["python", "scripts/run_tests.py", "--prepare", "--smoke"]
```

Dockerfile 描述了如何构建包含 Python、依赖、项目源码及测试环境的容器镜像。

| 指令        | 作用           |
| --------- | ------------ |
| `FROM`    | 指定基础镜像       |
| `WORKDIR` | 设置容器工作目录     |
| `ENV`     | 设置环境变量       |
| `COPY`    | 将项目文件复制到镜像   |
| `RUN`     | 构建镜像时执行命令    |
| `CMD`     | 容器启动时默认执行的命令 |

正常情况下，可以尝试：

```bash
docker build -t ai-model-testbench .
docker run --rm ai-model-testbench
```

但是当前项目中的 Dockerfile：

- 尚未验证实际构建与运行。
- 面向 Python EON 冒烟测试。
- 未复制 C++ 源码及 C++ 测试目录。
- 不包含 Windows C++ Runner 的构建与运行环境。
- 不包含完整视觉测试环境。

因此不能将 Dockerfile 和 Windows C++ 部署验证混为一谈。

### 2. 你现在究竟完成了哪种部署？

| 部署阶段               | 当前完成情况       |
| ------------------ | ------------ |
| PyTorch 模型训练       | 已完成          |
| ONNX 模型导出          | 已完成          |
| Python ORT 推理      | 已验证          |
| CPU 推理性能分析         | 已验证          |
| INT8 量化与精度验证       | 已实验，未通过等价性要求 |
| Windows C++ ORT 推理 | 已验证          |
| Python/C++ 跨语言一致性  | 已验证          |
| Docker 容器执行        | 未验证          |
| Linux ARM64 C++ 推理 | 未验证          |
| TensorRT 部署        | 未验证          |
| RKNN / NPU 部署      | 未验证          |
| 机器人端侧实时感知部署        | 未验证          |

你当前的项目已经具备模型部署工程的多个基础环节，但仍然是 CPU 平台上的测试和推理验证项目。

### 3. 如何进一步迁移到边缘视觉部署？

假设未来你希望进入机器人感知部署或端侧推理方向，一条比较自然的项目扩展路线为：

```text
当前 AI Model TestBench
    │
    ├── Python ORT / C++ ORT
    │       已完成
    │
    ├── Linux C++ + OpenCV
    │       加入 YOLOX 图像预处理与后处理
    │
    ├── 摄像头视频流推理
    │       采集、解码、推理、异步处理
    │
    ├── 硬件推理后端
    │       TensorRT 或 RKNN
    │
    └── 实际边缘设备验证
            FPS、P95、内存、功耗、稳定性
```

这比完全抛弃当前项目、重新从零学习具身智能更加自然。

你可以继续复用目前已经掌握的：

- 输入输出张量契约。
- 模型制品管理。
- 多后端抽象。
- 图像预处理及后处理。
- 数值一致性测试。
- Benchmark 与 Profiling。
- 模型质量门禁。
- 故障诊断与回归测试。

真正新增的知识是硬件相关的运行环境、视频处理、系统编程和推理优化。

## 八、面试问题与整个项目的学习验收

### 核心面试问题

**Q1：为什么项目增加了 C++ ONNX Runtime 推理？**

为了验证模型在不同语言运行环境下的可部署性。我使用 ONNX Runtime C++ SDK 实现独立推理程序，通过二进制 Float32 张量与 Python 测试平台交换数据，从而验证不同 Batch Size 下的模型输出一致性。

**Q2：C++ 如何确定动态 Batch Size？**

通过 ONNX Session 获取模型输入 Shape，并读取二进制输入文件的字节数，根据 float32 的元素大小和模型窗口长度计算实际 Batch Size，同时验证文件是否包含完整窗口。

**Q3：如何保证 C++ 与 Python 推理结果一致？**

使用相同的 ONNX 模型、相同的输入张量、相同版本的 ONNX Runtime，通过原有数值比较器及质量门禁验证模型输出误差，并比较最终异常判决。当前 Batch Size 为1、32、2785时，最大输出误差均为0，异常判决一致率均为100%。

**Q4：你完成了嵌入式端侧部署吗？**

目前完成的是 Windows x64 CPU 环境下的 C++ ONNX Runtime 推理验证，并未在实际 ARM、NPU 或机器人设备上进行部署。已有的模型制品管理、推理接口、性能分析和测试体系可以作为后续端侧部署的工程基础。

### 自建项目学习完成后的能力验收

现在18节课全部讲解完成。接下来真正重要的不是继续增加技术名词，而是确认自己可以独立使用这些知识。

| 优先级 | 核心能力        | 实际验收方式               |
| --- | ----------- | -------------------- |
| P0  | 理解整体架构      | 不看资料画出训练及测试 Pipeline |
| P0  | Pytest 测试编排 | 独立新增配置驱动测试用例         |
| P0  | Backend 抽象  | 独立解释并实现简单推理后端        |
| P0  | AI 模型质量测试   | 独立设计准确性、一致性和鲁棒性测试    |
| P0  | 资源生命周期      | 解释54次模型加载如何降至2次      |
| P0  | Benchmark   | 独立编写分阶段计时程序          |
| P0  | 故障注入        | 构造故障、定位失败原因并自动复现     |
| P1  | 视觉模型扩展      | 理解 YOLOX 的预处理与后处理    |
| P1  | ORT 优化      | 独立分析 Profiling 和量化结果 |
| P1  | C++ 推理      | 理解并修改现有 Runner       |

**本节课基于真实源码、构建日志和实验记录进行讲解，没有重新编译执行 C++ 程序，也没有修改仓库。**

至此，AI Model TestBench 项目的五个模块、18节源码学习课程全部完成。

我建议下一阶段不要立即开启新的大项目，而是进入 **项目实战复盘与技术面试训练**：重点考察你能否脱离现有代码和 ChatGPT，独立解释架构、编写测试、定位故障，并准确说明自己的工程贡献。
