# AI Learning Handbook

Windows 本地学习手册。正文和附件放在 `docs/`，VitePress 将它们生成静态站点。日常添加课程只需写 Markdown 或运行导入命令。

## 第一次打开

这台电脑已准备好项目内的 Node.js 和 npm。双击 [start.bat](start.bat)，保留命令窗口，浏览器打开 [本机开发站](http://127.0.0.1:5173/)。端口被占用时看窗口打印的地址。按 Ctrl+C 停止。若已有实例运行，直接使用现有地址。

在另一台电脑上从 Git 恢复时，请先安装 Node.js 22.12+ 或 24 LTS，打开项目根目录的 PowerShell。

```powershell
npm.cmd ci
npm.cmd run dev
```

首次安装需要网络。已有锁文件时用 `ci` 复现依赖，主动更新依赖时才需要 `npm.cmd install`。下文的 `npm.cmd` 都可以换为 `.\handbook.cmd`，它优先用项目内的工具，这台电脑无需修改系统 PATH。例如：

```powershell
.\handbook.cmd run course -- --help
```

| 用法 | 行为 |
| --- | --- |
| `npm.cmd run dev` | 读取当前 Markdown，保存后热更新。只监听本机 |
| 断开互联网后启动 | 已安装依赖时可照常启动，搜索、字体、公式、图表和组件使用本地资源。外链、远程图片需要联网 |
| `npm.cmd run build` 后 `npm.cmd run preview` | 将内容构建到 `docs/.vitepress/dist/`，在 [本机 4173 端口](http://127.0.0.1:4173/) 验收。修改后需要重新构建 |
| 双击生成的 HTML | `file://` 无法可靠加载模块、根路径和路由。请用本机服务器。下载的独立原始 HTML 能否单独运行取决于其自身依赖 |

## 如何阅读

打开根地址直接进入排序第一的章节。点左上书标或顶栏房子返回 [学习首页](http://127.0.0.1:5173/?home)。左边按目录浏览，Tab 切换焦点，Enter 或空格展开分组。右边按当前文章的 H2–H6 定位，默认展开所在节的子标题。右上角可展开全部。小屏用顶栏两端按钮打开抽屉。

- Ctrl+K、⌘K 或 / 打开搜索。按标题、标签、正文和代码做本地子串匹配，保留下划线，忽略英文大小写。上下键选结果，Enter 打开，Esc 关闭。选择结果后尝试定位到首个可见匹配段落或代码行。
- 文章标题下可手动切换未学习、学习中、已理解、已掌握，点书签收藏。左侧可查看收藏和最近阅读。标宽、全宽和纸张模式与两侧栏开关独立。
- 阅读位置、状态、记录与偏好保存于当前浏览器的 `localStorage`，键为 `handbook-v1`。不同主机名、端口和浏览器的记录独立，清理站点数据会丢失。移动章节后路径改变，旧路径的进度不会自动转移。Git 不备份浏览器数据。

## 添加课程

导入路径相对 `docs/`，省略 .md。使用短、稳定的路径，显示名称放在 Frontmatter。命令可以在另一个 PowerShell 窗口运行。没有分组介绍时中间文件夹可自动创建，名称默认取文件夹名。

下例新建一个项目、一个模块、三节课。命令只在需要创建时执行一次。

```powershell
npm.cmd run course -- group projects/python --title "Python 基础" --order 2
npm.cmd run course -- group projects/python/module-01 --title "模块一" --order 1
1..3 | ForEach-Object {
  npm.cmd run course -- group "projects/python/module-01/lesson-0$_" --title "第${_}节课" --order $_
}
```

`group` 写入该目录的 `index.md`。默认 `group: true` 表示纯分组。需要介绍页时创建分组时加 `--md imports/intro.md`，或在已有 index.md 中移除 `group: true` 并写入介绍。目录有介绍时点击文字进入，点击箭头展开。子文件夹允许继续嵌套。项目放在 `docs/projects/`，也可直接建 `docs/knowledge/`、`docs/interview/` 等目录。

### 新建章节与追加

先将 UTF-8 文件放在 imports。示例中的文件名、标签和来源替换为实际内容。只会导入明确指定的文件。不会读取聊天历史。

```powershell
$lesson = "projects/python/module-01/lesson-01"
npm.cmd run course -- add "$lesson/paths" --title "路径处理" --md imports/paths.md --tags "Python,pathlib" --order 1 --dry-run
npm.cmd run course -- add "$lesson/paths" --title "路径处理" --md imports/paths.md --tags "Python,pathlib" --order 1
npm.cmd run course -- append "$lesson/paths" --md imports/more.md
npm.cmd run course -- add "$lesson/another" --title "下一篇" --order 2
```

- `add` 可先生成空章节，之后在 Obsidian 编辑。加 `--source "https://chatgpt.com/c/实际会话ID"` 保存真实原始链接，带有来源的追加会在新段前添加链接。不要把私密链接发布到公网。
- `append` 只接受没有 Frontmatter 的 Markdown 片段，保留原文件前缀并在末尾追加。每次执行都会追加一次，重复运行前先检查内容。建议先用 `--dry-run`。
- 同名章节、文件夹与章节重名、上级路径冲突、不同内容同名附件、越界路径、缺失的常规本地链接会报错。先修正路径再重试。不会主动替换旧章节。导入前备份，写入过程中意外中断时可能留下已复制附件。
- 开发站会重新扫描，必要时刷新页面。静态站需再构建。新项目不需要写路由或手工注册到搜索。
- 手动改顺序时编辑同级 `index.md` 或章节开头的数值 `order`，从小到大排列，同序按路径自然排序。`title` 控制标题，`label` 可另外指定短导航名。移动时一并移动相关附件并检查相对链接。不要让一个文件与同级文件夹使用相同基础名。

### 图片、附件、HTML

保持 imports 内的相对关系，例如 `imports/paths.md` 引用 `![架构](assets/path.svg)` 或 `[下载](assets/example.zip)`。文件应放在 `imports/assets/`。导入器自动复制同层及下级的相对资源，`--asset imports/assets` 也可以显式复制整个目录，支持重复传参。上级目录的链接需已存在于目标库。建议每章使用独立的附件子目录。外部图片请先下载到本地并更新引用。

```powershell
npm.cmd run course -- add projects/python/module-01/lesson-02/example --md imports/example.md --html imports/example.html --asset imports/assets --dry-run
```

同一次传入 Markdown 和 HTML 只建立一章。只传 HTML 时生成一页带归档入口的 Markdown。HTML 以 `assets/章节名.html.txt` 原字节保存，页内点「原始 HTML」使用禁脚本沙箱预览，点「下载原件」恢复 .html 扩展名。请只在信任来源时单独打开原件。独立脚本和样式附件随 HTML 作为 .txt 保存，需手工检查后恢复原文件名。预览不运行原脚本，不自动转换复杂交互。动态加载、CSS 内部依赖、非标准嵌入、外链可用性、锚点和附件内部引用需人工核对。导入器只做常见语法检查，无法识别所有缺失资源。

**仅用可信 Markdown 构建**。VitePress 允许 Vue 模板和编译期功能。CLI 会拒绝部分活动 HTML，并提示特殊语法，无法替代安全审核。不要把陌生脚本粘进课程或主题。

### 已导入的真实章节

[run_tests.py](docs/projects/testbench/module-01/lesson-01/run-tests.md) 位于 AI Model TestBench → 模块一 → 第1节课。标题取自原文，导航短名为 run_tests.py。正文保留原始开场白及位置，网页把主标题提到页首。源文件未提供 ChatGPT 会话地址，未添加虚构链接。对应 [HTML 原件](docs/projects/testbench/module-01/lesson-01/assets/run-tests.html.txt) 是同一章的附件。

```yaml
---
title: run_tests.py：自动化测试的总入口
label: run_tests.py
order: 1
tags: [Python, Pytest, argparse, subprocess]
archive: assets/run-tests.html.txt
---
```

## Obsidian 和交互教学

直接打开 `docs` 作为 Vault。优先使用标准相对 Markdown 链接。支持 `[[同级章节|别名]]`、`[[../lesson-01/paths]]`、`![[assets/图.svg]]` 和常见 Callout。按当前文件相对路径解析，不搜索全库同名文件。跨笔记嵌入会转为链接，不支持 Dataview、块引用和所有插件语法。编辑后在开发站核对，特别留意公式和代码围栏是否闭合。

- 公式使用 `$...$` 与独立行的 `$$`。流程图、架构图与时序图放在标为 `mermaid` 的代码围栏中。Python、C++、YAML、JSON、Bash 等代码围栏自动高亮并提供复制。
- 可直接插入 `<ArgparseDemo />`。它只模拟参数解析，不运行 Python。也可以像真实章节一样保留静态文本，网站识别下面的两条注释后渲染交互并折叠原始示例。

```md
<!-- SIMULATOR_START -->

执行 `python scripts/run_tests.py --prepare` 时，prepare 为 True。

<!-- SIMULATOR_END -->

> [!question]- 查看答案
> 这里填写参考答案。

<Quiz question="点击展开答案">

这里也可以写 Markdown 答案。

</Quiz>
```

新增可复用组件时，在 `docs/.vitepress/theme/components/` 写 Vue 文件，在 `theme/index.ts` 注册一次，以后直接在 Markdown 使用。为 Obsidian 同步保留可独立理解的文字。ChatGPT 原生交互需要重建。常规课程无需修改组件。排版、颜色、宽度变量都在 [style.css](docs/.vitepress/theme/style.css)，页面和目录逻辑在 [Layout.vue](docs/.vitepress/theme/Layout.vue) 与 [library.data.ts](docs/.vitepress/theme/library.data.ts)。

## 备份、测试和部署

当前目录已初始化本地 Git 仓库。检查待提交文件，确认没有令牌、个人资料和不需要备份的附件后再提交。

```powershell
git status --short
git add docs scripts tests package.json package-lock.json .gitignore .gitattributes README.md AGENTS.md start.bat handbook.cmd tsconfig.json imports/.gitkeep
git diff --cached --stat
git commit -m "保存课程与阅读器"
```

`imports/` 是暂存区，默认不跟踪原始输入。已导入的正文和附件随 docs 备份。要保留导入前的文件，请另行做私密备份。依赖、项目内运行环境、缓存、构建结果、浏览器数据和 Vault 设置均不进 Git。仅本地提交不能防止硬盘故障，可把仓库备份到另一块磁盘。默认不配置远端，不推送。

```powershell
npm.cmd test
npm.cmd run check
npm.cmd run build
npm.cmd run dev
# 在另一个 PowerShell 中运行
npm.cmd run test:dev
# 启动静态预览，另开窗口运行最后一条
npm.cmd run preview
npm.cmd run test:preview
```

浏览器测试使用本机 Chrome，可用 `$env:BROWSER="msedge"` 切换，`$env:URL` 可覆盖地址。测试会阻断非本站请求。开发测试创建临时项目后清理，请避免同时修改或构建课程。浏览器用例针对首篇真实样本及其初始路径编写，移动它、扩充相邻章节后需要同步调整测试定位。验收说明见 [测试记录](tests/RESULTS.md)。

部署只需构建后将 dist 的内容交给支持根路径的静态 HTTP 服务器。默认以站点根路径运行，子路径部署需调整 base、主题内根路径和本地资源地址并复测。全站索引包含课程文本，静态文件和归档可被访问者读取。私密内容保持本机使用，或在外部服务器配置访问控制后再考虑部署。

## 参考与实现取舍

查看了 [InfiSpace 首页](https://joashchn.github.io/infispace-course/index.html)、[首页源码](https://github.com/joashchn/infispace-course/blob/main/index.html)、[章节源码](https://github.com/joashchn/infispace-course/blob/main/agent/01-token-yu-ci-qian-ru.html)、[交互脚本](https://github.com/joashchn/infispace-course/blob/main/assets/app.js) 和 [样式](https://github.com/joashchn/infispace-course/blob/main/assets/style.css)。参考站把分组导航、正文锚点和目录链接写进静态 HTML，CSS 用吸顶栏和独立滚动区布局，窄屏切换抽屉。脚本持久化分组、侧栏和宽度，根据标题位置与页面滚动距离更新高亮和进度。全宽会隐藏右侧目录，纸张模式限制正文宽度。代码已带高亮标记，复制按钮读取代码文本。搜索按需读取本地脚本索引并给标题更高权重，支持 JSON 回退。Mermaid 优先本地加载，另有 CDN 回退。含公式的章节使用本地 KaTeX 自动渲染。

本项目独立编写主题和组件，未使用参考站的课程、品牌或源码。采用递归文件树、正文标题扫描、Shiki、构建时 KaTeX、仅本地加载的 Mermaid，以及保留代码字符的本地检索。三个宽度模式都允许独立切换右栏。搜索索引随站点数据加载，课程量很大时可考虑按项目拆分。选择本地 HTTP 访问以支持模块、路由和热更新。
