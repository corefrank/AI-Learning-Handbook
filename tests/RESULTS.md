# 本机验收记录

2026-12-16 在 Windows PowerShell 下运行。使用项目内 Node.js 24.22.1、npm 10.9.2、VitePress 1.6.4、Playwright Core 和本机 Chrome。原始文件位于 imports。测试期间新增的临时课程和附件已清理。

| 实际执行 | 结果 |
| --- | --- |
| `.\handbook.cmd test` | 2 组测试通过。比对 YAML 之后的 Markdown 正文和原始 HTML 字节。覆盖预览、创建、排序、来源、附件复制、追加、新建独立 HTML、路径越界、同名冲突和缺失链接 |
| `.\handbook.cmd run check` | Vue 与 TypeScript 类型检查通过 |
| `.\handbook.cmd run build` | 生产构建通过，检查 dist 中的本地图表库和原始附件 |
| `start.bat` | 从未设置系统 Node 路径的 PowerShell 启动成功。测试时用 BROWSER=none 禁用自动打开窗口，再由 Playwright 打开 |
| `.\handbook.cmd run test:dev` | 通过。验证真实章节及临时五级课程，前后章节、相对图片、PNG、SVG、放大、Obsidian 链接、行内公式、时序图、Quiz、保存后的热更新和搜索更新 |
| `.\handbook.cmd run preview` 与 `.\handbook.cmd run test:preview` | 静态预览和真实课浏览器回归通过。Windows Get-NetTCPConnection 确认开发端口 5173 和预览端口 4173 均只绑定 127.0.0.1 |

两个浏览器环境均验证了根地址进入章节、返回首页再进入、四级树与键盘折叠记忆、17 个 H2、右栏滚动定位、4 张 Mermaid 流程图、2 个 KaTeX 公式、6 个折叠答案、代码高亮和实际读取剪贴板、三种宽度、侧栏隐藏、深浅主题、学习状态、收藏、最近阅读、刷新恢复位置、原件沙箱、参数模拟、中文/英文/函数名检索、搜索结果定位、390px 手机视口无横向溢出。桌面检查使用过 1280、1366、1440px 宽度。

HTML 原件和归档的 SHA-256 均为 `4280EE1CB0DFDA1C3B25585DAF826BD018E9088786F0945976DA53471C6A6B76`。正文中的原代码和说明按输入保留，未执行原课程涉及的训练和测试脚本。

离线测试通过浏览器请求拦截仅允许当前本机站点，未发现核心阅读功能发起站外请求。没有物理断网、真机移动端、其他浏览器、Obsidian 客户端、公网部署或系统主题实时切换测试。没有尝试直接双击 dist 的 HTML 使用完整功能。独立 HTML 的自定义脚本不会在预览中执行。
