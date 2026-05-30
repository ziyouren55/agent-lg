# TODO

> 进行中的任务。完成的条目移到 `changelog.md`。

## 当前

- [ ] 写 Phase 1 完成态架构（用户）—— `mydocs/architecture.md` 当前还是 Phase 1 推进早期的占位文档，要把状态形态、节点边界、CLI 渲染层、取消机制等已落定决策填实，并把 Phase 2A reflection 的设计草稿起出来

## Phase 1（已完成，归档至 changelog / roadmap）

- [x] LLM 工厂、Settings、ReactState、ReAct 图、5 个内置工具、task_write、system prompt、CLI（oneshot + REPL + Ctrl+C 双击退出 + task_write 折叠面板）—— 详见 `roadmap.md` Phase 1 段、`changelog.md`

## Phase 1.5 —— 基础设施收敛（下一步）

不阻塞 Phase 2，但是 Phase 2 与未来前端形态的共同前置工作。也是当前 CLI
观感跟 CC 差距最容易补的部分。详见 `roadmap.md` Phase 1.5 段。

- [ ] **Rich 信息密度收敛（PR 级，~1-2 天）**：
  - `rich.live.Live` 让 task_write 面板原地刷新而非堆叠（替换现有 finalize 折叠方案）
  - 工具调用收纳成单行（参数 hash + 关键字段，长 args 折叠）
  - thinking 默认折叠，`--debug` 开关展开
  - answer panel 套 `rich.markdown.Markdown` 渲染 Markdown + pygments 代码块高亮
- [ ] **runtime 上提（PR 级，~半天）**：抽 `agent_lg.runtime.run_turn(app, messages) -> AsyncIterator[dict]`，CLI oneshot / REPL 都调它；为后续 TUI / Web 化做准备。**对 CLI 测试也是净改善**（现在还要 mock 一堆 cli 内部逻辑）
- [ ] **`InputSource` Protocol**：把 stdin 与未来 Web/TUI 输入抽象掉
- [ ] **取消机制最终方案**：抽 `CancellationToken`；CLI SIGINT 触发它，未来 Web/TUI 用别的事件源；落实节点级 cancel（`langgraph interrupt` vs. `asyncio.Event` 的最终选择）

## Phase 2A 准备 —— Reflection 节点设计

施工前要先有 spec。先列设计待办，不写施工任务。

- [ ] 写 `mydocs/specs/YYYY-MM-DD-reflection-design.md`，覆盖：
  - 触发分类：硬信号（同工具同参数 N 次失败 → 注入 hint，0 LLM call）vs 软信号（无进展 / 任务漂移 / 临近 recursion limit → reflect 节点 LLM 自评）
  - `ReflectionVerdict` 结构化 schema：`judgment / reasoning / suggested_action / hint_message`
  - 触发阈值（同工具同参数几次算硬信号？周期性触发间隔多少步？同轮 reflect 上限？）
  - 图结构：`agent → [stuck_detector] → tools / reflect / END`，reflect 自身回 agent
  - 状态：是否加 `reflection_count` 字段（or 用 messages 末段重算，纯函数）
  - 渲染：默认隐藏 vs `--debug` 显示（要不要让用户看到 agent 的"自省"对体感有正面价值？）
  - slash command `/reflect` 是否做（用户主动触发）
- [ ] 完成 `递归限制兜底` 与 reflection 联动设计（临近 recursion limit 强制走 reflect 节点决定收尾还是继续）

## Backlog

- [ ] Logger 选型（stdlib `logging` / structlog / rich.console）
- [ ] UX：用户回车后到 LLM 第一个 panel 之间没有"收到"提示，体感像卡死。候选方向：进 LLM 前先 `console.print("[dim]思考中…[/dim]")` 一行兜底；或用 rich `Live` 起 spinner 至第一个事件到达。取消后再发问的"消化 [CANCELLED] ToolMessage"延迟也属于这同一类问题（这条 Phase 1.5 Rich 信息密度收敛时一起带掉）
- [ ] 工具契约：`write_file` 对空 content 的语义。手测发现让 LLM 写 100KB 大字符串时，模型一次输出不下，会反复发空 content 的 write_file 自陷循环（schema validation 在当前 ChatOpenAI 路径下宽松，没拦下来）。候选：write_file 拒空 content 抛 ToolError 让模型早死心；或 docstring 里加"分段拼接后一次性写入"的强 hint。需要决定到底允不允许写 0 字节文件
- [ ] `run_shell` 增强项（phase 1 故意不做，留待真出现需求时再上）：
  - **持久化 shell session**：跨调用持续 `cd` 与环境变量（对标 Claude Code Bash tool 行为）。需要起 master shell + PTY/pipe 长连接 + prompt 边界探测，是大工程，不在 phase 1 范围
  - **后台模式**：`run_in_background=true` 跑长任务，配套 `BashOutput`-类工具读增量
  - **流式输出**：实时回传 stdout 而非攒到结束才一次性返回，需先做 streaming renderer
  - **stdin 输入**：当前总是 DEVNULL；如果出现真实 case（交互式 prompt 等），加 `input` 参数
  - **shell 选择**：当前固定 `/bin/sh`；可选项是允许走 `bash` / `zsh`（如要保 brace expansion / `[[ ]]` 等 bash 特性）
  - **危险命令拦截 / 白名单**：当前全开放，靠 cwd jail + 用户审批兜；如果接入真实生产环境再考虑
  - **Windows 适配**：当前仅 Unix；Windows 上要换 cmd.exe / pwsh.exe 路径，且 SIGTERM/SIGKILL 信号语义不同
- [ ] `web_search` 增强项（phase 1 故意不做）：
  - **多搜索源 fallback**：Tavily 不可用时降级 SerpApi / DuckDuckGo
  - **全文模式**：`fetch_full_page=True`，配合未来的 `web_fetch` 工具
  - **搜索语言 / 地区参数**：`gl` / `hl` 控制结果语言
  - **结果缓存**：同一 query 短时间内不重复调 API（TTL cache）
- [ ] 动态 system prompt：把 cwd / git status / CLAUDE.md 拼到 prompt 头部
- [ ] 前端展示分层与多形态共存（CLI / TUI / Web）—— 长期方向。Phase 1.5 / Phase 5 的展开版，触发条件：现有 CLI 信息密度收敛后仍觉差 CC 一截，或要做远程访问 / 多人共享 session
  - **目标分层**：core（不动）→ runtime（前端无关，待抽 `run_turn` + `CancellationToken` + `InputSource` Protocol）→ frontends/{cli,tui,web} 三种壳共存
  - **现状盘点**：`Renderer` Protocol 已就位（`cli/render.py`），是干净的；耦合点剩三处——`oneshot.py`/`repl.py` 直接拼 `astream_events` 入参（待上提到 runtime）、Ctrl+C 取消绑死 SIGINT（Web 端没 SIGINT，需抽 cancel token）、stdin 输入和 REPL 主循环揉在一起（待抽 `InputSource`）
  - **Rich 还能榨的（不切 TUI 也能做，~1-2 天，先做这步）**：见 Phase 1.5 Rich 信息密度收敛
  - **必须 Textual 才能做的**：窗口缩放自动 reflow（Rich stream 模式本质做不到，它不持有画布）、整屏分区布局（顶部对话 + 底部输入 + 侧栏任务面板各自独立滚动）、自定义键位（Ctrl+R 历史搜索 / Tab 补全）、可滚动历史 + 不动的"当前回合"区。迁移成本 ~1 周
  - **Web 是另一条赛道**：不是"匹配 CC"是"超越终端"——真 Markdown 渲染、嵌图 / Mermaid、可点击工具调用 trace、多人共享 session 才值得上 Web。Chainlit 直接吃 `astream_events` 1-2 天能搭原型，但前置要先抽 runtime + cancel token + session 维度的 thread_id 管理 + 持久化 checkpointer（InMemorySaver → SQLite/Redis）
  - **进程模型注意**：CLI/TUI 是"一进程跑完就退"，Web 是"常驻服务多并发 session"。所以入口该拆 `agent-lg run --ui {rich,textual}`（CLI/TUI）和 `agent-lg serve`（Web）两个 subcommand，而不是 `--ui web` 一个参数糊过去
  - **推荐节奏**：先把 Rich 信息密度收敛做掉（Phase 1.5），同时把 runtime 上提（Phase 1.5）。Textual 等 Rich 榨干后还觉得不够再上；Web 等真出现"远程访问"/"多人共享"信号再上

## 长期架构约束（"基础型 Agent" 红线）

> 项目目标是做基础型 Agent —— 核心层通用，领域能力靠 prompt + 工具表 + profile 切换实现。
> 现在不做 profile 系统（YAGNI），但所有新特性都不能引入新的领域绑定，否则未来转型成本会累积。

**核心层（`src/agent_lg/{graphs,prompts,tools,state}`）禁止引入领域专用字段或硬编码：**

- **state 字段必须是通用的**（messages / todos / memory / ...）—— 不能有 `code_changes`、`tickets`、`documents` 等领域字段
- **工具 schema 的参数必须是通用类型**（str / list[str] / int / ...）—— 不能有 `target_file`、`customer_id` 等领域语义参数
- **prompt 内容可以是领域特定的**（当前 `prompts/react.py` 偏 code agent），但 **prompt 文件本身可替换**（`build_react_graph(system_prompt=...)` 已支持）
- **图节点不能 `import` 具体工具** —— 工具通过 `tools` 参数注入（已就位）
- **CLI 等入口层可以绑定具体 profile**（如 `cli/oneshot.py` 直接 import `BUILTIN_TOOLS`），这是入口层职责，不是核心层污染

**已知的轻度绑定，不必现在还，做对应特性时顺手清掉：**

- `prompts/react.py` 硬编码 5 个工具名 —— 等做"动态 system prompt 拼装"时根据 `tools` 参数生成工具段，自动解决
- `cli/oneshot.py:20` 硬编码 `BUILTIN_TOOLS` —— 等真有第二个 profile 需求时加 `--profile` 参数

**触发"领域插件化"的真实信号（出现任一即可启动 profile 系统设计）：**

- 出现第二组工具集（非代码场景，如客服 / 研究 / 数据分析）
- 出现需要领域专用 state 字段的特性（一时拼不进 messages / todos / memory）
- 用户明确要求跨领域复用同一份核心代码
