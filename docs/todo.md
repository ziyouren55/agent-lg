# TODO

> 进行中的任务。完成的条目移到 `changelog.md`。

## 当前

- [ ] 写 Phase 1 架构（用户）—— 在 `mydocs/architecture.md` 里把状态形态、节点边界、取消机制等具体决策填实
- [ ] 决定：`agent-lg` 这个 script 入口先留着还是 Phase 1 有内容了再加？

## 下一步（Phase 1 准备）

- [x] 在 `src/agent_lg/state/` 里草拟 `AgentState` TypedDict —— 已实现 `agent_lg/graphs/state.py:ReactState`，仅 `messages` 一个字段（OpenAI function calling 协议自带 tool_calls / ToolMessage）。`AgentState` 多字段方案推迟到 Phase 2 plan / research 模式
- [x] 在 `src/agent_lg/llm/` 里草拟 `LLMClient` 工厂 —— 已实现 `create_chat_model`，直接返回 `BaseChatModel`，不包 Protocol
- [x] 选定前 3 个内置工具，写它们的 spec（暂不实现）—— 改为：先做第一个 `read_file`，已实现并测过
- [x] ToolRegistry + ToolSpec schema —— 实选 LangChain `@tool` + `BaseTool`（事实标准 OpenAI function calling），自写 `ToolSpec` 推迟到 Phase 2 真出现 `kind / auth_level` 需求时再说
- [x] ReAct 图 —— 已实现 `build_react_graph(llm, tools)`，`ToolNode` + `tools_condition` 最小循环

## Phase 1 step 3（已完成）

- [x] CLI 入口：`uv run agent-lg "prompt..."` + argparse + streaming 渲染 —— 已实现 `agent_lg/cli/{main,oneshot,repl,slash,render}.py`，含 REPL 跨轮记忆 + Ctrl+C 双击退出 + 取消时合成 [CANCELLED] ToolMessage
- [x] 第 2 个内置工具：`run_shell` —— 见 changelog 2026-05-29（最小化，增强项见 Backlog）
- [x] 第 3 个内置工具：`web_search` —— 见 changelog 2026-05-29

## Phase 1 step 4（下一步）

- [x] 工具集扩展（part 1）：`write_file` / `glob_search`
- [x] 工具集扩展（part 2）：`run_shell` —— 已实现（最小化，增强项见 Backlog）
- [x] 工具集扩展（part 2）：`web_search` —— 已实现，见 changelog 2026-05-29
- [ ] CLI：把硬编码的 `BUILTIN_TOOLS` 切到 `ToolRegistry`（一旦后者落地）
- [ ] CLI：考虑加 `--tools` 白名单参数控制本次开放给 LLM 的工具集
- [x] ReAct 图接入 system prompt —— 见 changelog 2026-05-30
- [x] task_write 工具：LLM 自管长任务步骤清单 —— 见 changelog 2026-05-30

## Backlog

- [ ] 取消机制最终方案（见 `mydocs/architecture.md` § 横切关注点）—— SIGINT 路径已收口，参 changelog 2026-05-28 Fix；剩余 work 归 langgraph 节点级 cancel
- [ ] Logger 选型（stdlib `logging` / structlog / rich.console）
- [ ] 配置加载策略 —— env 与 pyproject 的合并方式
- [ ] UX：用户回车后到 LLM 第一个 panel 之间没有"收到"提示，体感像卡死。候选方向：进 LLM 前先 `console.print("[dim]思考中…[/dim]")` 一行兜底；或用 rich `Live` 起 spinner 至第一个事件到达。取消后再发问的"消化 [CANCELLED] ToolMessage"延迟也属于这同一类问题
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
- [ ] Reflection 节点：检测连续无进展（同样的工具调用、同样的失败）触发自检
- [ ] 递归限制兜底：捕获 GraphRecursionError 包成友好消息
- [ ] 动态 system prompt：把 cwd / git status / CLAUDE.md 拼到 prompt 头部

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
