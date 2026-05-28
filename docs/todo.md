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
- [ ] 第 2 个内置工具：`run_shell`（这时候 `ToolSpec` 的 `kind` / `auth_level` 设计价值才会出来）
- [ ] 第 3 个内置工具：`web_search`

## Phase 1 step 4（下一步）

- [x] 工具集扩展（part 1）：`write_file` / `glob_search`
- [ ] 工具集扩展（part 2）：`run_shell` / `web_search`
- [ ] CLI：把硬编码的 `BUILTIN_TOOLS` 切到 `ToolRegistry`（一旦后者落地）
- [ ] CLI：考虑加 `--tools` 白名单参数控制本次开放给 LLM 的工具集

## Backlog

- [ ] 取消机制最终方案（见 `mydocs/architecture.md` § 横切关注点）—— SIGINT 路径已收口，参 changelog 2026-05-28 Fix；剩余 work 归 langgraph 节点级 cancel
- [ ] Logger 选型（stdlib `logging` / structlog / rich.console）
- [ ] 配置加载策略 —— env 与 pyproject 的合并方式
- [ ] UX：用户回车后到 LLM 第一个 panel 之间没有"收到"提示，体感像卡死。候选方向：进 LLM 前先 `console.print("[dim]思考中…[/dim]")` 一行兜底；或用 rich `Live` 起 spinner 至第一个事件到达。取消后再发问的"消化 [CANCELLED] ToolMessage"延迟也属于这同一类问题
- [ ] 工具契约：`write_file` 对空 content 的语义。手测发现让 LLM 写 100KB 大字符串时，模型一次输出不下，会反复发空 content 的 write_file 自陷循环（schema validation 在当前 ChatOpenAI 路径下宽松，没拦下来）。候选：write_file 拒空 content 抛 ToolError 让模型早死心；或 docstring 里加"分段拼接后一次性写入"的强 hint。需要决定到底允不允许写 0 字节文件
