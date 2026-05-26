# 路线图

> 活文档。当前阶段在最上面，完成的阶段移到 `changelog.md`。

## Phase 0 —— 脚手架（当前）

**目标**：项目骨架就位、LangGraph + LLM 端到端跑通、设计文档框架建好。

- [x] uv 项目初始化、依赖锁定
- [x] CLAUDE.md + docs/ 骨架
- [x] `examples/hello_graph.py` 冒烟测试通过
- [x] 拆分 `docs/`（追踪）与 `mydocs/`（本地）
- [ ] 在 `mydocs/architecture.md` 写出第一版架构（owner：用户）
- [ ] 决定取消机制（LangGraph interrupt vs. 外部注入 token）

## Phase 1 —— 核心图 + 单模式

LangGraph 上最小 ReAct 循环。一个 LLM、一个小工具表（3-5 个内置工具）、内存 checkpointer。

- [ ] `agent_lg.llm.client` 工厂（OpenAI 兼容）
- [ ] `agent_lg.tools.registry` + `ToolSpec` schema
- [ ] 3 个内置工具：`read_file`、`run_shell`、`web_search`（占位即可）
- [ ] 状态 schema + reducer
- [ ] ReAct 图：`plan → act → observe → reflect_or_finish`
- [ ] CLI 入口：`uv run agent-lg "<task>"`

## Phase 2 —— 多模式推理

参考 agent-test 的形态：`react` / `plan` / `research`。每种模式是独立编译的图，用户通过 flag 或 env 切换。

## Phase 3 —— 上下文工程

参考 hello-agents 第 9 章：ContextBuilder、NoteTool、TerminalTool。长程任务必须把上下文预算显式管起来。

## Phase 4 —— MCP 与外部工具

接入 MCP server，让工具表可插拔。

## Phase 5 —— Web / IDE 入口

CLI 在前期够用。后续考虑 WebSocket server，可能配 TUI。

## 待决设计问题

- 取消机制：用 LangGraph 原生 `interrupt`，还是给每个节点注入一个 `asyncio.Event`？
- 状态持久化：什么时机把 `InMemorySaver` 换成 SQLite/Postgres checkpointer？
- 工具授权模型：每次调用都要授权，还是按工具种类（read / write / shell / network）做白名单？
- agent-test 那套 EventBus 模式有多少能照搬过来？LangGraph 的 stream events 可能已经够用。

> 详细推演见 `mydocs/architecture.md`（本地不追踪）。
