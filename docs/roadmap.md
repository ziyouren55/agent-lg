# 路线图

> 活文档。当前阶段在最上面，完成的阶段移到 `changelog.md`。
>
> Phase 0（脚手架）已完成，不再赘述——查 `git log` 与 `changelog.md` 早期条目。
> Phase 1 实际落地的范围跟原计划有出入，本文以"实际做了什么"为准；原计划里
> 漏掉的 reflection 节点重新调度到 Phase 2A 主线。

## Phase 1 —— 核心图 + 单模式（已完成）

LangGraph 上最小 ReAct 循环。一个 LLM、一组内置工具表、内存 checkpointer、CLI 入口。

- [x] `agent_lg.llm.factory.create_chat_model` —— OpenAI 兼容工厂，唯一允许 import `ChatOpenAI` 的位置
- [x] `agent_lg.config.Settings` —— pydantic-settings 加载 `.env`
- [x] `agent_lg.errors.{AgentError, ConfigError, ToolError}` —— 类型化异常
- [x] `agent_lg.graphs.state.ReactState` —— 仅 `messages` 一个字段（OpenAI function calling 协议自带 tool_calls / ToolMessage）
- [x] `agent_lg.graphs.react.build_react_graph(llm, tools, checkpointer=None, system_prompt=None)` —— `agent + ToolNode` 两节点 + `tools_condition` 路由
- [x] 5 个内置工具：`read_file` / `write_file` / `glob_search` / `run_shell` / `web_search`
- [x] `task_write` 工具：LLM 自管长任务步骤清单（CC TodoWrite 对标）
- [x] System prompt：路径规范 / 调用规范 / 回答规范 / 任务节奏（B 档默认 prompt）
- [x] CLI：`uv run agent-lg "<prompt>"` oneshot + `uv run agent-lg`（无参 → REPL）
- [x] CLI 渲染：Rich Panel 按 step 分组（thinking / tool_call / tool_result / answer / 📋 任务清单）；`Renderer.finalize()` 折叠 task_write 面板；Ctrl+C 双击退出 + 取消时合成 `[CANCELLED]` ToolMessage 保 OpenAI 协议

**原计划但本阶段未做、降级到后续 phase 的**：

- ~~`reflect_or_finish` 节点~~ → 升级到 **Phase 2A** 主线
- ~~`ToolRegistry` + `ToolSpec` schema~~ → 推迟，理由见 `mydocs/architecture.md`（当前 LangChain `BaseTool` 够用）
- ~~Logger 模块~~ → backlog（见 `todo.md`）

## Phase 1.5 —— 基础设施收敛（下一步，可选小步）

不阻塞 Phase 2，但是 Phase 2 与未来前端形态的共同前置工作。也是当前 CLI
观感跟 CC 差距最容易补的部分。

- [ ] **Rich 信息密度收敛**：工具调用单行化、thinking 默认折叠、`--debug` 开关展开、answer 套 `rich.markdown.Markdown`、代码块 pygments 高亮、task_write 面板用 `rich.live.Live` 原地刷新
- [ ] **runtime 上提**：抽 `agent_lg.runtime.run_turn(app, messages) -> AsyncIterator[dict]`，CLI oneshot / REPL 都调它；`InputSource` Protocol 把 stdin 与未来 Web/TUI 输入抽象掉
- [ ] **取消机制最终方案**：把 SIGINT 路径背后的取消语义抽成 `CancellationToken`，CLI 用 SIGINT 触发它、未来 Web/TUI 用别的事件源触发它；落实节点级 cancel（langgraph interrupt vs. asyncio.Event 的最终选择）

## Phase 2 —— Agent 能力扩展

Phase 1 的 ReAct 循环靠 LLM 自觉跳出，缺**元认知**与**任务委派**两层。
Phase 2 拆成两个子阶段，2A / 2B 都是主线；做完 Phase 2 即视为 agent 部分阶段性完成，
切换到 Phase 3 上下文工程。

### Phase 2A —— Reflection 节点

补 Phase 1 漏掉的"agent 卡住自检"能力。**关键设计点**（实施前还要写专门的 spec）：

- 触发分两类：**规则可判的硬信号**（同工具同参数连续失败 N 次 → 直接注入 hint message，0 LLM call）与**语义判断的软信号**（无进展徘徊、任务漂移、临近 recursion limit → reflect 节点 LLM 自评，结构化输出 verdict）
- LLM reflect 节点用 `with_structured_output(ReflectionVerdict)`，verdict 含 `judgment / reasoning / suggested_action / hint_message`，根据 `suggested_action` 走 `continue / inject_hint / force_finish` 三个分支
- 默认隐藏 reflection 输出（agent 内部独白），`--debug` flag 才渲染成 dim 颜色 panel
- reflect 节点自身要有 hard limit（同一轮最多触发 N 次），防 reflect → agent → reflect 循环
- slash command `/reflect` 让用户在 REPL 里手动触发（可选）

### Phase 2B —— Subagent / Task 委派

对标 CC 的 Task tool：主 agent 把一段子任务委派给 worker agent 跑，worker 带
独立 messages 上下文窗口、独立工具白名单，跑完只把结果摘要返回给主 agent。

**为什么是 agent 层最重要的能力跃迁**：

- 解决"长链子任务把上下文撑爆"——主 LLM 看 5 条摘要而不是 50 条工具结果
- 单 agent → 层级 agent 的结构性突破，比 prompt / context 调参的边际收益高一个数量级
- 是 Phase 3 上下文工程的真正前置——subagent 把任务规模放大到 50-100 步级别后，
  token budget / 压缩策略 / NoteTool 这些事才有施展空间。先做 subagent，Phase 3
  的设计需求会更清晰

**实施前置**：

- Phase 1.5 runtime 上提（subagent 启停跟主 agent 节奏不一样，需要清楚的执行边界）
- Phase 1.5 cancel token 抽象（主 agent 取消时要级联取消所有 worker）

LangGraph 上的实现路径预计是 subgraph + 显式状态隔离。施工前要写 spec。

## Phase 3 —— 上下文工程 + 记忆分层

> Phase 2 完成后，agent 层主线告一段落，重心切到上下文 / 记忆基础设施。

参考 hello-agents 第 9 章：`ContextBuilder`、`NoteTool`、`TerminalTool`。
长程任务必须把上下文预算显式管起来——token budget 是资源、压缩 / 摘要 /
丢弃策略要显式化、不能在节点里 `messages.append(...)` 拍脑袋拼上下文。

预计内容（具体范围 Phase 2 完成后再 brainstorm）：

- **ContextBuilder**：每一步给 LLM 看的 context 不再是"全量 messages"，而是按预算挑选 + 压缩
- **NoteTool**：agent 主动把"重要发现"记到结构化 note 里，后续回看 note 而不是回看原始 messages
- **Memory 分层**：working memory（本轮）/ episodic memory（跨轮 / 同 thread）/ semantic memory（跨 thread，需要 embedding + vector store）
- **Subagent 摘要规范**：worker 跑完返主 agent 的摘要怎么写——这是 Phase 2B 与 Phase 3 的反向联动点

## Phase 4 —— MCP 与外部工具

接入 MCP server，让工具表可插拔。配套 `ToolRegistry` + `ToolSpec` schema
（Phase 1 推迟的那套）真正落地。

## Phase 5 —— 前端形态分层（CLI / TUI / Web）

详细方案与触发条件见 `todo.md` Backlog。核心思路：core（不动）→ runtime
（前端无关）→ frontends/{cli,tui,web} 三种壳共存。CLI / TUI 共享
`agent-lg run --ui {rich,textual}` 入口；Web 走独立 `agent-lg serve`
subcommand（进程模型不一样）。

## 待决设计问题

- **状态持久化**：什么时机把 `InMemorySaver` 换成 SQLite/Postgres checkpointer？Phase 5 Web 化时绕不开（多 session 维度的 thread_id 管理）；CLI 单进程现在不痛
- **工具授权模型**：每次调用都要授权，还是按工具种类（read / write / shell / network）做白名单？现在 `run_shell` 全开放靠 cwd jail 兜，真上生产前要决定
- **Reflection 触发阈值与 LLM 介入边界**：规则判 vs LLM 判的分界线、同轮 reflect 上限、verdict schema 的字段集——Phase 2A 实施前要先 brainstorm 出 spec
- **Subagent 边界**：worker 能不能再派 worker（递归层数）、worker 失败时主 agent 怎么处理、worker 工具白名单怎么传、摘要返回的字段集——Phase 2B 实施前要先 brainstorm 出 spec

## 不做的事（已论证决定砍掉）

- ~~多推理模式 react / plan / research 三种独立图~~ —— 原 Phase 2 计划。**论证下来 task_write + reflection + subagent 三件套大概率覆盖**：plan 模式被 task_write 弱化覆盖；research 模式被 subagent 委派覆盖。如果真出现"必须独立编译一张图"的需求再重启，否则不做
- ~~Plan-Exec 独立节点（先 plan 后 exec 的固化范式）~~ —— 同上。task_write 已经是 plan-exec 的弱化实现，且边做边规划比固化 plan 更适合实际任务的不确定性

> 详细架构推演见 `mydocs/architecture.md`（本地不追踪）。
