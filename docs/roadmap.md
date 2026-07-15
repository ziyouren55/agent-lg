# 路线图

> 活文档。当前阶段在最上面，完成的阶段移到 `changelog.md`。
>
> Phase 0（脚手架）已完成，不再赘述——查 `git log` 与 `changelog.md` 早期条目。
> Phase 1 实际落地的范围跟原计划有出入，本文以"实际做了什么"为准；原计划里
> 漏掉的 reflection 节点重新调度到 Phase 2A 主线，已完成。
>
> **当前位置**:Phase 1 + Phase 1.5 + Phase 2A + Phase 2B + Phase 2B.1 + Web 壳 Phase 1 + MCP(CLI/web)+ **Skill 系统 MVP** 已完成,**下一步进 Phase 3(上下文工程 + 记忆分层)**——施工前先 brainstorm 出 spec。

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

## Phase 1.5 —— 基础设施收敛（已完成）

不阻塞 Phase 2，但是 Phase 2 与未来前端形态的共同前置工作。也是当前 CLI
观感跟 CC 差距最容易补的部分。详见 changelog.md 2026-05-31 的 4 条记录。

- [x] **Rich 信息密度收敛**：工具调用单行化、thinking 默认折叠 + `/debug` 热切、answer 套 `rich.markdown.Markdown` + 代码块 pygments 高亮、task_write 面板用 `rich.live.Live` 原地刷新
- [x] **runtime 上提**：已抽 `agent_lg.runtime.run_turn`，CLI oneshot / REPL 都改用它走同一条路径
- [x] **`InputSource` Protocol**：已落 `agent_lg.cli.{input_source,stdin_source}`，REPL 主循环用 `asyncio.wait` 双等待 turn 与 cancel_event；前端可替换（未来 TUI / Web 用别的 InputSource 实现）
- [x] **取消机制最终方案**：已落 `agent_lg.runtime.cancellation.CancellationToken`（薄包装 `asyncio.Event`） + sentinel 兜底 + ContextVar 传递；REPL `_request_cancel` 集中点同时 cancel token + task；SIGINT handler 经 `_request_cancel` 派发。Subagent 级联取消（token 树）留待 Phase 2B

## Phase 2 —— Agent 能力扩展

Phase 1 的 ReAct 循环靠 LLM 自觉跳出，缺**元认知**与**任务委派**两层。
Phase 2 拆成两个子阶段，2A / 2B 都是主线；做完 Phase 2 即视为 agent 部分阶段性完成，
切换到 Phase 3 上下文工程。

### Phase 2A —— Reflection 节点（已完成）

补 Phase 1 漏掉的"agent 卡住自检"能力。spec 已落 `mydocs/specs/2026-05-30-reflection-design.md`（本仓不追踪），施工见 changelog 2026-05-30；治本修复见 changelog 2026-05-31 第一条与 `mydocs/specs/2026-05-31-reflection-minimal-fix-design.md`。

**实际落地形态**（设计讨论后跟最初草稿有出入，以这版为准）：

- 触发：3 条事件规则（连续工具失败 / 重复 args / 临近 recursion limit）—— 周期触发被废；最初的 `_finishing_*` 两条规则在 2026-05-31 最小修复里被砍掉，现在 reflect 是纯 final-time 复审者
- verdict：`with_structured_output(ReflectionVerdict, include_raw=True)`，2 个 action（`continue` / `force_finish`）—— 最初的 `inject_hint` 在 2026-05-31 最小修复里被砍掉（mid-stream SystemMessage 写入会污染 chat protocol）
- 解析鲁棒性：`include_raw=True` 兜底 `OutputParserException` / `parsed=None` / `parsing_error`，降级成 continue verdict 不抛异常
- 死循环防护：state 加 `reflection_count` 字段，同轮上限 N=2
- 拓扑：`route_after_reflect` 无条件 → END（continue 放行 final / force_finish 写新 AIMessage 覆盖之），call_llm 入口加断言防御未来谁加新规则又把 final 喂回来
- 渲染：reflect 节点 100% 纯函数写 `reflection_events` 到 state，PanelRenderer 在 `/debug on` 模式监听 `on_chain_end` 渲染 dim panel
- `/reflect` slash command：不做（推到 backlog）

### Phase 2B —— Subagent / Task 委派(已完成)

对标 CC 的 Task tool:主 agent 通过 `spawn_subagent(agent_name, prompt)` 工具把一段子任务委派给 worker agent 跑,worker 带独立 messages 上下文、独立工具白名单(allowed_tools 过滤)、独立 recursion 预算、独立 checkpoint,跑完把结果 XML `<task_result>` 摘要返给主 agent。首版内置 `researcher`。

**实际落地形态**(详见 changelog 2026-07-09):

- 分支 A(`run_agent_stream` 抽取):`run_turn` 内核抽出,executor 复用同一循环跑子 graph,recursion / cancel 语义与主 turn 对齐
- 分支 B(`CancellationToken.spawn_child()`):父子 token 树 + WeakSet + sentinel;父 cancel 广播到子,子 cancel 不牵连父
- 分支 C(subagent 主功能):`agents/{spec,registry,builtin,executor}` + `tools/spawn_subagent.py` + CLI 装配 + renderer 分流(方式 D metadata 识别 + 单行摘要 + debug 展开)+ 3 集成测(e2e_flow / cancel_cascade / failure_matrix)+ 15 单测 + 手测清单 5 条
- **契约保证**:`spawn_subagent` 只在主 agent tools 里,executor 传给子 graph 的 tools 必然不含 spawn_subagent(集成测守护)
- **默认递归层数为 1**:default subagent tools 不含 spawn_subagent,子不能再派子

**非目标(不做)**:并发 subagent / 子 transcript 持久化 / model_override 切换 / resume-background —— 触发需求再启新 sprint

**遗留 backlog**(不阻塞合并):`wrap_tool` 双层在 subagent renderer 里产生 `↳ tool_name` 双显 —— UI 装饰性 bug,方案 C 变体施工 plan 已完整,根因笔记 `mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md`

### Phase 2B.1 —— REPL Resume（已完成）

REPL 支持跨进程会话恢复——重开进程时从 archive JSONL 加载上次会话继续对话,免手输 uuid。对齐 CC 的 `--resume` / `--continue` UX。走现成 archive JSONL 层 replay,零新持久层依赖(不引 SqliteSaver),checkpointer 仍 `InMemorySaver`,只是初始 state 灌了历史 transcript。

**实际落地形态**(详见 changelog 2026-07-09)：

- **archive 层三件套**：`sanitize.py`(孤儿 ToolCall 补 synthetic `ToolResult(cancelled)`)+ `lock.py`(fcntl.flock per-thread 独占,防两进程同 session 写冲突)+ `loader.py`(编排 查index → 加锁 → load → sanitize → 幂等落盘 → 返 LoadedSession)
- **CLI 层**：`session_picker.py`(prompt_toolkit Application,↑↓ Enter Esc/q/Ctrl+C)+ `resume.py`(resolver 三入口 by_prefix/by_picker/latest + apply_to_checkpointer + banner + list_sessions_command)
- **入口**：`agent-lg --resume [PREFIX]` / `-c` / `--sessions` + REPL 内 `/resume` / `/sessions` slash
- **Runtime / subagent 层**：零改动。aupdate_state 灌 transcript(operator.add reducer,空 checkpointer 上等价 seed),non-transcript 字段归零。subagent 天然不 resume,主 transcript 的 spawn_subagent Part 随主一起恢复
- **契约**：ensure_session 幂等接续水位;sanitize 落盘走 append_new 更新 index,二次 resume 无孤儿;锁 handle 挂 REPL 全程,`/resume` 切换先 acquire 新 → 再 release 旧;oneshot 不 resume(脚本化契约)
- **集成测**：`tests/integration/cli/` 3 条真跑 build_react_graph + InMemorySaver + ArchiveWriter(round_trip / orphan / lock_conflict);controller 手测 10 条 CLI 场景全绿

**关联**:
- Spec: `mydocs/specs/2026-07-09-resume-design.md`(本地不追踪)
- Plan: `mydocs/plans/2026-07-09-resume-plan.md`(本地不追踪)
- 手测清单: `mydocs/manual-tests/resume.md`(本地不追踪)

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
`agent-lg run --ui {rich,textual}` 入口；Web 走独立 subcommand（进程模型不一样）。

### Web 壳 Phase 1（已完成，2026-07-10）

Web 赛道先行落地。`agent-lg web` 起单进程 FastAPI + uvicorn，浏览器打开即用的
类 gpt 对话视图。做法是把现有前端无关 kernel(`run_agent_stream`)当第二个消费者：
后端 `src/agent_lg/web/`(frames → sse → channel → driver → routes → app)把
astream_events 翻译成语义帧走 SSE，前端 `frontend/`(vite+vue+pinia)极薄 switch
消费。逐 token 打字机、tool_call/result 卡片、subagent 嵌套卡片、侧边栏历史。
**web 与 CLI 共享同一份 archive 会话**(driver 复用 `run_turn` 落盘)。一版连接
驱动(断连即取消)。详见 changelog 2026-07-10 段。

- 唯一动核心:subagent 补 `tool_call_id`(`InjectedToolCallId`)建立父子语义边界
- 帧协议 + channel 接口按二版拆分形态设计,二版零返工
- 关联:spec `mydocs/specs/2026-07-10-web-shell-design.md`、plan `.../2026-07-10-web-shell-phase1-plan.md`(均本地不追踪)

### Web 壳 —— MCP 接入(形态① lifecycle task,已完成,2026-07-14)

Web 壳 Phase 1 遗留缺口③(MCP 未接入 web)收口。难点根因是 **Python MCP SDK 的 anyio
结构化并发契约**:`stdio_client` CM 的 enter/exit 必须同一 asyncio task。CLI 靠"一进程一
主 task"搭顺风车(代价:shutdown 要 shield 补丁),web 每请求一 task 照 CLI 逻辑硬塞必炸。
**形态① 根治**:每个 `McpClient` 一个专属常驻 `_lifecycle` task 托管连接(enter → park →
exit 全在该 task),把连接归属从隐式巧合变成显式稳定。web 的 MCP + graph 装配挪进 FastAPI
lifespan(uvicorn 真 loop);顺带拆掉 CLI 的 `asyncio.shield` 补丁。真 stdio MCP server 集成测
守护 anyio 契约(历史盲点——单元测 fake transport 逃过真 SDK)。详见 changelog 2026-07-14 段。

- 全进程共享一个 McpManager(对齐 opencode 实例级 / CC 进程级,单用户单进程塌缩为全局一份)
- turn 跨 task 借 session 调 `call_tool` 安全(anyio 只约束开关连接,不约束用连接)
- 非目标(留 backlog,形态①已铺路):懒加载、运行时 reload/enable/disable web 端点、Manager 并发启动
- 关联:spec `mydocs/specs/2026-07-14-mcp-web-lifecycle-refactor-design.md`、plan `.../2026-07-14-mcp-web-lifecycle-refactor-plan.md`、anyio 笔记 `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md`(均本地不追踪)

**Web 壳 Phase 2（未做，独立 plan）**:后台续跑(切走不中断)——channel 扩多订阅
broadcaster + `from_seq` 回放、runtime 长成 `SessionRuntime`(active/channels/tokens
三表)、routes 拆 `POST /api/chat`(fire-and-forget 202) + `GET /api/chat/stream`
(订阅+回放) + `POST /api/sessions/{id}/abort`、cancel 语义反转(断连不停只 abort 停)。
关键:不改帧协议、不改前端渲染、不改 sse.py 翻译(Q6'=C 的兑现)。

## Skill 系统（MVP 已完成，2026-07-14）

对标 Claude Code / opencode 的 Agent Skills:skill = 一份 `SKILL.md`(frontmatter `name`/`description` + markdown body + 可选携带脚本/资源),把"可复用的任务专属指令包"按需注入 agent。双入口:模型按 catalog 自动 invoke + 用户 `/skill <name>` 手动触发。核心 = **渐进披露**(catalog 常驻、body invoke 时才读盘)。详见 changelog 2026-07-14 段。

- 独立 `src/agent_lg/skills/` 子系统(spec/frontmatter/loader/registry/catalog)+ 元工具 `skill(name,arguments?)`(单个,description 承载 catalog)+ `/skill` slash。
- body 走 ToolResult + 进 prune 保护名单防截断;不碰静态 system prompt;与 subagent 正交。
- 磁盘分层发现(project/user)**兼容 `.claude/skills/`**——零成本复用 CC skill 生态(已实证)。
- MVP 非目标(backlog):context:fork / 权限规则 / allowed-tools 强制白名单 / 条件激活 paths / compact 存活 / catalog 预算截断 / shell 注入 / MCP 桥接 / 远程分发。
- 关联:spec `mydocs/specs/2026-07-14-skill-system-design.md`、plan `.../2026-07-14-skill-system-plan.md`(本地不追踪)。

## 待决设计问题

- **状态持久化**：什么时机把 `InMemorySaver` 换成 SQLite/Postgres checkpointer？Phase 5 Web 化时绕不开（多 session 维度的 thread_id 管理）；CLI 单进程现在不痛
- **工具授权模型**：每次调用都要授权，还是按工具种类（read / write / shell / network）做白名单？现在 `run_shell` 全开放靠 cwd jail 兜，真上生产前要决定
- **Reflection 触发阈值与 LLM 介入边界**：规则判 vs LLM 判的分界线、同轮 reflect 上限、verdict schema 的字段集——Phase 2A 实施前要先 brainstorm 出 spec

## 不做的事（已论证决定砍掉）

- ~~多推理模式 react / plan / research 三种独立图~~ —— 原 Phase 2 计划。**论证下来 task_write + reflection + subagent 三件套大概率覆盖**：plan 模式被 task_write 弱化覆盖；research 模式被 subagent 委派覆盖。如果真出现"必须独立编译一张图"的需求再重启，否则不做
- ~~Plan-Exec 独立节点（先 plan 后 exec 的固化范式）~~ —— 同上。task_write 已经是 plan-exec 的弱化实现，且边做边规划比固化 plan 更适合实际任务的不确定性

> 详细架构推演见 `mydocs/architecture.md`（本地不追踪）。
