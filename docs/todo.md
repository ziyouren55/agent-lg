# TODO

> 进行中的任务。完成的条目移到 `changelog.md`。

## 当前 —— MCP 集成（Plan A 已完，B/C 待做）

Spec：`mydocs/specs/2026-07-06-mcp-integration-design.md`（31 条决策收口）
Plan A：`docs/superpowers/plans/2026-07-06-mcp-integration-plan-A.md`（已交付，14 commits 在 `feat/mcp-integration` 分支，未合并）

**Plan A 已完（2026-07-07 changelog）**：`src/agent_lg/mcp/` 子系统内核就绪 —— types / config / adapter / transport / lifecycle / logs / reconnect / client 全部到位，76 个单元测过，`mcp/__init__.py` 收口 9 个 public 符号。

**下一步施工**：

- [ ] **Plan B —— 装配 & CLI 接入**（对应 spec §8 Step 6-11，约 2-3 天）
  - Step 6：`mcp/manager.py` — `McpManager` 聚合多 `McpClient`，并行 `start(progress_cb)` / `stop()` / `reload` / `disable` / `enable` / `list_servers` / `tail_logs`
  - Step 7：`tools/mcp_source.py` + `tools/assembly.py` 分组 wrap timeout 改造（内置+RAG 一组，MCP 逐个按 per-server timeout）
  - Step 8：CLI 集成 — `--no-mcp` / `--mcp-config` / `--mcp-debug` argparse flag、REPL banner Rich Live tick、oneshot try/finally 保证 `manager.stop()`
  - Step 9：`cli/slash_mcp.py` — `/mcp` / `reload` / `enable` / `disable` / `logs` 命令
  - Step 10：Renderer 集成 — `_format_tool_call_summary` 加 MCP 通用摘要分支 + `[MCP <server>]` 错误前缀
  - Step 11：`Settings` 新增 `mcp_enabled` / `mcp_timeout_default_sec` / `mcp_debug` + `.env.example` 补对应说明
- [ ] **Plan C —— 集成测试 & 文档**（对应 spec §8 Step 12-13，约 1 天）
  - `tests/integration/mcp/test_filesystem_e2e.py` — 起真 `npx -y @modelcontextprotocol/server-filesystem`，`skipif(shutil.which("npx") is None)`；跑 connect → list_tools → call read_file → cancel → disconnect 完整链
  - 手测清单 10 条（spec §6.3）
  - README 加 MCP 使用段 + `docs/changelog.md` 补条目
- [ ] **Plan A 遗留的 Minor findings**（Plan B 施工时顺手清）：
  - `mcp/lifecycle.py:84,86` — `get_event_loop().time()` → `get_running_loop().time()`
  - `mcp/lifecycle.py:85` — `_wait_until_gone(timeout_ms=0)` 仍会 sleep 20ms 一次（untested edge）
  - `mcp/lifecycle.py:49` — `_is_alive` 只 catch `NoSuchProcess`，`psutil.AccessDenied` 未兜（破坏"不 raise"契约）
  - `mcp/config.py:106` — `_expand_env_in_config_dict` 用裸 `dict` 注解
  - `mcp/config.py:32-38` — `_USER_CONFIG_PATH` 从常量改成函数（为 test monkeypatch，语义等价，可保留）
  - `tests/unit/mcp/test_adapter.py:130` — test 侧 `dict[str, Any]` 与生产 `dict[str, object]` 不一致（cosmetic）
  - `mcp/transport.py` — `dict(config.env) or None` 让空 dict 变继承父环境（默认合理，如需 empty-env 显式化再改）
- [ ] **Plan A 明确延期的装配项**（Plan B 消化）：
  - `reconnect_with_backoff` 尚未在 `McpClient.connect` 里装配 —— Plan B 的 `McpManager` 或 client 侧决定何时驱动重连
  - Roots/list capability handler 未注册（filesystem server 不用也能跑；若要做安全边界，在 client 或 manager 层加）
  - `McpClient.disconnect()` 保留 `status` last-known 状态；Plan B 的 `McpManager` 若要区分"clean disconnect"独立态需自己扩

## 上一 phase —— Phase 2B 准备：Subagent / Task 委派

施工前要先有 spec。先列设计待办，不写施工任务。

- [ ] 写 `mydocs/specs/<日期>-subagent-design.md`：worker 边界设计——
  - 状态隔离：worker 用独立 messages，主 agent 只看摘要返回
  - 工具白名单：worker 启动时主 agent 指定可用工具子集（不是全继承）
  - 取消级联：主 agent 取消时 cancel token 树自动级联到所有 worker（Phase 1.5 cancellation 已留出钩子）
  - 摘要协议：worker 跑完返主 agent 的字段集（这是 Phase 2B 与 Phase 3 ContextBuilder 的反向联动点）
  - 递归层数：worker 能不能再派 worker？建议 1 层先，真出现需求再放
  - 失败处理：worker 跑挂了主 agent 怎么处理（异常继续 / 摘要里带错误标记 / 重启 worker）
  - LangGraph 落地形态：subgraph + `compile().as_node()` vs. 独立 graph instance + 显式调用——决策依据是状态隔离强度
- [ ] 写 Phase 1 + Phase 1.5 + Phase 2A 完成态架构（用户）—— `mydocs/architecture.md` 当前还是 Phase 1 推进早期的占位文档，要把状态形态、节点边界、CLI 渲染层、runtime 抽象、cancellation 模型、reflection 节点（含 2026-05-31 最小修复后的 final-time reviewer 形态）都填实

## Backlog（不紧急，出现具体需求再做）

- **wire overhead 显式建模**：2026-07-06 补齐 tool schema + system prompt 后 e2e 观测到剩余 ~800 tokens 偏差，来自 Anthropic wire 包装（tool 定义 provider-specific 编码、message envelope、metadata）。这是固定 overhead 不随对话放大，未纳入 calibration（乘法系数会在长对话下过头）。如未来引入 subagent（不同 tools 白名单、每 worker 一份 system prompt）导致 wire overhead 显著且波动 —— 考虑给 estimate 加 `wire_overhead_tokens: int = 0` 加法项，e2e 阈值可从 25% 收紧到 10% 以内。**(2026-07-07 更新)** 原文提到的"tools_schema_text 在 pick_split_point 内部还透传是 Task 1 遗留"已在 `424797e` 清掉；剩余 backlog 只剩 wire_overhead 显式加法项一件事。

## Phase 1（已完成，归档至 changelog / roadmap）

- [x] LLM 工厂、Settings、ReactState、ReAct 图、5 个内置工具、task_write、system prompt、CLI（oneshot + REPL + Ctrl+C 双击退出 + task_write 折叠面板）—— 详见 `roadmap.md` Phase 1 段、`changelog.md`

## Phase 1.5（已完成，归档至 changelog / roadmap）

- [x] **Rich 信息密度收敛**：task_write 走 rich.live 原地刷新；工具调用单行化；thinking 默认折叠 + /debug 热切；answer Markdown + 代码高亮
- [x] **runtime 上提**：已落 `agent_lg.runtime.run_turn`，CLI oneshot / REPL 都改用它；CLI 测改 mock run_turn
- [x] **`InputSource` Protocol**：已落 `agent_lg.cli.input_source` + `StdinInputSource`，REPL 主循环 asyncio.wait 双等待 turn 与 cancel_event
- [x] **取消机制最终方案**：已落 `agent_lg.runtime.cancellation.CancellationToken`（薄包装 `asyncio.Event`） + sentinel 兜底 + ContextVar 传递；REPL `_request_cancel` 集中点同时 cancel token + task；SIGINT handler 经 `_request_cancel` 派发。Subagent 级联取消（token 树）留待 Phase 2B

## Phase 2A —— Reflection 节点 + prune-context（已完成，归档至 changelog / roadmap）

- [x] 写 `mydocs/specs/2026-05-30-reflection-design.md`，施工已完成
- [x] 递归限制兜底 + reflection 联动 —— 已落实 `policy._near_recursion_limit`（step ≥20 触发），后被 prune-context 主线砍除（与 prune 重复了）
- [x] **reflection 节点协议污染 / 解析鲁棒性 bug**（最小修复，2026-05-31）：schema 收窄 inject_hint + policy 砍 finishing_* + node 删 inject_hint 分支 + react.py call_llm 入口断言 + route_after_reflect 无条件 END。详见 `mydocs/specs/2026-05-31-reflection-minimal-fix-design.md` 与 changelog 2026-05-31
- [x] **prune-context 上下文裁剪**（2026-05-31，feat/prune-context 分支）：`prune_for_llm` 纯函数 + state.prune_events + settings 4 字段 + runtime recursion_limit 注入 + render `📦 上下文裁剪` 面板。同期两个 hotfix（render 漏 on_recursion_limit + msgpack 警告 / 孤儿 tool_calls normalizer）。详见 changelog 2026-05-31 Phase 2A 收尾包条目
- [x] **消息流分层 + Part 化**（2026-06-01，feat/transcript-layering 分支，15 commits）：`state["messages"]` 拆成 transcript（list[Part]，append-only 事实流）+ protocol view（`derive_for_llm` 单向投影）。删除 `state.messages` / `_messages.py` / hotfix B 的 `normalize_for_anthropic`——所有"协议层归一"内置在 derive 里。同步迁移：call_llm / tools 节点 / reflect / runtime / REPL Ctrl+C 取消 / GraphRecursionError 补偿全部走 transcript 写。详见 changelog 2026-06-01 条目
- [x] **Compact 上下文压缩**（2026-06-01，feat/compact-context 分支）：transcript 超阈值自动压缩 + `/compact` 手动命令。只追加两条 Part（summary + anchor），`filter_compacted` 投影前过滤，checkpoint 序列化不退化。详见 changelog 2026-06-01 条目

## Phase 2A.1 —— 工具来源管理 + RAG（已完成，归档至 changelog）

> Phase 2A 之后、Phase 2B（subagent）之前的工具层基础设施。把"工具集合"做成可挂载的来源（ToolRegistry / ToolSource），并落地第一个非内置来源（RagSource）。原为 roadmap Phase 4 的 ToolRegistry/MCP 提前到这里，因为 RAG 接入不挂在 ToolRegistry 上就只能在 CLI 装配里硬塞，会污染入口层。

- [x] **ToolRegistry + wrap_tools**（2026-06-05，feat/tool-registry-and-wrap 分支，6 commits）：B 层 `ToolRegistry` 聚合多个 `ToolSource.load()` + 单 source 失败 warn 跳过；A 层 `wrap_tool` 入口加 `current_token().raise_if_cancelled()` + `asyncio.wait_for(timeout)`，给同步工具留最后取消窗口。oneshot + repl 装配走共享 `assemble_tools`。详见 changelog 2026-06-05 条目
- [x] **RAG / doc_search**（2026-06-08，feat/rag-doc-search 分支，6 commits）：`agent_lg.rag.{settings,splitter,store,indexer,build}` 内核 + `tools/doc_search.py` + `RagSource` 按需装配（凭证齐 + 索引存在才出现）。两条 build 路径：外部 CLI `python -m agent_lg.rag.build` / REPL 内 `/rag-build` slash。LiteLLM proxy 兼容修法：`encoding_format=float` + 关 token-level 二次切片。详见 changelog 2026-06-08 条目

## Phase 2A.2 —— 递归续杯 + /recursion slash（已完成，归档至 changelog）

- [x] **递归续杯 + /recursion slash**（2026-06-12，feat/recursion-extension 分支）：4 字段策略 `soft_limit/extension_grants/extension_size/hard_ceiling` + `RuntimeRecursionConfig` REPL 进程态 + `/recursion` slash + `while True` 续杯循环 + 黄/红双面板。详见 changelog 2026-06-12 条目

## Backlog

- [ ] **reflect 节点输入隔离（trace_events 通道）**：当前 reflect 节点把整个主 history 喂给 LLM 走 `with_structured_output`，LLM 偶尔会模仿 history 里的 `task_write` / `read_file` 等真实 tool_call 输出非 ReflectionVerdict 的 tool_call，触发 `OutputParserException` / `parsed=None` 兜底（A1/A2 治标已落地，详见 `mydocs/problems/2026-05-31-reflection-node-fragility.md` 第四节）。根本修法是把 reflect 输入从主 history 切成专用 `trace_events` 结构化摘要通道，让 reflect LLM 看不到主 agent 的 tool_call 形式。**触发条件出现再做**：(1) Layer 2 fallback 频率显著上升（手测/日志验证）；(2) 真要做 critic / judge 类特性需要独立观察通道；(3) Phase 2B subagent 需要跨 agent 共享执行 trace。前置依赖：Logger 选型落地后给 fallback 路径加 warning 让频率可观测
- [ ] Logger 选型（stdlib `logging` / structlog / rich.console）。同时给 reflect 节点的 fallback 路径加 `logger.warning("reflection parsing fallback: %s", reason)`，给上面的 trace_events 隔离条目提供触发信号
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
- [ ] REPL 配置交互化（体验改进，与 runtime 上提同 phase 但独立）：当前 `LLM_API_KEY` 缺失时 REPL 启动阶段就 ConfigError 退、进不了 REPL；CC 是先进 REPL 再 `/login` 配。要做需把 `Repl.__init__` 改成可空 `app`、加 `/login` / `/model` slash 命令、`Settings.llm_api_key` 改可选 + lazy `create_chat_model`、每轮 `_run_turn` 前检查 LLM 就绪。**oneshot 模式仍维持启动即退**（决策 #12 脚本化契约）。触发：用户开始反复"忘配 key 进不去 REPL"或开始期望热切模型时再做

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
