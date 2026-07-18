# TODO

> 进行中的任务。完成的条目移到 `changelog.md`。

## 最新 —— RAG 文件类型底座:docx + pdf 完成(已归档 changelog 2026-07-18)

Spec/Plan/手测/problems 均在 `mydocs/`(本地不追踪)。docx + pdf 均已并入 main(`55d3e07`),全套 1517 passed / 11 skipped。

- [x] **docx 支持 + Parser 契约改路径**(2026-07-18):`parse(text)`→`parse(path)` 读取下沉,新增 DocxParser。真实混合库(4 docx + 108 md)增量+检索验证通过。
- [x] **pdf 支持**(2026-07-18):PdfParser(pdfplumber,字号分档+加粗+行独占恢复标题、表格压平、图片型页兜底、OCR 不做)。4 真实 pdf 增量入库 +96、全部召回。spec/plan/手测 `mydocs/{specs,plans,manual-tests}/*pdf*`,problems `mydocs/problems/2026-07-18-pdf-heading-heuristic-weak.md`。
- [x] **pdf 标题策略改进轮**(2026-07-18,`feat/rag-pdf-layout`):字号启发式 → PyMuPDF4LLM Layout 版面分类(判断单位 字号→boxclass)。换库 pdfplumber→pymupdf4llm+pymupdf-layout;两层 parser 护栏(跨页页眉检测 `_HEADER_REPEAT_MIN=3` + heading_ratio>0.4 且 box≥8 降级);splitter Bug1 修(连续 HEADING 间 overlap 不重复 emit)。真实验证:PDF4 零标题→9 HEADING、PDF3 误判 26%→13%、PDF1 重复 chunk 解决。opus 终审可合并,1527 passed。spec/plan/notes `mydocs/{specs,plans,notes}/*pdf-layout*`+`*pymupdf4llm*`+`*table-dual-channel*`。

**下一步 —— excel 支持**(待 brainstorm):同复用"parser 收路径"入口,加 excel parser。核心取舍(brainstorm 时定):① 压平成文本 vs 保留行列结构;② 多 sheet 怎么切(每 sheet 一段 / 每行一 chunk / 整表压平);③ 用哪个库(openpyxl 读 xlsx / pandas)。openpyxl 无 xls 老格式,与 pdf 的 OCR、docx 的 .doc 一样,老格式先不做。设计思路参考 `mydocs/notes/2026-07-18-rag-xlsx-parser.md`(外部求助:Excel RAG 需保结构+多视图chunk+SQL通道的完整方案,但与现有线性 Block 管线冲突,MVP 应大幅裁剪——先看真实 excel 构成再定范围)。

**文件类型底座其它后续**:
- **`.doc` / `.xls` 老格式**:当前不支持(落兜底 skip)。触发:真有需求。
- docx **水平合并单元格**文本按 grid 位重复(终审 backlog,spec 未要求,不崩)。
- pdf 去重用行 top 单点落 bbox 区间(跨表格边界理论可漏,真实文档若边缘行重复可改区间重叠)。

**检索增强后续**(独立于文件类型):
- [x] **rerank 多文档类型评估**(2026-07-19):新建 `mydocs-mixed-v1`(16 条 pdf+docx 手写黄金集)+ `mydocs-real-v1` 扩 40→60。四组 on/off 实测 rerank 全指标正收益,纯 md 增益更大(初排更难)。见 changelog。
- **hybrid(BM25 + 向量 RRF 融合)**:真实问法 baseline 召回天花板低(纯 md OFF recall@5 仅 0.50),BM25 补术语鸿沟预期比问题重写更有效;`rrf_fuse` 纯函数已就位可复用。需 brainstorm:rank_bm25 vs qdrant 原生 sparse。
- **duretrieval sweep 重跑**:上轮 rerank 档因 LLM 调用无超时卡死,需先给 rerank/sweep 加超时保护再跑完整对照。
- rewrite backlog 策略(decomposition/step-back/HyDE/self-query)+ `rewrite_strategy` 收敛成 enum(终审 M2)。

## 上下文链路重构 3a 完成（已归档 changelog 2026-07-16）

- [x] **上下文组装内聚(3a):base_state_fields 单一权威**（2026-07-16，feat/context-assembly-cohesion 分支）：新增 `context/assembly.py::base_state_fields()`，`initial_react_state` 与 `apply_to_checkpointer` 改用它，消灭字段清单手抄 drift。反射守护测锁漂移。

後续线路（非阻塞，见 spec §8）：
- [x] **线 1**：archive Store 化（SessionStore 协议 + Jsonl/Null 实现，25 文件 archive_dir 渗透收敛）—— **2026-07-16 完成**，见 changelog
- [x] **线 2**：投影去污染（transcript 媒体投影 archive_dir → blob_store，BlobStore 协议 + FileBlobStore 实现）—— **2026-07-16 与线1合并完成**，见 changelog
- **线 3b（部分完成）**：执行编排（run_turn / runtime 层内聚）—— 补偿去重（`_write_compensation` 骨架）+ `build_turn_inputs` 已完成（2026-07-16）；病灶2（GeneratorExit 双写防护）、病灶3-b（`_ARCHIVE_NODE_NAMES` 落盘时机）见 spec §8 Future，未做。
- **线 4**：compaction 内部（compact 节点测试与边界收口）—— 低优先，见 spec §8
- **Future**：SQLite session store / blob 后端替换 —— 协议已就位，将来换后端是干净增量，见各 spec §8

## 上一 phase —— Skill 系统 MVP 完成:元工具 + catalog 渐进披露(已归档 changelog / roadmap)

Spec:`mydocs/specs/2026-07-14-skill-system-design.md`(本地不追踪,Q1-Q7)
Plan:`mydocs/plans/2026-07-14-skill-system-plan.md`(本地不追踪,4 tasks)
分支 `feat/skill-system`,基于 main HEAD `8c8381f`。目标合入 main。

**已完成(changelog 2026-07-14)**:对标 CC/oc Agent Skills。独立 `skills/` 子系统 + 元工具 `skill(name,arguments?)`(单个,description 承载 catalog 渐进披露)+ `/skill` slash 双入口。body 走 ToolResult + 进 prune 保护名单防截断,不碰静态 prompt,与 subagent 正交。磁盘分层发现兼容 `.claude/skills/`(实证复用真实 CC skill)。全套件 1219 passed / 7 skipped(+47 skill 测)。

**遗留 backlog**(skill 系统,均非阻塞,触发需求再做):

- **context:fork**:skill 跑独立 subagent 子图(复用 `agents/executor`)。触发:需要 skill 隔离执行不污染主上下文。
- **权限规则系统**:CC 的 allow/ask/deny + prefix 通配 + skill 携带脚本的授权 UI。触发:skill 携带高危脚本。
- **allowed-tools 强制白名单**:MVP 仅解析存储 SkillSpec.allowed_tools,不强制过滤;进入 skill 期间临时换工具集(与 subagent allowed_tools 机制统一)。
- **catalog 预算/增量**(R1):catalog 进元工具 description → 常驻 token,skill 多(几十)撑 schema。CC 做了 1% 预算+截断+只发新 skill。触发:skill 数量大觉得 schema 臃肿。
- **compact 存活**(R2):skill body 作 ToolResult 落进 compact 窗口会被摘要吃掉(prune 保护≠compact 保护)。CC 用 invoked_skills 压缩后重注入。触发:长会话里 skill 指令被 compact 丢失致行为漂移。
- **body 大小上限**(R3):`wrap_tool` 不限工具输出,超长 SKILL.md 整段进上下文。触发:出现超大 body。
- **`/skill` 触发 turn 的 Ctrl+C cancel 集成**(R4):`/skill <name>` 触发新建局部 token 未注册 `self._current_token`,Ctrl+C 期间无响应(用户可等待)。非数据损坏。触发:用户抱怨 /skill 触发的长 turn 无法中断。
- **`!command` shell 注入 + `${VAR}` 变量**:body 里嵌 live 状态(CC/oc 都有)。
- **MCP prompt → skill 桥接** / **远程 skill 分发**(opencode skills.urls)/ **skillify 生成器** / **bundled skills**。

## 上一 phase —— Web 壳 Phase 1 完成:vite+vue + FastAPI SSE(已归档 changelog / roadmap)

Spec:`mydocs/specs/2026-07-10-web-shell-design.md`(本地不追踪,Q1-Q11)
Plan:`mydocs/plans/2026-07-10-web-shell-phase1-plan.md`(本地不追踪,10 tasks)
分支 `feat/web-shell-phase1`,基于 `main` HEAD `8c7baeb`,13 commits(11 feat/test + 2 fix)。目标合入 main。

**已完成(changelog 2026-07-10)**:`agent-lg web` 单进程 FastAPI + uvicorn 类 gpt 网页对话视图。后端 `src/agent_lg/web/`(frames/sse/channel/driver/routes/app/deps/history)把 astream_events 翻译成语义帧走 SSE,前端 `frontend/` vite+vue 单页消费。逐 token 打字机 + tool_call/result 卡片 + subagent 嵌套卡片 + 侧边栏历史。web↔CLI 共享 archive 会话(driver 复用 run_turn)。唯一动核心:subagent 补 tool_call_id。全套件 1156 passed / 7 skipped,前端 vitest 7 passed,prod build OK,opus 全分支 review READY TO MERGE。

**✅ 缺口③ MCP 接入 web 已完成(changelog 2026-07-14)**:形态① lifecycle task 根治 anyio 同-task 契约——每个 McpClient 一个专属常驻 task 托管连接(enter→park→exit 全在该 task);web MCP + graph 装配挪进 FastAPI lifespan;顺带拆掉 CLI 的 `asyncio.shield` 补丁。真 stdio 集成测守护契约。全套件 1171 passed / 7 skipped。spec/plan 见 `mydocs/`(不追踪)。

**遗留 backlog**(2026-07-10 web 壳,均非阻塞):

- **compact 帧 Phase 2 渲染**:一版前端忽略 compact 帧(sse.py 已修读对 `output.compact_events[-1]`);Phase 2 做 compact 面板渲染时前端补 switch 分支
- **`_saw_delta` / `flush_answer` YAGNI 残留**(`web/sse.py`):`_saw_delta` 写但未读、`flush_answer` 恒返 `[]`。answer_end 自带完整 markdown 已覆盖"无 delta 兜底",可删或留作 Phase 2 hook
- **抽公共 presentation 模块**(spec §9 review-gate):`render.py` / `sse.py` / `history.py` 三处 tool_call 单行摘要 + `_extract_text` 语义相似(非照抄)。仍小仍稳,抽是可选清理非正确性问题——真出现第四处或漂移再抽
- **`useChat.test.ts` 补跨 chunk 边界测**:实现用标准 `lines.pop()` 缓冲 idiom 正确处理 `data:` 行被 chunk 拆开,但无测试守护——nice-to-have
- **`wrap.py` `tool_call_id` 撞名**(`tools/wrap.py:44`):若未来某工具有叫 `tool_call_id` 的业务参数会被 `pop` 劫持;现无此工具,潜在边角,现有注释已说明
- **SPA fallback guard 收紧**(`web/app.py`):`startswith("api")` 可收紧为 `startswith("api/")` 防未来 `/apitest` 类非 API 路由被误 404;现无此路由,router 先注册已实际命中,trivial

**Web 壳 Phase 2**(未做,独立 spec→plan):后台续跑(切走不中断)——见 roadmap Phase 5 段。触发:用户真需要"切走 tab 任务继续跑"再启。

## 上一 phase —— MCP 集成（Plan A + B + C 已完，准备合 main）

Spec：`mydocs/specs/2026-07-06-mcp-integration-design.md`（31 条决策收口）
Plan A：`mydocs/plans/2026-07-06-mcp-integration-plan-A.md`（14 commits）
Plan B：`mydocs/plans/2026-07-06-mcp-integration-plan-B.md`（17 commits）
Plan C：`mydocs/plans/2026-07-06-mcp-integration-plan-C.md`（~5 commits）
分支 `feat/mcp-integration`，合计 ~36 commits，Plan C 完工后一次性合入 main。

**Plan A + B + C 已完（changelog 2026-07-07）**：`src/agent_lg/mcp/` 子系统 + `McpManager`
+ `tools/mcp_source.py` + CLI 集成 + Renderer MCP 摘要 + Settings 3 字段
+ 集成测试 (真 filesystem server 5 测) + README MCP 段 + 手测清单。约 100+ MCP 单测
+ 5 e2e 集成测。Plan A + B 遗留的 13 处 Minor findings 已由 Plan C Task 2 清干净。

**未来 MCP 演进方向**（Backlog，不紧急）：

- OAuth 完整支持（当前 static token via `env` 兜底）
- Resources / Prompts capability（架构留位置，phase 2 补）
- WebSocket transport（真出现 use case 再加）
- `tools/list_changed` 通知（server 动态改 tool 不重启即生效）
- 交互式 `agent-lg mcp add` CLI 子命令（用户反馈编辑 JSON 麻烦再做）
- **anyio TaskGroup 并发化改造**（详见 `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md`）：
  当前串行 start/stop 3 server ~3s；用户配 ≥5 server 感觉慢再改。触发条件明确后
  走 spec → plan → subagent 流程，估 1.5-2 天。

## 上一 phase —— Phase 2B 完成:Subagent / Task 委派(已归档 changelog / roadmap)

Spec:`mydocs/specs/2026-07-08-subagent-design.md`
Plan:`mydocs/plans/2026-07-08-subagent-plan.md`(本地不追踪,12 tasks)
分支 `feat/subagent`,合计 14 commits(Task 1-11)+ 1 docs 收尾。合入 `feat/mcp-integration`。

**已完成(changelog 2026-07-09)**:分支 A(`run_agent_stream` 抽取)+ 分支 B(`CancellationToken` 父子树)+ 分支 C(subagent 主功能:agents/{spec,registry,builtin,executor} + tools/spawn_subagent + CLI 装配 + renderer 分流 + 3 集成测 + 15 单测 + 手测清单 5 条)。首版内置 `researcher`。

- [x] Spec:`mydocs/specs/2026-07-08-subagent-design.md` —— worker 边界设计(状态隔离 / 工具白名单 / 取消级联 / 摘要协议 / 递归层数 / 失败处理 / LangGraph 落地形态)
- [x] `mydocs/architecture.md` 补 Phase 2B 段(subagent 层)

## 上一 phase —— Phase 2B.1 完成:REPL Resume(已归档 changelog / roadmap)

Spec:`mydocs/specs/2026-07-09-resume-design.md`(本地不追踪)
Plan:`mydocs/plans/2026-07-09-resume-plan.md`(本地不追踪,10 tasks)
分支 `feat/repl-resume`,基于 `main` HEAD `182d44c`,合计 12 commits(10 feat/test + 2 fix)。目标合入 main。

**已完成(changelog 2026-07-09)**:跨进程 REPL 会话恢复。走现成 archive JSONL 层 replay,零新持久层依赖(不引 SqliteSaver)。CLI `--resume [PREFIX]` / `-c` / `--sessions` + REPL 内 `/resume` / `/sessions` slash;孤儿 ToolCall 补 synthetic `ToolResult(cancelled)`;fcntl per-thread 锁;subagent 天然不 resume。

- [x] Spec:`mydocs/specs/2026-07-09-resume-design.md` —— session 恢复设计(archive JSONL replay / picker 交互 / fcntl 锁 / sanitize 孤儿补偿 / non-transcript 归零)
- [x] `mydocs/architecture.md` 补 Phase 2B.1 段(resume 层)
- [x] 8 代码 task + 集成测 3 条 + docs 收尾全绿,controller 手测 10 条 CLI 场景全绿

**遗留 minor findings**(2026-07-09,8 task review 累积,均非阻塞):

- **Task 1**:`sanitize_transcript` 用 `Transcript.orphan_tool_calls()` 全局扫描(非仅尾部),行为更安全但测试未固化"中间孤儿"case —— 触发需求再补
- **Task 4**:`_relative_time` 的 `delta.days==1` 把 25-47h 都判 "yesterday"(picker 显示用,语义隐患影响极轻)
- **Task 4 / Task 6**:各一条恒真/缺 docstring 的测试风格问题 —— 价值低,非缺陷
- **Task 8**:slash.py 模块内 import 用 # noqa: E402(避免顶部循环 import);conftest minimal_repl_kwargs 返回类型裸 dict —— 风格
- **Task 9**:orphan 集成测磁盘落盘验证只断言数量未断言 status=="cancelled"(严格性稍弱,loaded1 已断言 + loaded2==loaded1 保证一致,风险低)

触发条件:某条引起实际 bug 或进 Phase 3 抽 runtime 时批量清。

## Backlog(不紧急,出现具体需求再做)

- **`wrap_tool` 双层在 subagent 里产生 `↳ tool_name` 双显**(2026-07-09,Task 11 手测 3 轮侦查锁定):`wrap_tool._runner` 内 `t.ainvoke` 是内层原始工具的独立 LangChain run,子 graph 内每次 tool_call 发 2 个 `on_tool_start`。**根因笔记 + 施工 plan**:`mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md`(方案 C 变体:`assembly.py` 返 `AssemblyResult` NamedTuple + `tool_timeout_map`,executor 内部按子专属 timeout wrap;3 commits,含 integration 回归测)。UI 装饰性,不影响正确性 / 性能 / cancel 语义。触发条件明确后走 spec → plan → subagent 流程,估 0.5-1 天。或与 Phase 2C 时"重写 wrap_tool 消除双发"合并处理(最彻底根源修复)

- **Phase 2B whole-plan review 遗留 minor findings**(2026-07-09,opus review 出 13 条,3 条必修已在 c427de1 前 4 commits 处理,余 10 条挂 backlog):
  - **F3**:executor.py:228 `except GraphRecursionError` 是死代码(run_agent_stream 内核已消化成 on_recursion_limit 合成事件),留作防御性编程但需加注释说明
  - **F4**:`_dispatch` 吞所有 RuntimeError 遮蔽真实 dispatch failure — 收窄到 `if "parent run id" not in str(exc): raise`,或加 debug log
  - **F5**:executor 通路 A(subagent_event phase=inner)与通路 B(方式 D metadata)承载同一份信息 — 精简 executor 只在 on_tool_start 时发通路 A,其他 inner 由方式 D 承担
  - **F6**:`test_root_token_cancel_broadcasts_to_subagent_slow_tool` 需 `task.cancel()` 才能让 subagent 快速 unwind — spec §4 Layer 5 "非依赖"描述过于乐观,更新为"必须依赖"并加 Web 层集成注意
  - **F7**:`_request_cancel` 尾部 `cancel_event.clear()` 位置略侵入 REPL/InputSource 耦合 — 记 backlog "cancel_event 消费者语义纪律" 给 Phase 3 抽 runtime 层时重整
  - **F8**:`spawn_subagent` tool description 每次装配依赖 `list_specs()` 顺序 — dict-based 当前稳定,防御性按 name 排序锁定 prompt cache 稳定性
  - **F9**:`_subagent_recursion_compensate` 签名 `app: object` 是绕循环 import 的妥协 — 用 `TYPE_CHECKING` forward-ref 恢复 `CompiledStateGraph` 类型
  - **F10**:`_extract_last_assistant_text` 用 `isinstance(part, AssistantText)` 依赖 InMemorySaver serde — 未来换 SqliteSaver 时可能 miss,加 duck-type 兜底(`getattr(part, "content", ...)`)
  - **F12**:3 处集成测用 sleep-based 时序断言(0.05-0.3s)CI busy 时可能 flaky — 换 event 同步点
  - **F13**:changelog 引用 `mydocs/plans/` `mydocs/manual-tests/` 均本地不追踪,clone 项目的人看引用悬空 — 改描述性引用或把 manual-tests minimal 版落 `docs/manual-tests/`
  详见 opus review 报告(对话记录,commit 前 review 包 `.superpowers/sdd/review-19478e5..ddb6d5f.diff`)。**触发条件**:某条 finding 引起实际 bug 或即将进 Phase 3 抽 runtime 时批量清

- **~~sigint guard 统一到 cancel_event~~**（2026-07-07 方案三部分兑现,2026-07-08 手测推翻 shield 拆除部分）—— 方案三想让 SIGINT 走单入口 `cancel_event` 并拆除 shield。**结果**：signal 路径的单入口部分做到了(handler 去分支);但 shield 拆除**回滚**（`fix/sigint-pt-keybinding` 分支恢复）—— 手测发现根因不在 SIGINT signal path 污染,而在 MCP stdio_client 的 anyio TaskGroup shutdown 阶段自身的 scope cancel 传播,`/exit` 也撞。方式 E（pt key binding override）让空闲期 Ctrl+C 走 pt native cancellation,取代方案三里 signal → event 那条无效路径。详见 changelog 2026-07-08 段 与 `mydocs/problems/2026-07-08-pt-raw-mode-swallows-sigint.md`。**残留 2 条 anyio shutdown warning 合并到下一条 backlog 处理**。

- **anyio TaskGroup 并发化改造(合并 shutdown warning 治理)**：**(2026-07-14 大部分兑现)** 形态① lifecycle task 已落地(changelog 2026-07-14)——每个 McpClient 一个专属常驻 task,内部 `async with AsyncExitStack()` 使 enter/exit 同 task,anyio "different task cancel scope" warning 根治;cli/repl.py + cli/oneshot.py 的 shield 补丁**已真正拆除**。**剩余未做**:Manager.stop() 的 `asyncio.gather` 并发化(现仍串行,各 client `_lifecycle` task 独立使并发更易安全,但触发条件"配 ≥5 server 感觉慢"未命中)。详见 `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md`。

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
- [x] **RAG core 抽离 + 双消费入口**（2026-07-16，feat/rag-core-extraction 分支）：core 分层 models/embedding/pipeline/service/search；store 改纯向量（VectorStore 协议 + ChromaStore）；indexer 复用 service 装配；doc_search 改薄壳；`agent_lg.rag` 公开 API：RagSettings/BuildStats/build_index/search/RetrievedChunk/build_retriever（共 9 个，open_store 移除）。详见 changelog 2026-07-16 条目

## Phase 2A.2 —— 递归续杯 + /recursion slash（已完成，归档至 changelog）

- [x] **递归续杯 + /recursion slash**（2026-06-12，feat/recursion-extension 分支）：4 字段策略 `soft_limit/extension_grants/extension_size/hard_ceiling` + `RuntimeRecursionConfig` REPL 进程态 + `/recursion` slash + `while True` 续杯循环 + 黄/红双面板。详见 changelog 2026-06-12 条目

## Backlog

- [x] **RAG 前端检索视窗**（2026-07-16，feat/rag-search-web 分支，基于 feat/rag-core-extraction）：独立入口版落地——`agent-lg rag-web` 独立子命令 + `create_rag_app`（不 build graph/不连 MCP/不装 subagent，只挂 `/api/rag/*`）+ 前端 vite 多页面 entry（rag.html 独立 vue app，与 chat 零共享）。搜索框 + top_k 输入框 → RetrievedChunk 结果卡片（source·section·score·正文），错误映射 400/503 前端可见。**未来合并进主 web 壳做 sidebar 面板仍留位**（include router + 挂组件即可，近零迁移）。详见 changelog 2026-07-16 条目。
- [x] **RAG 换 DB 后端(Qdrant)**：service.build_store 已加 qdrant 分支，QdrantStore 实现（2026-07-16，feat/rag-qdrant-store）。`RAG_STORE_BACKEND=qdrant/chroma` 切换，score 方向契约统一。详见 changelog 2026-07-16 条目。
- [x] **RAG 解析层 + 切分策略层**：文件→chunk 拆成 Parse/Split 两层（`rag/parse/` + `rag/split/`），结构感知 + 按 token 计量切分，解决无标题 txt 暴力切 / 代码块切碎两痛点（2026-07-16，feat/rag-parse-split）。详见 changelog 2026-07-16 条目。
- [x] **RAG 元数据过滤**：`MetadataFilter{source_prefix,section_prefix}` + 两后端 where 下推（前缀拆 tag 等值匹配，Chroma $contains / Qdrant MatchValue），CLI `--source-prefix`/`--section-prefix` + web `/api/rag/search` 暴露过滤参（2026-07-17，feat/rag-metadata-filter）。详见 changelog。
- [ ] **RAG hybrid 检索**：在 pipeline 层加稀疏/稠密双路检索 + RRF 融合。触发：纯向量召回率不足、需要关键词精确匹配。
- [x] **RAG 问题重写 / 查询扩展**（2026-07-18，feat/rag-query-rewrite）：可插拔 `QueryRewriter` Protocol + `RewriteResult(queries, filter)`（接口容纳规范化/multi-query/decomposition/step-back/HyDE/self-query 全族）+ `rrf_fuse` RRF 融合纯函数 + 首轮 `NormalizeRewriter`/`MultiQueryRewriter`。`build_query_rewriter` 开关（默认关 `RAG_QUERY_REWRITE_ENABLED`）+ pipeline 统一链路（重写→N腿→RRF→rerank→收窄，rewriter=None 退化现行为）。**效果:边际/负收益,远不及 rerank**（三数据集对照见 `docs/rag-query-rewrite-eval-2026-07-18.md`）——作为默认关基础设施保留。**backlog（接口已容纳,加实现=加类+build 分支）**：decomposition/step-back/HyDE/self-query；`rewrite_strategy` 收敛成 enum。
- [ ] **RAG hybrid 检索**：在 pipeline 层加稀疏/稠密双路检索 + RRF 融合（`rrf_fuse` 已就绪可复用）。触发：**下一个该做的**——真实问法 baseline recall@5 仅 0.40、rerank 后 0.50，召回天花板低,BM25 补术语鸿沟预期比重写更有效。路线待定（应用层 rank_bm25 vs qdrant 原生 sparse），需 brainstorm。
- [ ] **duretrieval sweep 重跑（先加超时保护）**：外部标准集（C-MTEB/DuRetrieval 中文百科长文,300 题多答案）sweep 首跑在 rerank 档卡死——`LLMReranker` 的 LLM 调用无超时,单次 API hang 会卡死整个评测。重跑前先给 rerank LLM 调用加 timeout（或 sweep 每档 `timeout` 包裹）。数据集+脚本已备（`evals/load_duretrieval.py` / `run_duretrieval_sweep.sh`,独立 collection duretrieval）。
- [x] **RAG 重排序（rerank）**（2026-07-17，feat/rag-rerank-eval-parallel）：pipeline 层 post_retrieval 插点已落地。可插拔 `Reranker` Protocol + `build_reranker` 开关（默认关 `RAG_RERANK_ENABLED`）+ 首个实现 `LLMReranker`（listwise 一次调用，同步）。降级契约：异常/畸形→退回向量原序（`apply_order` 纯函数）。**关键：rerank 宽召回→精排→收窄**（`rerank_top_n=20`）——窄召回时 rerank 无效，宽召回后 recall@5 0.74→0.95（+28%）。效果三档对照见 `docs/rag-rerank-eval-baseline-2026-07-17.md`。**backlog（记 build_reranker 开关已预留）**：cross-encoder 本地 reranker（公司无 rerank API、避 torch 时）、rerank API reranker（公司暴露后）、规则约束层 rerank；recall@1=0.50 精排头部诊断。
- [x] **RAG 评测（ragas）**：RetrievedChunk 已含 score/source/section/text 字段，直接对接 ragas Dataset。A 层（retrieval 确定性护栏）+ B 层（ragas 语义参考）+ smoke 数据集 + 公开 API 全部完成（2026-07-17，feat/rag-parse-split）。**真实基线已建（2026-07-17）**：mydocs-v1 38 题（LLM 合成 + 人工精修，`evals/synth_dataset.py`）。A 层 recall@5=0.74 / MRR=0.56 / nDCG@5=0.60（权威）；B 层 ragas faithfulness=0.81 / answer_correctness=0.48 / context_recall=0.64（语义参考，以 A 为准）。修掉两个真 bug：chunk→doc 去重（recall>1）、answer_correctness=nan（ragas 走 async embedding，evals 层加 `_AsyncEmbedderAdapter` 隔离修复）。未来 hybrid/rerank/重写用本基线做 AB。
- [x] **RAG 评测 B 层并发化（`build_samples` 异步）**（2026-07-17，feat/rag-rerank-eval-parallel）：`answer_fn` sync→async，`build_samples` 用 `asyncio.gather` 并发（保序当回归护栏），`run_ragas`/`run_ragas_cli`/`main` 连带 async 化，ragas `evaluate` 传 `RunConfig(max_workers=8)`（答案生成 + judge 打分两段都并发）。检索链保持 sync（async 只进 evals 层，不违反"不混用"红线）。上轮串行 ~11min。
- [ ] **agent 轨迹评测选型（deepeval + LangSmith 分层）**：本轮明确划到范围外（agent 整体轨迹评测另立项）。真要做时的分层结论：**LangSmith 管「看得见」**（LangGraph 原生 trace，节点级 run 自动全录，几乎零成本接，但是上云 SaaS——与本项目本地优先调性需先定）+ **deepeval 管「评得准」**（G-Eval / tool-correctness / task-completion 现成，pytest 集成顺）。RAG 五指标本轮已用 ragas 建好，**别为轨迹评测回头换 ragas→deepeval**；两者协作不竞争（deepeval 结果可回传 LangSmith 数据集）。开项目时重估「ragas + deepeval 双框架」vs「deepeval 统一」。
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
