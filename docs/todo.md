# TODO

> 未做的、要做的。已完成的条目移到 `changelog.md`(权威),不在这里留完成档案。
> 结构:近期候选 → backlog(触发式) → 各分支遗留 minor(触发式) → 长期红线。

## 近期候选(下一步该做的,施工前先 brainstorm 出 spec)

- [x] **老 REPL 流式渲染修复**(2026-08-08 完成):想在 rich `Live` 里复刻 CC 超屏流式渲染,连撞三次机制墙(超屏翻倍→未闭合长块闪→强制行 flush 拆碎代码块),确认是 rich Live 天花板。**v3 定案:放弃流式正文渲染**——`on_chat_model_start` 起 spinner「思考中」→ 首个正文 token 切「生成中」→ `on_chat_model_end` 停 spinner、`_render_ai` 一次性 print 完整 Markdown。不重叠/不翻倍/代码块整块高亮/留 scrollback 全满足,代价是无逐字流式(留给 tui)。详见 changelog + `mydocs/research/2026-08-08-rich-live-streaming-ceiling-three-walls.md`。**顺带解了 UX 无收到提示痛点**(spinner 回车即反馈)。
- [x] **`agent-lg tui` MVP 完成(2026-08-08)**:第三入口 Textual 全屏(oc 风格)平级 pt REPL/web,方案 B 最小装配无 MCP/memory/subagent。Textual MarkdownStream 流式高亮 + 自动滚屏 + Ctrl+C 直接退出/ESC 中止 turn;权限 interactive=False(审批 MVP 不做)。`src/agent_lg/tui/` 完整(app/runtime/event_sink/widgets)+ 全套测试。详见 changelog。
- [x] **tui 能力迁移完成(2026-08-08)**:补全(`textual-autocomplete` overlay,`/`+`@`文件)/slash 全 12 条路由/附件(@图/PDF)/历史(上下键)/上下文状态栏/resume(`-c`/`--resume` 启动)/MCP·memory·subagent 全装配 + 共享 `build_agent_runtime`；`runtime/subagent_assembly.py` 从 cli/ 迁移、`cli/slash_context.py` Protocol 抽出、`tui/slash_bridge.py` + `tui/completion.py` 新增。详见 changelog。**后续 spec 候选**:
  - [x] **审批弹窗**（2026-08-09 完成）：Textual ModalScreen + `interactive=True` 翻转，`permission_asked` → 弹模态（非阻塞 push_screen）→ dismiss 回调 resolve gate Future。复用 gate/pending/models/context 四层零改动。fail-safe deny / cancel 拆模态+清 pending / resolve 幂等 / 多工具逐个弹。详见 changelog。
  - [x] **in-session `/resume` 全实现**（2026-08-09 完成）：`/resume` 弹 Textual 模态 picker（`ResumeModal` OptionList，thread_id 藏 Option.id），选中 → 复用 repl `_cmd_resume` 异常安全 apply+锁切换+banner 热切；`_resuming` 标志防 swap 未提交时新 turn 写错 slot。详见 changelog。
  - [x] **`/debug` tui（内联展开 thinking）**（2026-08-09 完成）：`/debug on` → thinking 块缓冲、turn 结束一次性作为独立 Markdown blockquote widget flush（避免流式碎片）+ 工具行显完整 args；`on/off/toggle` 对齐 repl。独立浮层 Debug 面板（token/轨迹仪表盘）仍 backlog。
  - [x] **skill 当 slash 命令**（2026-08-09 完成）：`/` 补全列出已加载的 user-invocable skill（内置优先不重复）；`/<skillname> [args]` 直触发（等价 `/skill <name>`，抽共享 `build_skill_injection`）。详见 changelog。
- [x] **OpenAI 协议适配层补齐**(2026-08-06 完成):compat/_shared 消重 + compat/openai 新增 + transcript openai media flush + model_specs Claude 4.6/4.7/4.8 修为 1M + gpt-5.x/gemini/sonar 窗口补齐。详见 changelog。**下一步**:人工烟测——配 `LLM_API_PROVIDER=litellm + LLM_MODEL_PROVIDER=openai + LLM_MODEL_ID=gpt-5-mini` + 网关 base_url 跑一轮文本对话验证无 `unsupported provider`；切 `anthropic--claude-4.6-sonnet` 验 `/context` 显示 1M。
- [ ] **RAG hybrid 检索**(BM25 + 向量 RRF 融合):真实问法 baseline 召回天花板低(纯 md OFF recall@5 仅 0.50、rerank 后 0.68),BM25 补术语鸿沟预期比问题重写更有效;`rrf_fuse` 纯函数已就位可复用。路线待定(应用层 rank_bm25 vs qdrant 原生 sparse),需 brainstorm。**当前判断的第一优先**。
- [ ] **reflect 节点去留决策**:当前"暂时切断"(2026-07-19,连线断、节点/边/state/测试全留,4 测标 xfail-strict)。`_repeated_tool_args`/`_consecutive_tool_failures` 在交互式使用下误触发已复现坐实(与审批/取消无关,规则只比 ToolCall 签名不看调用结果)。三条路:① 彻底移除(删节点/边/state/测试)② 保持切断 ③ 改按调用结果过滤 repeated 统计。
- [ ] **excel 文件类型支持**:复用"parser 收路径"入口加 excel parser。核心取舍(brainstorm 时定):① 压平文本 vs 保留行列结构;② 多 sheet 切法(每 sheet 一段/每行一 chunk/整表压平);③ 库选型(openpyxl 读 xlsx / pandas)。`.xls` 老格式先不做(同 pdf OCR / docx .doc)。参考 `mydocs/notes/2026-07-18-rag-xlsx-parser.md`(外部方案偏重,MVP 应大幅裁剪,先看真实 excel 构成再定范围)。

## RAG 检索增强 backlog

- [ ] **duretrieval sweep 重跑**:外部标准集(C-MTEB/DuRetrieval,300 题多答案)sweep 首跑在 rerank 档卡死。**rerank 超时保护已加**(`RAG_RERANK_TIMEOUT_SEC`,2026-07-27,见 changelog)+ 题级并发已加,现在可低成本重跑。数据集+脚本已备(`evals/load_duretrieval.py` / `run_duretrieval_sweep.sh`;可参照新增的 `run_mydocs_sweep.sh` 加 --strategy/--concurrency)。
- [ ] **rewrite 高级策略**:`QueryRewriter` 接口已容纳 decomposition/step-back/HyDE/self-query(加实现=加类+build 分支);`rewrite_strategy` 收敛成 enum。注:首轮 normalize/multi-query 实测边际/负收益,远不及 rerank(默认关保留)。
- [ ] **rerank 深化**:cross-encoder 本地 reranker(公司无 rerank API/避 torch 时)、rerank API reranker(公司暴露后)、规则约束层 rerank;recall@1=0.50 精排头部诊断。build_reranker 开关已预留。

## 文件类型底座 backlog

- [ ] **`.doc` / `.xls` 老格式**:当前落兜底 skip。触发:真有需求。
- [ ] docx 水平合并单元格文本按 grid 位重复(spec 未要求,不崩)。
- [ ] pdf 去重用行 top 单点落 bbox 区间(跨表格边界理论可漏,真实边缘行重复再改区间重叠)。

## 权限审批深化 backlog(MVP 已落,均已铺路)

- [ ] **subagent 权限纯收窄**:子 agent 只继承 deny、额外加限制,绝不放宽(对齐 oc)。
- [ ] **规则配置分层持久化**:从 settings/项目/session 三层读规则 + always 写配置跨重启生效。
- [ ] **PermissionMode**:plan / acceptEdits / bypass 会话级姿态。
- [ ] **reject_all 接进 turn 级 cancel**:当前 reject_all 是死代码(单工具 cancel 靠 task.cancel + gate finally discard 已够);ToolNode 并发多 tool 时缺确定性兜底。修:接进 `_request_cancel` 或删死代码,补并发审批集成测。
- [ ] **safety 变体**:is_sensitive 多空格(`rm  -rf`)/管道执行(`curl|sh`)绕过,MVP 边界,backlog 加空格归一化 + 更多 pattern。

## 长期能力 backlog

- [ ] **reflect 节点输入隔离(trace_events 通道)**:若保留 reflect——当前把整个主 history 喂 reflect LLM 走 structured output,LLM 偶尔模仿 history 里的真实 tool_call 输出非 ReflectionVerdict 的 tool_call 触发解析兜底(A1/A2 治标已落,见 `mydocs/problems/2026-05-31-reflection-node-fragility.md`)。根治:reflect 输入从主 history 切成专用 trace_events 结构化摘要。触发:fallback 频率上升 / 做 critic·judge 特性 / subagent 跨 agent 共享 trace。前置:Logger 落地给 fallback 加 warning。
- [ ] **agent 轨迹评测选型(deepeval + LangSmith 分层)**:LangSmith 管"看得见"(LangGraph 原生 trace,零成本接,但上云需先定本地优先调性)+ deepeval 管"评得准"(G-Eval/tool-correctness/task-completion,pytest 集成)。RAG 五指标已用 ragas 建好,别回头换;两者协作不竞争。
- [ ] **Logger 选型**(stdlib logging / structlog / rich.console):同时给 reflect fallback 路径加 warning 让频率可观测。
- [x] **记忆分层(跨会话 MVP)**:跨会话偏好/事实沉淀已落地(2026-07-19,详见 changelog)。ContextBuilder / NoteTool / working·episodic 分层仍未动——触发:长程任务真需要跨轮/跨 thread 记忆时再做。

## 长期记忆 backlog(MVP 后遗留,均非阻塞)

- [ ] **web 记忆接线延期**:web/driver.py + web/app.py 需给 WebState 加 memory_components 引用才能接通;当前 CLI 路径完整,web flags-off 等价不崩。
- [ ] **assemble_tools_with_memory 死代码**:memory/assembly.py 有此 wrapper 但 CLI 用 inline append,函数从未被生产调用。删或采纳为单一路径。
- [ ] **oneshot 双 LLM client**:oneshot 在 build_memory_components 和 _build_oneshot_app 内各创建一个 client(repl 是单 client 传入)。功能无碍但不一致;client 若加副作用(auth/tracing)会 repl/oneshot 行为分叉。对齐 repl 传入模式。
- [ ] **test_scheduler_schedule_does_not_block 弱非阻塞测**:用同步 no-op fake 替 schedule,测不出真非阻塞(no-op 无可阻塞物)。需 slow fake/event 真验 fire-and-forget 不阻塞。
- [ ] **graph.py dict[str, Any] 收紧**:私有节点返回类型用 dict[str, Any],可收紧成 dict[str, ExtractResult|None] 等具体类型,对齐项目避 Any 规范。
- [ ] **test_memory_type_values 近同义反复**:仅验导入成功,未验 Literal 值集。改成 get_args(MemoryType)==(...) 或删。
- [ ] **scheduler drain() 语义边界**:drain() 不覆盖 drain 开始后新建的 task(schedule 在 drain awaiting 期间起新 task 则不被 drain)。MVP 退出不调 drain(靠 cursor 落盘补),真需要"退出前 drain 干净"时补。
- [ ] **CursorStore body-`---` 限制**:_parse_frontmatter 用 find("\\n---") 匹配首个 fence,body 含 `---` 行会截断。docstring 已标注,MVP 范围外;真需求出现再改按前两个 fence 精确切。
- [ ] **B6 隔离测未穿生产路径**:重写的隔离测通过直调 _capturing_assemble 验不变式,未穿 repl/oneshot 生产调用点。可加端到端穿线测。

## 体验 / 工具契约 backlog

- [ ] **`@` 补全支持文本文件引用**(2026-07-20 `feat/cli-appearance` CLI 外观升级留缺口):当前 `@` 补全 + `attachments.py` 解析仅支持图/PDF(对齐 `SUPPORTED_MIMES`);文本文件(.py/.md 等)`@` 引用需扩展 `attachments.py` 解析 + 消息链路(把文本内容拼进消息或转 read_file)。触发:真需要 `@` 引用代码文件内容。范围/交付路径待 spec。
- [ ] **代码编辑/检索工具遗留 minor**(2026-07-19 新增 edit_file/multi_edit/grep_search/ls 后):① `edit.py` write_text 抛 OSError(磁盘满/只读)未包 ToolError 直接穿透;② `grep.py::_grep_rg` 无独立 cwd 自锁(靠调用方 _resolve_root 保证,若绕过 grep_search 直调防线失效);③ grep context 行(-A/-B/-C)、multi_edit 跨文件、ls 递归树——真需求再加。均非阻塞。
- [ ] **UX 无"收到"提示**:回车到 LLM 第一个 panel 之间体感卡死。候选:进 LLM 前 `console.print("[dim]思考中…[/dim]")` 或 rich Live spinner 至第一事件。取消后再发问的"消化 [CANCELLED]"延迟同类。
- [ ] **write_file 空 content 语义**:LLM 写大字符串时一次输出不下,反复发空 content 自陷循环(schema validation 宽松没拦)。候选:拒空 content 抛 ToolError,或 docstring 强 hint 分段拼接。需决定允不允许写 0 字节。**注**:2026-07-19 起有 edit_file 局部替换可大幅缓解此场景(改小段不必重写整文件)。
- [ ] **run_shell 增强**(phase 1 故意不做,真需求再上):持久化 shell session(跨调用 cd/env,需 master shell + PTY)、后台模式(run_in_background + BashOutput)、流式输出、stdin 输入、shell 选择(bash/zsh)、Windows 适配。**危险命令拦截已由审批系统覆盖**。**注**:内容检索慢已由 2026-07-19 的 grep_search(rg 优先)解决,不必再靠 run_shell 套 grep。
- [ ] **web_search 增强**(phase 1 故意不做):多搜索源 fallback、全文模式、语言/地区参数、结果缓存。
- [ ] **动态 system prompt**:cwd / git status / CLAUDE.md 拼到 prompt 头部。**顺带清轻度绑定**:`prompts/react.py` 硬编码工具名列表(2026-07-19 已扩到 9 个,手动加长非动态化) → 按 tools 参数生成工具段。
- [ ] **REPL 配置交互化**:当前 LLM_API_KEY 缺失时启动阶段 ConfigError 退、进不了 REPL;CC 是先进 REPL 再 `/login`。需 `Repl.__init__` 可空 app + `/login`·`/model` slash + Settings.llm_api_key 可选 + lazy create_chat_model。oneshot 仍启动即退(脚本化契约)。触发:反复忘配 key 或期望热切模型。

## MCP 演进 backlog

- [ ] OAuth 完整支持(当前 static token via env 兜底)、Resources/Prompts capability、WebSocket transport、`tools/list_changed` 通知、交互式 `agent-lg mcp add`。
- [x] **Manager.start() 并行化 + per-server 连接超时**(2026-07-20 `feat/mcp-parallel-connect` 完成):形态①之后 Manager 层 `asyncio.gather` 并行安全,start 从串行改并行 + `mcp_connect_timeout_sec`(15s,config.timeout 覆盖)。顺带根治 disconnect 卡 initialize 挂死的 client bug。见 changelog + `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md` §8。
- [ ] **Manager.stop() 并发化**:start 已并行(见上),stop 仍串行。stop 是退出路径不影响启动体验,收益低。触发:"配 ≥5 server 退出感觉慢"。同 §8 的路径(形态① + gather),非 anyio TaskGroup CM 改造。
- [ ] **MCP 懒加载**(明确暂缓):graph build 时工具表冻结,真懒加载要碰占位工具/子进程生命周期,改动大收益边际(并行+超时已解决启动慢)。若将来 agent 常不用 MCP 再评估。

## 各分支遗留 minor findings(触发式,某条引起实际 bug 或抽 runtime 时批量清)

- **wrap_tool 双层在 subagent 里 `↳ tool_name` 双显**(UI 装饰性,不影响正确性/cancel):根因+plan 在 `mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md`(方案 C 变体)。
- **Phase 2B whole-plan review 余 10 条**(F3-F13):executor 死代码注释、`_dispatch` 吞 RuntimeError 收窄、双通路信息精简、sleep-based 测试换 event 同步点等。详见对话记录 opus review 报告。
- **Skill 系统 backlog**:context:fork、权限规则(部分被审批系统覆盖)、allowed-tools 强制白名单、catalog 预算截断、compact 存活、body 大小上限、`/skill` turn 的 Ctrl+C cancel 集成、shell 注入、MCP prompt 桥接、远程分发。
- **Web 壳 Phase 1 backlog**:compact 帧 Phase 2 渲染、`_saw_delta`/`flush_answer` YAGNI 残留、抽公共 presentation 模块、useChat 跨 chunk 测、SPA fallback guard 收紧。
- **Web 多会话 fast-follow**(2026-07-21 `feat/web-multi-session` 终审留,均非阻塞,逻辑已正确仅缺测/优化):① 同会话 streaming 中二次 send 重入(isStreaming guard 已挡)缺回归断言;② `sessionList` 无统一排序(Map 插入序 + archive 返回序),后续可按 `updated_at` 降序;③ 前端无组件测试基建——输入框 disabled 契约(streaming 可输入/仅禁发送)现靠手测 M1,若要锁死需引入 `@vue/test-utils`(独立决策)。
- **Resume backlog**:sanitize 中间孤儿 case 测、`_relative_time` 25-47h 判 yesterday、orphan 集成测 status 断言。
- **wire overhead 显式建模**:e2e 剩 ~800 tokens 固定 overhead(Anthropic wire 包装),未纳 calibration。真波动显著时加 `wire_overhead_tokens` 加法项,e2e 阈值 25%→10%。

## 长期架构约束("基础型 Agent" 红线)

> 项目目标是基础型 Agent——核心层通用,领域能力靠 prompt + 工具表 + profile 切换实现。
> 现在不做 profile 系统(YAGNI),但新特性不能引入新领域绑定,否则转型成本累积。

**核心层(`src/agent_lg/{graphs,prompts,tools,state}`)禁止领域专用字段或硬编码:**

- state 字段必须通用(messages/todos/memory)——不能有 code_changes/tickets/documents 等领域字段
- 工具 schema 参数必须通用类型(str/list[str]/int)——不能有 target_file/customer_id 等领域语义参数
- prompt 内容可领域特定(当前偏 code agent),但 prompt 文件本身可替换(`build_react_graph(system_prompt=...)` 已支持)
- 图节点不能 import 具体工具——通过 tools 参数注入(已就位)
- CLI 等入口层可绑定具体 profile(如 oneshot.py import BUILTIN_TOOLS),这是入口层职责非核心层污染

**已知轻度绑定(不必现在还,做对应特性时顺手清):**

- `prompts/react.py` 硬编码工具名列表(2026-07-19 扩到 9 个)——做"动态 system prompt"时按 tools 生成工具段自动解决
- `cli/oneshot.py` 硬编码 BUILTIN_TOOLS——真有第二 profile 需求时加 `--profile`

**触发"领域插件化"的真实信号(出现任一即启动 profile 系统设计):**

- 出现第二组工具集(非代码场景:客服/研究/数据分析)
- 出现需要领域专用 state 字段的特性(拼不进 messages/todos/memory)
- 用户明确要求跨领域复用同一份核心代码
