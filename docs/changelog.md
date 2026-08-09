# 变更记录

## 2026-08-09 — agent-lg tui 三项完善（skill 当 slash 命令 + in-session /resume + /debug 内联 thinking）

`feat/agent-lg-tui-mvp` 分支：补齐迁移轮留的三个洞，全在 `tui/` 层加，复用既有前端无关逻辑（skill registry / archive resume / event_sink），核心层零改动。

**skill 当 slash 命令**：`/` 补全候选除内置 slash 命令外，追加已加载的 user-invocable skill（`DropdownItem(main="/{name}", prefix=description)`，内置命令同名优先不重复）；`/<skillname> [args]` 直接触发该 skill（等价 `/skill <name> args`），内置命令永远优先。抽共享 `build_skill_injection(spec, skill_args)` 纯函数（repl `_cmd_skill` 与 tui 分派共用）+ `SkillRegistry.has_user_invocable(name)`。

**in-session `/resume`**：新 `tui/resume_modal.py::ResumeModal(ModalScreen[str|None])`（Textual `OptionList` picker，thread_id 藏 `Option.id`，显 short_id/title/msgs/相对时间，ESC 取消）；`/resume` 弹 picker（`session_store.list_sessions()` 数据源，排除当前会话、按 updated_at 降序），选中 → 复用 repl `_cmd_resume` 的异常安全序列热切（`apply_to_checkpointer` 成功才切锁/thread_id/banner，失败 close 新锁不改状态，旧锁最后 close）。`_resuming` 标志防 swap 未提交时新 turn 读旧 thread_id 写错 checkpoint slot（tui `run_worker` 并发 vs repl 同步 await 的差异）。

**`/debug` 内联展开 thinking**：`TuiEventSink` 加 `_debug`/`set_debug`；debug 开时 `_write_delta` 把 thinking 块（`{"type":"thinking"}`）按 delta 缓冲进 `_thinking_buf`（不入答案流），`on_chat_model_end` 时 `_flush_thinking` 把整轮 thinking 拼接成单个 Markdown blockquote、作为独立 `Markdown` widget 挂载（避免流式碎片 delta 逐个包 `> ` 成单字引用阶梯）；工具行 debug 时显完整 args（非截断）。`/debug on/off/toggle` 对齐 repl `_cmd_debug`。`_extract_text_delta` 加 `include_thinking` kwarg（保留签名，默认 False 向后兼容——thinking 缓冲改由 `_write_delta` 负责）。

涉及文件：`src/agent_lg/tui/resume_modal.py`（新）、`src/agent_lg/tui/{completion,app,event_sink}.py`、`src/agent_lg/cli/slash_skill.py`、`src/agent_lg/skills/registry.py`、`tests/unit/{tui,skills,cli}/*`、`tests/integration/tui/test_tui_polish.py`（新）。

## 2026-08-09 — agent-lg tui 审批弹窗（Textual ModalScreen + interactive 姿态翻转）

`feat/agent-lg-tui-mvp` 分支：给 tui 补齐权限审批交互，姿态从 `interactive=False`（降级 allow，从不审批）翻转成 `True`（ask 挂起等人）。

**复用前端无关四层零改动**：`permissions/{gate,pending,models,context}.py` 不动——它们已在 repl/web 生产。tui 只加"消费 `permission_asked` 事件 → 弹模态 → resolve gate Future"这一层胶水。

**ApprovalModal**（新 `src/agent_lg/tui/approval_modal.py`）：`ModalScreen[ApprovalReply]` 纯 UI，全屏遮罩 + 居中卡片显示 `tool_name` / `args_summary` / `reason` + 1/2/3 三选（allow-once / allow-session / deny）。按键 `1`/`2`/`3` 或 `escape`（=拒绝当前工具，ModalScreen 的 escape binding 天然优先于 App 级 abort_turn）→ `dismiss(ApprovalReply)`。纯 UI 不 import gate/pending（resolve 由 app 侧回调做，保持可独立单测）。

**`_run_turn` 审批分支**（`tui/app.py`）：`async for` 里识别 `permission_asked` 自定义事件 → `push_screen(ApprovalModal, callback)` **非阻塞**（区别于 repl 的同步阻塞 await——tui 不能阻塞事件循环）→ 模态 dismiss 回调 `get_pending().resolve(request_id, reply)` 回填 Future，graph 继续。四条安全契约：① 字段缺失 → fail-safe deny（不弹窗、不悬挂）；② turn 被 cancel（worker.cancel）→ finally 拆孤儿模态 Screen + per-request discard 未应答 pending；③ resolve 幂等（依赖 pending 的 `future.done()` 守卫）；④ 多工具逐个弹（gate 逐个 park 在 Future，事件天然串行，无需队列）。`_pending_approval_ids` 每轮开头清空。

**测试**：单元（模态按键→reply 映射 + 展示、`_run_turn` 审批分支 fail-safe/cancel）+ 集成（穿真 gate 的挂起→模态→resolve→放行/拒绝/session-always 整链，deny 用文件系统 marker 证明工具未执行）。发现并记录：`is_sensitive` 是 `evaluate` step-1（早于 step-5 session-allow），故 `rm -rf` 命令即使 session-always 也会因 safety 重新挂起——session-always 集成测用 `echo`（走 `_DEFAULT_ASK` 路径）验证。全套 tui integration+unit 63 passed，无回归。

涉及文件：`src/agent_lg/tui/approval_modal.py`（新）、`src/agent_lg/tui/app.py`、`tests/unit/tui/{test_approval_modal,test_approval_wire,test_run_tui_interactive}.py`（新）、`tests/integration/tui/test_approval_flow.py`（新）。

## 2026-08-08 — tui 能力迁移完成（共享装配 + slash + 补全 + 附件 + 历史 + 状态栏 + resume）

`feat/agent-lg-tui-mvp` 分支后半段（接 tui MVP）将 REPL 全部能力迁移到 Textual tui：

**共享 build_agent_runtime（架构债还清）**：抽 `runtime/assembly.py::build_agent_runtime` 前端无关全装配 helper（MCP/memory/subagent/archive 全接），repl.py 改调同一 helper，tui `build_tui_runtime` 同样通过它完成全装配；`cli/subagent_assembly.py` 成 shim（`runtime/subagent_assembly.py` 是真实现）。

**slash 系统接入 tui**：抽 `SlashContext` Protocol（`cli/slash_context.py`）解耦 Repl 类型依赖；`tui/slash_bridge.py` 实现 `_TuiSlashConsole` 适配器将 slash handler 的 rich 输出转为 Textual widget；全部 12 条 slash 命令路由完毕——`/clear` / `/debug` / `/resume` 在 app 内拦截自理；`/skill` 通过 worker 桥起任务；`/debug` 显示"tui 暂不支持"提示；其余命令等价 repl。

**输入补全**：新增 `tui/completion.py`，`TuiAutoComplete`（继承 `textual-autocomplete` 的 `AutoComplete`，重写 `get_search_string` 修正 `/` 与 `@` 匹配子串），候选来自 slash 命令列表 + `@` 文件路径（图/PDF）。依赖 `textual-autocomplete` 已加入 pyproject.toml。

**附件**：`_run_turn` 解析 `@图/PDF` 路径并传入 agent，session_store 存档，与 repl 路径等价。

**输入历史**：上下方向键翻历史；有 autocomplete overlay 展开时让位（`AutoCompleteList.is_on_screen` 判断）。

**上下文/token 状态栏**：底部状态栏实时显示已用 token 百分比（last_input_tokens / context_window）。

**resume**：`agent-lg tui -c` / `--resume` 启动时读 archive 恢复会话；in-session `/resume` 留 notice（待后续全实现）。MCP 生命周期在 `run_tui` 里 start/stop（finally 保 stop）。

**仍为 `interactive=False`**：审批弹窗（Textual modal + `interactive=True` 翻转）是独立后续 spec，不在本轮。

全套 ~1951 passed / skipped / xfailed，ruff clean。

涉及文件：`src/agent_lg/runtime/assembly.py`（新）、`src/agent_lg/runtime/subagent_assembly.py`（从 cli/ 迁移）、`src/agent_lg/cli/subagent_assembly.py`（shim）、`src/agent_lg/cli/slash_context.py`（新）、`src/agent_lg/tui/app.py`、`src/agent_lg/tui/runtime.py`、`src/agent_lg/tui/slash_bridge.py`（新）、`src/agent_lg/tui/completion.py`（新）、`src/agent_lg/cli/repl.py`、`tests/e2e/tui/test_tui_migration_e2e.py`（新）。

## 2026-08-08 — agent-lg tui MVP 完成记录 + 结构/todo 更新

新增第三入口 `agent-lg tui`（Textual 全屏）平级于 `agent-lg`(pt REPL) 和 `agent-lg web`。MVP 方案 B 最小装配（无 MCP / 无 memory / 无 subagent），repl.py 零改动，仅 cli/main.py 新增一个分支。Textual 原生 MarkdownStream 流式高亮 + 自动滚屏 + `Ctrl+C` 直接退出 / `ESC` 中止当前 turn，权限模型 `interactive=False`（审批 MVP 不做）。新增 `src/agent_lg/tui/` 子包（`app.py` AgentTuiApp + run_tui / `runtime.py` build_tui_runtime 最小装配 / `event_sink.py` TuiEventSink 事件→widget 渲染契约 / `widgets.py` UserMessage/ToolCallLine 会话区 widget）+ 对应单元/集成/E2E 测。全套 1925 passed / 14 skipped / 4 xfailed，ruff clean。非目标（后续 spec）：补全 / 历史 / resume / 审批弹窗 / MCP / memory / subagent / 附件 / slash / compact UI；已留架构债(extract shared build_agent_runtime helper)。

涉及文件：`src/agent_lg/tui/*`、`src/agent_lg/cli/main.py`、`tests/unit/tui/*`、`tests/integration/tui/*`、`tests/e2e/tui/*`。

## 2026-08-08 — CLI 流式渲染:放弃 rich 流式正文,改 spinner + 落定完整 Markdown

承接下条"追加式打字机"及其后续尝试。想在 rich `Live` 里复刻 Claude Code 的"超屏流式
正文渲染",**连撞三次机制墙**后确认这是 rich Live 的能力天花板,最终**放弃流式正文渲染**:

- **三次撞墙**(详见 `mydocs/research/2026-08-08-rich-live-streaming-ceiling-three-walls.md`):
  ① 活动区 transient Live + 落定完整定稿 → 超屏翻倍(Live.stop 强制 visible 重绘完整帧、
  CURSOR_UP 越界擦不净残留 + 定稿叠加);② 真·CC 块 commit + 短活动尾部 → 未闭合长代码块
  闭合前无块边界、活动区尾部涨到超屏 → 仍闪;③ 加强制行 flush → 把未闭合代码块拦腰切碎
  (前半纯文本后半 Markdown、`__name__` 被当粗体)。根因:rich Live 主屏靠相对光标上移,超屏
  必越界;无 CC 自研 compositor 的"清屏重画最后一屏"能力;flush 必在代码块中间切断,不 flush
  就撞超屏墙,不可兼得。
- **v3 定案**:老 REPL 不再流式渲染正文(留给 `agent-lg tui` Textual 差量引擎)。改为
  `on_chat_model_start` 起单行 spinner「思考中」(回车即反馈,解 UX 无提示痛点)→
  `on_chat_model_stream` 首个正文 token 切 spinner「生成中」(不渲染正文)→
  `on_chat_model_end` 停 spinner、走 `_render_ai` 一次性 print 完整 Markdown 高亮。
  spinner 单行永不超屏 → 不撞墙。**不重叠 + 不翻倍 + 代码块整块高亮 + 留 scrollback** 全满足,
  代价是看不到正文逐字流式(rich 主屏本就做不好)。
- 删整套活动区/flush/块 commit 机制,换 `_thinking_live` spinner + 三事件处理。测试重写为
  spinner 起/切/停 + 落定 `_render_ai` 完整 Markdown 契约(spy console.print,反向实验验能测出翻倍/拆块)。

**测试教训**:验终端视觉行为(不重叠/不翻倍)不能靠 `console.capture()` 数字符串(字节流水账、
transient 擦除不真删字符、Live control 码不走 console.print)——多次"代码全绿但真实终端有 bug"皆此因;
每次改完必须真实终端手测。见 `mydocs/research/2026-08-08-...` 与记忆 rich-live-dedup-not-testable-via-capture。

涉及文件:src/agent_lg/cli/render.py、tests/unit/cli/test_stream_render.py。

## 2026-08-07 — CLI 流式渲染:根治超屏重叠(改追加式打字机)

老 REPL 流式回答用 `Live + vertical_overflow="visible"`,内容超终端高度时光标上移越界、
擦不净 + 重打全文 → **同段正文重叠堆叠多遍**(超长目录列表流式输出必现)。改 `_feed_answer_delta`
为**追加式(append-only)打字机**:每 token 直接 `console.print(end="", soft_wrap=True)`,光标只前进
不回退,从机制上消除"上移擦除"这个动作 → 超屏不再重叠。`_answer_live` 句柄改为 `_answer_open`
bool 标记未收尾行;finalize/异常/task_write 互斥路径改为"补换行收尾 + 清状态"。测试从断言
`_answer_live` 内部句柄改为断言**可观察契约**(正文可见/不重叠/状态清空),新增
`test_long_streamed_answer_no_overlap`(30 行喂 height=10 终端,断言每行只现一次)。

**已知遗留**(不再打补丁,记录于 `mydocs/problems/2026-08-07-cli-stream-render-overlap-and-dup.md`):
追加式无法擦除已打出的纯文本,故含代码块/表格的回答落定重排 Markdown 高亮时**与流式纯文本各现一遍
(翻倍)**;纯文本回答不受影响。"高亮+不翻倍+不重叠+流式可见"四者在 Rich 正常终端流里不可兼得,
交给规划中的 `agent-lg tui`(Textual 新入口)从根解决。

涉及文件:src/agent_lg/cli/render.py、tests/unit/cli/test_stream_render.py。

## 2026-08-06 — OpenAI 协议适配层补齐

补齐 `client_protocol="openai"` 契约腿：GPT-5.x（直连/litellm 网关）+ Gemini/
Perplexity（经 litellm 复用 openai 腿）可用。compat 抽 `_shared.py` 消重四步纯步骤，
新增 `compat/openai.py`；transcript openai 媒体改段后 flush 防多工具批次 400；
model_specs 修 Claude 4.6/4.7/4.8=1M（原被错当 200K）+ 补 gpt-5.x/gemini/sonar 窗口
+ 修 gpt-4.1 精确值。settings/factory/providers 不改（openai 已在 Literal + validator）。

涉及文件：src/agent_lg/llm/compat/{_shared.py(新),openai.py(新),__init__.py,anthropic.py}、
src/agent_lg/transcript/transcript.py、src/agent_lg/llm/model_specs.py、
tests/unit/llm/compat/{test_shared,test_openai,test_dispatch}.py、
tests/unit/transcript/test_derive.py、tests/unit/llm/test_model_specs.py、
tests/e2e/llm/test_openai_protocol_e2e.py。

## 2026-07-27 — RAG hybrid 检索效果量化(多答案黄金集 + 七策略 sweep)+ 展示/超时/并发修复

`feat/rag-hybrid-retrieval` 分支收尾:给 hybrid 补齐量化评测,并修三处支撑性问题。完整报告见 `docs/rag-hybrid-eval-2026-07-27.md`,设计见 `mydocs/specs/2026-07-27-hybrid-search-display-fix-design.md`(本地不追踪)。

**核心结论**:`hybrid+rerank` 是最强组合(两个 md 集全场最高 recall@5:v1 0.882、real-v1 0.668)。反直觉发现:**纯 hybrid 在口语问法 real-v1 上负收益(-0.027)——BM25 单独引入词面噪声**;但配 rerank 把噪声滤掉、真相关救回后 hybrid+rerank 反超所有单一手段(+0.115)。hybrid 与 rerank 是流水线(补候选池+挑对的),不是替代。→ 决策:hybrid 默认关,高价值场景推荐 hybrid+rerank 双开。

**hybrid CLI 展示修复**(`rag/{models,rewrite/fuse,pipeline,search}.py`):hybrid 开启时 search CLI 原显各腿原始分(dense 余弦/BM25 无上界),混列不标来源,读着像"分低的排前面"(排序 RRF rank-based 没错,错在展示口径)。RetrievedChunk 加 `fused_score`/`leg_ranks` 可选诊断字段(默认 None,纯 dense 路径不变);rrf_fuse 加 leg_names 填诊断、同模态多腿取最小 rank 合并;search 显 RRF 融合分 + 腿来源(名次 1-based),rerank 开时标注。

**rerank timeout 根因修复**(`rag/rerank/llm.py` + `errors/types.py` + `rag/settings.py` + `rag/service.py`):同步 `structured.invoke` 无超时,批量评测单次网关 hang 卡死整流程(前作 duretrieval sweep 首跑即卡死,todo.md 登记)。单线程 `ThreadPoolExecutor + future.result(timeout)` 加墙钟硬上界(`RAG_RERANK_TIMEOUT_SEC` 默认 30s,手动 `shutdown(wait=False)` 不 join 阻塞),超时抛 `RerankTimeoutError` 由既有降级分支接住退回原序。未超时行为不变。

**评测框架增强**(`evals/{report,cli,retrieval}.py`):HistoryEntry 加 `strategy` 字段 + `last_entry` 匹配键扩到 `(layer,dataset,strategy)`(21 档交错跑 diff 基线取同策略上一次);`run_retrieval` 加 `concurrency` 题级线程池并发 + 主线程预热 qdrant client 缓存(避免多线程抢 embedded 文件锁)——**60 题 hybrid 档串行 ~480s → 并发 ~13s(~35×)**,21 档全 sweep 从预估 1~2h 降到 ~9min。

**数据集升级为多答案黄金集**(`evals/pool_and_judge.py` 新脚本 + 三集 qrels):单答案 qrels 会把"检索到另一篇同样相关文档"误判未命中,对 hybrid/rerank 不公平。pooling(hybrid 宽召回建候选池)+ LLM relevance judgment(判定每候选相关性)+ g2-only 收口 + 原真值保底,三集统一。均相关/题:v1 2.47、real 3.82、mixed 1.44。`evals/run_mydocs_sweep.sh` 新脚本三集×7档,hybrid 档前校验 sparse config。

**测试**:rerank 超时(_SlowStructured 验墙钟超时退原序,不 mock 被测层)、strategy 字段 round-trip/last_entry 区分/CLI 透传、concurrency 保序等价串行,均补单测。rag+evals 全量绿,全量 1871 passed。

**涉及文件**:`src/agent_lg/rag/{models,rewrite/fuse,pipeline,search,settings,service,rerank/llm}.py`、`src/agent_lg/errors/types.py`、`src/agent_lg/evals/{report,cli,retrieval}.py`、`evals/{pool_and_judge.py,run_mydocs_sweep.sh}`、`docs/rag-hybrid-eval-2026-07-27.md`、对应单测。

## 2026-07-21 — web 前端多会话改造(切会话不断流 + 输入框解耦)

`feat/web-multi-session` 分支(从 main `0fbf5c1` 起,5 task 全流程 SDD,每 task spec+质量双 review,全分支 opus 终审 READY)。闭环手测暴露的两个 web 体验问题:①任务执行时输入框全局锁死不能预写下一轮;②切会话会中断/丢失正在跑的流。设计见 `mydocs/specs/2026-07-20-web-multi-session-design.md`(本地不追踪)。**后端零改动**——后端本就 per-request channel + `create_task(drive_turn)` + ContextVar per-session 隔离,支持多会话并发,瓶颈纯在前端"单当前会话"状态模型。

**根因:前端单会话状态**。`stores/chat.ts` 原是三个平铺 ref(`messages`/`isStreaming`/`currentSessionId`),整个 app 只有"一个当前会话"概念:`isStreaming` 一 true 锁死整个输入框;`send` 的 `AbortController` 是局部变量切走即丢;`loadSession` 清空 messages 从 archive 重放,切走再切回丢 in-flight delta。

**store 改 per-session Map**(Task 1-2)。核心从平铺 ref 改为 `sessions: Map<id, SessionState>` + `currentSessionId` 纯视图指针。`SessionState` 各持 messages/isStreaming/abortController/draft/pendingAttachments。`applyFrame(sid, frame)` 加 sid 参数按会话定位。**切会话不断流的命门**:`send` 里 streamChat 回调闭包锁定 `sid`/`resolvedId`,全程写 `sessions.get(resolvedId)` 而非读 currentSessionId——切会话只改视图指针,运行中的流不受影响,回调仍写正确的旧会话条目。新会话用临时 id `draft-N` 占位,`done` 帧回填真 id 后 `_handleDone` rekey(迁 Map key,仅当用户未切走才迁视图)。`switchSession` Map hit 只换指针(绝不 abort/重放),miss 才 loadSession。

**草稿/附件 per-session + 输入框解耦**(Task 3 + 收尾 fix)。draft/pendingAttachments 从 App.vue 局部 ref 挪进 store 条目,`setDraft`/`addAttachments` 走 `_ensureCurrent()`("打字即建会话")。空输入 guard 提到 `_ensureCurrent` 前防空发送建垃圾会话污染侧边栏。**输入框解耦"能输入"与"能发送"**(用户手测反馈):streaming 时输入框/附件按钮**永不禁**(可预写下一轮问题),仅发送按钮禁(禁重入),任务跑完自动可发。

**侧边栏合并 archive+活跃**(Task 4)。`sessionList` computed 合并 archive metas(`/api/sessions`)∪ Map 活跃会话,Map 优先 seen 去重;活跃会话显绿点脉冲指示器;点击 switchSession。能看到并切到任何正在后台跑的会话(含还未落 archive 的临时新会话)。

**测试红线均守**。被测层是 store 多会话状态机,唯一 fake 的是 `streamChat`/`fetch`(网络边界,等价 mock LLM),绝不 monkeypatch store 自身 action。覆盖:并发 send 状态不串、切会话不 abort、done rekey 迁移、rekey 时用户已切走不拽回视图、切回保留 in-flight、archive 会话重放、草稿 per-session、sessionList 合并去重,加终审补的两条契约断言(finally 用 resolvedId 清 rekeyed isStreaming、send→rekey→refresh 去重端到端)。全量 **39/39 passed** + `npm run build` vue-tsc 0 错误 + vite dist 成功。输入框 disabled 属性变更(项目无组件测试基建,不引入过重依赖)由手测清单 M1 覆盖。

**涉及文件**:`frontend/src/stores/chat.ts`(状态层重构)、`frontend/src/App.vue`(输入框解耦 + 草稿/附件读写 store)、`frontend/src/components/SessionSidebar.vue`(合并列表 + 指示器 + switchSession)、`frontend/src/stores/chat.test.ts`;手测清单 `mydocs/manual-tests/web-multi-session.md`(不追踪)。

## 2026-07-20 — web 端接入权限审批(消除危险命令自动放行的安全洞)

`feat/web-permission-approval` 分支(从 main 起,4 task 全流程 SDD,每 task spec+质量双 review,opus 终审)。补记:此前 changelog 遗漏。解决 web 端**安全洞**——web driver 从不设 `interactive=True`,`check_permission` gate 走 `if not enabled or not interactive: return "allow"` 分支自动放行所有危险命令(CLI 有审批,web 没有)。取向:复用审批内核,补两条反向 transport(不改 kernel)。设计见 `mydocs/specs/2026-07-20-web-permission-approval-design.md`(本地不追踪)。

**反向 transport 五处接线**。(1) `web/frames.py` 加 `PermissionAskedFrame`(request_id/tool_name/args_summary/reason/options)进 Frame 联合;(2) `web/sse.py` `SseTranslator` 翻译 `permission_asked` 自定义事件→帧(纯翻译,不 resolve/collect);(3) `web/routes.py` 加 `POST /api/permission/{request_id}` → `get_pending().resolve(...)`,未知/已完成 request_id → 404(裸 request_id 定位,本地单用户非多租户);(4) `web/driver.py` `drive_turn` 设 `set_permission_context(interactive=True, ruleset=web_state.rulesets.setdefault(...))` + per-session ruleset 持久 + finally discard 挂起 request_id 防泄漏;(5) 前端 `PermissionCard.vue`(流内卡片,允许一次/本会话允许/拒绝三按钮)+ chat.ts `resolvePermission` action。

**断连与 5xx 修复(opus 终审暴露)**。断连时原只 `token.cancel()`(协作式 Event,对 gate 里 `await fut` 裸 await 无效),补 `producer.cancel()`(Task-level cancel 击穿 await 边界)——`_sse` finally 双管取消。前端 `resolvePermission` 区分 404(future 已失效,标 resolved 收尾)vs 5xx(裁决提交失败,不误标 resolved 保卡可重试)。

**测试红线均守**。集成测用真图 + fake LLM(`FakeMessagesListChatModel` 强制 run_shell tool_call)+ 真 gate,不 mock 被测的 driver 编排层:真图审批 allow/deny、per-session ruleset 隔离、断连只清本 session 挂起、drive_turn 设 interactive context。坏的 e2e 空壳替换为该集成测。

**涉及文件**:`src/agent_lg/web/{frames,sse,routes,driver,deps}.py`、`frontend/src/components/PermissionCard.vue`(新)、`frontend/src/components/MessageList.vue`、`frontend/src/stores/chat.ts`、`tests/integration/web/test_driver_permission.py`(新)。

## 2026-07-20 — CLI 外观升级(去框渲染 + `/` `@` 补全下拉)

`feat/cli-appearance` 分支(从 main `eb81b96` 起,11 task 全流程 SDD,每 task spec+质量双 review)。解决两个体验短板:消息框在窗口 resize 后排版稀碎、输入无补全。设计见 `mydocs/specs/2026-07-20-cli-appearance-design.md`(本地不追踪)。

**去框渲染**(Tasks 1-5)。`src/agent_lg/cli/render.py` 全部 `Panel(...)`(共 11 处:answer/thinking/tool_call/tool_result/task_write/recursion/permission/prune/compact/reflection/extension_granted)改为无框呈现:新增 `_labeled_block(label, body=None, *, label_style, indent)` 辅助——dim `step N ·` 前缀标签 + 缩进内容(`rich.padding.Padding`),原 `border_style` 颜色移到标签。彻底删除 `from rich.panel import Panel`。**根因**:Panel 是闭合矩形,打进 scrollback 后字符焊死,终端拉窄时框线折行错位→稀碎;去框后只剩自然折行文本,resize 免疫。保留项:`step` 计数、`task_write` 的 `Live` 原地刷新、`finalize()` 分隔线、`render()` 异常兜底(Task 5 回归护栏坐实未破坏)。

**`/` `@` 补全下拉**(Tasks 6-10)。新增 `cli/completion.py`:`ReplCompleter(Completer)` —— `/` 行首触发列 slash 命令(读 `slash.py` 新增公开薄封装 `command_names()`/`help_for()`,含说明 meta);`@` 触发对文件做大小写不敏感子串匹配。`iter_attachment_files(root, limit=500)` 枚举 cwd 下**图/PDF**文件(对齐 `attachments.SUPPORTED_MIMES`,复用 `tools.grep._NOISE_DIRS` 跳噪声+dot 目录,limit 截断)。接进 `stdin_source.py` 的 `PromptSession`(`ThreadedCompleter` 包裹不阻塞输入,`completer=None` 时行为同现状),`repl.py` 注入 `ReplCompleter(Path.cwd())`。现有 SIGINT/Ctrl+C/read_line 逻辑零改动。

**已知缺口**:`@` 补全仅图/PDF,文本文件(.py/.md)引用未实现(需扩展 attachments 解析+消息链路,已入 todo backlog)。

**涉及文件**:`cli/render.py` `cli/completion.py`(新) `cli/stdin_source.py` `cli/slash.py` `cli/repl.py`;测试 `tests/unit/cli/test_render_boxless.py`(新) `test_completion.py`(新) `test_slash_public.py`(新) + 现有 `test_render.py` 断言适配(Panel 类型断言→渲染文本+无框字符断言)。

## 2026-07-20 — MCP 并行加载 + per-server 连接超时(启动不再被串行/hang server 拖慢)

`feat/mcp-parallel-connect` 分支(从 main `ec32281` 起,4 task 全流程 SDD,每 task spec+质量双 review,核心改动 opus 审)。消除 MCP 启动两个短板:多 server **串行连接**(耗时相加)+ **无连接超时**(一个 hang 的 stdio server 无限拖住启动)。

**根因:串行约束已过时**。`b474712`(07-07)当年因 anyio task-affinity 契约把 `McpManager.start()` 改成串行 for-await;但 `10714a9`(07-14)「形态①」把每个连接的 anyio CM enter/exit 搬进各 `McpClient` 自己的 `_lifecycle` task 后,anyio 同-task 契约由 client 内部满足,与 Manager 用哪个 task 调 connect 解耦——那条串行约束就失效了,只是注释没删成了残留。真 SDK 实测两个 filesystem server `asyncio.gather` 并行 connect 无 "cancel scope in a different task"。设计演进详见 `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md` §8。

**并行 connect**(`src/agent_lg/mcp/manager.py`)。`start()` 串行 for-await → 先同步建好所有 client 并统一发 `start` 事件(用户一开始看到全部 N 个正在连),再 `asyncio.gather(*[_connect_one(c) ...], return_exceptions=True)` 并行。N 个 server 从"耗时相加"变"取最慢一个"。banner 按 name 建 key,天然支持乱序刷新,零改。**对外 start() 签名/start-before-assemble 流程不变**,调用点(repl/oneshot/web)零改。

**per-server 连接超时**。新 setting `mcp_connect_timeout_sec`(默认 15s,`alias=MCP_CONNECT_TIMEOUT_SEC`,`gt=0`),语义区别于工具调用超时 `mcp_timeout_default_sec`(60s,"工具跑多久"):连接超时是"连不上多久放弃"。`_connect_one` 用 `asyncio.wait_for(client.connect(), timeout)` 包,`config.timeout` 每-server 覆盖。超时/失败标 failed 不影响其他,failed server 工具不进 LLM 表(现有隔离契约)。

**顺带根治 client 层真 bug(e2e 暴露)**。超时收尾链暴露 `McpClient.disconnect()` 在 `_lifecycle` task 卡于 `session.initialize()`(子进程起了但握手 hang)时会**无限挂死**——`_stop` event 只解 park 阶段阻塞,对 SDK 内部 I/O 无效,`await _lifecycle_task` 永久等待,子进程成僵尸。根因修:`disconnect()` set stop 后 `await asyncio.sleep(0)` 给一个优雅退出机会,再 `_lifecycle_task.cancel()` 兜底强制中断(`_enter_connection` 的 `except BaseException: aclose()` 链保证子进程被关);联动修 `_lifecycle.finally` 的 `connecting→failed` 转换。这个 bug 独立于并行就存在(串行时握手 hang 同样挂),并行的"超时后调 disconnect"让它成常规路径才暴露。

**测试红线均守**。单元测(fake client 是允许边界,不 mock 被测的 Manager 编排层):并行性靠计时 `<0.45s` 证明真并行、超时靠 `disconnect_called` 断言、失败隔离/progress 事件完整/per-server 覆盖各覆盖。改写了 `test_manager_start_stop_serial_task_affinity`——它断言"同一 client connect/disconnect 同 asyncio task",这是形态①前已不存在的约束(gather 必把协程包进子 task),改为断言真契约(并行都 connected + disconnect 干净);真 anyio 契约由 e2e(真 SDK)守。e2e 新增两个(真 npx 子进程,现有 skipif npx 门控):并行连两 server 无 cancel-scope warning、超时 `sleep 600` 子进程无僵尸(os.kill 存活探测,pids 非空断言防假绿)。全量 **1748 passed / 12 skipped / 5 xfailed / 0 failed**。

涉及文件:`src/agent_lg/config/settings.py`(新 setting)、`src/agent_lg/mcp/manager.py`(并行+超时)、`src/agent_lg/mcp/client.py`(disconnect cancel 收尾)、`tests/unit/config/test_settings.py`、`tests/unit/mcp/{test_manager,test_lifecycle}.py`、`tests/integration/mcp/test_filesystem_e2e.py`。

## 2026-07-20 — 修记忆提炼/召回 list 字段兼容 JSON 字符串(bedrock 序列化)

手测代码工具时发现记忆后台提炼路2 报 `memory extract: parse failure`——bedrock claude 把 `memories` 数组序列化成 JSON 字符串 `'[{...}]'` 传进 tool_use,pydantic 校验 `list[ExtractedMemory]` 字段收到 `str` → `parsed=None` → 这轮提炼静默作废(不崩主流但记忆功能实际残废)。同源风险:召回选择器 `RecallSelection.selected_files: list[str]` 走同样的 `call_structured`,bedrock 也可能序列化成字符串 → 召回静默失败。根治:两处 list 字段加 `field_validator(mode="before")` 共用 `_coerce_json_list`(str→json.loads,解析失败或非 list→降级空列表,非 str 原样透传)。验证:`model_validate` 是 langchain `with_structured_output(function_calling)` 内部校验入口,validator 在此路径确认触发。补 7 个单测(memories/selected_files 各覆盖 JSON 字符串救回/垃圾降级/正常 list 不受影响)。全量 1739 passed。涉及文件:`src/agent_lg/memory/models.py`、`tests/unit/memory/test_models.py`。

## 2026-07-20 — 修 media 集成测长期隔离缺陷(全量首次 0 failed)

`test_media_read_integration.py::test_wrapped_read_media_through_toolnode_preserves_attachment` 是一个长期存在的 flaky test(自 commit `0a62b41` 该文件诞生即坏)。根因:测试 `monkeypatch.chdir(tmp_path)` 后,`wrap_tool` 审批关口内部 `get_settings()` 读不到项目根的 `.env` → `LLM_API_KEY` 缺失 → `ConfigError` → 工具返 error ToolMessage(artifact=None) → 断言 `artifact is not None` 挂。全量跑时靠 `get_settings` 的 `lru_cache` 偶然残留带 key 的 Settings 有时通过,单独跑必失败——典型环境依赖导致的伪稳定测试(撞 CLAUDE.md 测试红线精神)。同文件第二个测试 `test_assemble_tools` 作者已踩坑并规避(chdir 前构造 Settings)。修:失败测试在 chdir 前 `setenv LLM_API_KEY + LLM_API_PROVIDER=openai`(直连场景最小配置,避 litellm 网关多字段校验)+ `cache_clear`,finally 再 clear 防污染后续依赖真 .env 的测试。全量回归首次 **1733 passed / 0 failed**(此前一直 1 failed)。涉及文件:`tests/integration/tools/test_media_read_integration.py`。

## 2026-07-19 — 代码编辑与检索工具(edit_file/multi_edit/grep_search/ls)

`feat/code-edit-search-tools` 分支(从 main `691aac3` 起,6 task 全流程 SDD,每 task spec+质量双 review)。给工具层补齐代码 agent 核心缺口:局部编辑 + 内容检索 + 目录列举。对标 CC 的 Edit/MultiEdit/Grep/LS、opencode 的 edit/grep。设计文档在 `mydocs/`(本地不追踪)。

**动机**。原 `BUILTIN_TOOLS` 只有 6 个,改代码只能 read_file 全文→LLM 重生成→write_file 整文件覆盖(token 爆炸 + 易篡改无关行 + 空 content 自陷循环);搜内容只能 run_shell 套 grep(慢 + scope 易爆 + 非结构化)。本轮补 4 工具后 BUILTIN_TOOLS 扩到 10 个。

**edit_file / multi_edit**(`src/agent_lg/tools/edit.py`,新文件)。old/new 字符串替换,**严格字面匹配**(含空白/缩进不归一化):命中 0 次报 not found、命中 >1 且非 replace_all 报 matches N(让 LLM 加上下文使唯一)、replace_all=True 全替换。共享内部引擎 `_apply_edit`(纯函数抛 ValueError)/`_resolve_in_cwd`/`_read_text_file`。multi_edit 复用同引擎做同一文件顺序批量编辑,**原子性**:内存里顺序应用完全部 edits 最后才 write_text 一次,任一处失败则整个文件不写盘(报 edit #i failed)。写回字节上限 200KB。均为写操作,接审批 ask 档。

**grep_search**(`src/agent_lg/tools/grep.py`,新文件)。rg 优先 + 纯 Python 回退:`_detect_rg` 跑 `rg --version` 验证输出含 "ripgrep" 才认(防 shell alias/函数劫持——用户 shell 里 rg 常是 wrapper);检测失败回退 `os.walk + re`,原地过滤 dot 目录(dirnames[:]=)阻止下降进 .git,二进制/非 utf-8 read 抛异常跳过。两层都锁 cwd、结构化输出 `相对路径:行号:内容`(单行截断 200 字符)、结果上限截断带提示。只读,默认放行。

**ls**(`src/agent_lg/tools/filesystem.py` 追加)。单层列目录,目录排文件前各组字母序,目录带尾 `/`、文件带 `_human_size`(0B/1.5K/2.0M);跳 dotfile、空目录返 "(empty directory)"、超上限截断。只读,默认放行。

**接线 4 处**。`tools/__init__.py`(BUILTIN_TOOLS + __all__ 补 4 工具);`permissions/rules.py`(_DEFAULT_ALLOW 加 grep_search/ls、_DEFAULT_ASK 加 edit_file/multi_edit,evaluate 七步逻辑零改);`permissions/defaults.py`(is_sensitive 写路径检查从 write_file 扩到 _WRITE_TOOLS={write_file,edit_file,multi_edit},写 .git//.ssh/ 等强制 ask);`prompts/react.py`(工具段补 4 行 + 顺手修既有矛盾:第 23 行"文件路径总是写绝对路径"与所有文件工具 cwd-relative 锁定契约冲突,改成引导相对 cwd 路径)。

**测试红线均守**。全单元测,真实临时文件系统不 mock 被测层;grep rg 路径专属测试直调 `_grep_rg`——rg 不在时 `_detect_rg` 返 None 使测试真失败匹配 `xfail(strict=True)`(旧写法调 grep_search 会静默回退 Python 照样 pass → XPASS-strict 反 FAIL,已修);monkeypatch `_detect_rg` 只换环境探测非被测检索逻辑。全量 1730 passed / 12 skip / 5 xfailed(唯一失败是 pre-existing 的 test_media_read_integration,分支起点即坏,与本改动无关)。

涉及文件:`src/agent_lg/tools/edit.py`(新)、`src/agent_lg/tools/grep.py`(新)、`src/agent_lg/tools/filesystem.py`(加 ls/_human_size)、`src/agent_lg/tools/__init__.py`、`src/agent_lg/permissions/{rules,defaults}.py`、`src/agent_lg/prompts/react.py`、`tests/unit/tools/{test_edit,test_grep,test_filesystem,test_registry}.py`、`tests/unit/permissions/{test_rules,test_safety}.py`。

## 2026-07-19 — 长期记忆子系统 MVP(跨会话偏好/事实沉淀)

`feat/long-term-memory` 分支(22 commit,从 main `d561edc` 起,13 task A1-A6 + B1-B7,全流程 SDD,每 task spec+质量双 review)。给 agent 加**跨会话长期记忆**:agent 可在对话中主动记录用户偏好与事实,也可在每轮末自动提炼,下次会话启动时召回注入 system。对标 CC 的 CLAUDE.md + MEMORY.md 机制,设计上做了 single-flight 调度 + cursor 水位 + 两级 system 注入。设计文档在 `mydocs/`(本地不追踪)。

**子包结构**(`src/agent_lg/memory/`)：`paths.py` 路径解析(`.agent-lg/memory/`、CLAUDE.md、MEMORY.md 索引)；`models.py` pydantic 数据模型(MemoryEntry / MemoryType)；`store.py` MemoryStore(frontmatter YAML + flock 读写 + 索引 replace-append)；`recall.py` recall_memories 召回选择器(小模型 Top-K + freshness 告警,今日可注入)；`system_prompt.py` build_memory_system_suffix 两级注入(CLAUDE.md 全量 + MEMORY.md 索引进 system;Top-K 正文进 messages 尾)；`prompts.py` 四段式提炼判据 prompt + REMEMBER_TOOL_GUIDANCE(含 CC 精髓:"即使用户要求也不记"/"反问什么是非显然的")；`graph.py` memory graph(extract 判断 + write 落盘,独立编译,不 import graphs/)；`cursor.py` CursorStore per-thread 提炼水位(set 原子写 temp+os.replace,消除 partial-read 竞态)；`scheduler.py` MemoryExtractionScheduler single-flight(inProgress+单槽 pending stash-latest,trailing 迭代不递归)；`assembly.py` 中央装配层(build_memory_components / MemoryComponents / run_turn_with_memory,recall 预取+system suffix+remember 工具+turn 后 fire-and-forget schedule)。

**两条写路径**。路1:remember 工具(主 agent 主动记,subagent 工具表不含 remember——subagent 装配在后,有守护测);路2:memory graph(turn 末后台提炼兜底,fire-and-forget,scheduler 单槽合并多轮)。记忆库存 `.agent-lg/memory/`(gitignored),每条含 topic frontmatter(origin_session_id/created_at/type/tags)。

**读链路**。每轮 start 前召回 Top-K,两级注入:CLAUDE.md+MEMORY.md 索引进 system(cache 友好);记忆正文按 Top-K 进 messages 尾 system-reminder,带 freshness 告警。仅主 agent 生效,subagent 不召回不提炼(对齐 CC !agentId 设计)。

**调度与水位**。scheduler single-flight 保证同一 thread 同时只跑一次提炼;cursor 落盘水位确保进程秒退后下次补提炼不重复;turn 末 fire-and-forget 不阻塞主流。

**CLI 接线**。repl + oneshot 已接 run_turn_with_memory;web/driver 接线延期(需给 WebState 加 memory_components 引用,当前 flags-off 等价不崩)。

**图拓扑零改动**。memory graph 独立编译;call_llm 用 Callable provider 注入绕开 graphs/ import memory/ 的分层红线;react.py 零 memory import。

**测试红线均守**。FakeClient 只替 LLM 边界,MemoryStore/scheduler/graph 真跑;缺 key 用 xfail(strict=True) 不静默 skip(B7 E2E);失败一律 warn 不崩主流。全量 1693 passed / 11 skip / 4 xfailed(B7 E2E 无真 key)。

**终审阻塞修复(commit `b9b6996`)——召回改投影层动态注入**。opus 终审发现唯一 merge blocker:召回正文原作 `UserText` 进 `build_turn_inputs` → `inputs.transcript`(operator.add 累积)+ `entry_archive_parts`(写 archive),导致每轮变的召回上下文作为伪历史跨轮重放、并随天数变陈旧持久化到 archive(resume/web 共享会话)。根治:召回下沉到投影层动态注入(对齐 CC「不作为历史消息,而是动态 prompt 注入」)——`graphs/react.py` 的 `build_react_graph`/`_make_call_llm` 加 `recall_provider`,`call_llm` 内投影后临时追加一条 `HumanMessage`,仅本次调用可见,绝不写 transcript(不进 checkpoint 累积/archive),零 memory import 守分层红线;`build_turn_inputs` 去 `recall_reminder` 参数还原污染;`run_turn` 对记忆无感;`memory/assembly.py` 加 per-turn `_recall_holder`(turn 前写、finally 清)。测试重写 `test_recall_wiring` 到新契约(核心不变式:读 checkpoint state 断言召回绝不进 transcript)。

涉及文件:`src/agent_lg/memory/`(新子包,11 文件)、`src/agent_lg/graphs/react.py`(call_llm Callable provider)、`src/agent_lg/cli/repl.py` + `cli/oneshot.py`(接线)、`src/agent_lg/config/settings.py`(memory 配置字段)、`tests/unit/memory/`(全覆盖)、`tests/integration/memory/test_memory_isolation.py`、`tests/e2e/memory/test_memory_e2e.py`。

## 2026-07-19 — 工具执行人工审批系统(MVP)+ 审批 SIGINT 修复 + reflect 连线暂切

`feat/tool-permission` 分支(12 commit,`--no-ff` 合入 main `baf53b3`→`ed4cc9a`)。给 agent 的工具执行加人工审查关口——写/执行类工具执行前暂停问人(allow/deny),只读类放行。对标 cc(`bridgePermissionCallbacks`)/oc(`permission/index.ts`)的"工具白名单 + 危险操作弹确认",两者核心一致:三档决策 + Promise 挂起 + 核心不认识 UI。全流程 brainstorm→spec→plan→SDD(6 task 各 spec+质量双 review)→opus 整分支终审。spec/plan/problems/手测均在 `mydocs/`(本地不追踪)。

**审批系统 MVP**。新建 `src/agent_lg/permissions/` 纯决策子包(不依赖 tools/cli/graphs/runtime):`rules.py::evaluate` 短路纯函数(safety→工具名 deny→ask→matcher→allow→默认档→passthrough归一ask,deny/safety 优先于 allow 的 fail-safe)、`defaults.py::is_sensitive` 不可绕过的 safety_check(rm -rf/sudo/写 .git、.claude、.ssh 等,即使 session always 也强制 ask)、`matchers.py` 内容 glob matcher(框架不懂命令/路径,交工具自解释)、`pending.py::PendingApprovals`(request_id→asyncio.Future 注册表,竞速守卫,web 未来复用只换 transport)、`gate.py::check_permission` 编排。默认档:只读(read_file/glob_search/doc_search/web_search/task_write/spawn_subagent)allow、写与执行(write_file/run_shell)ask。

**挂起机制:wrap_tool 内 await Future,对 LangGraph 图零侵入**(不用 interrupt——它依赖 checkpoint 重放节点会与既有 astream_events/cancel/recursion 补偿纠缠)。审批点插在 `wrap_tool._runner`(统一关口,内置/RAG/MCP/subagent 工具全经此,无绕过);ask 时发 `adispatch_custom_event("permission_asked")` + await future,CLI renderer 监听问 stdin,答案经注册表回填。审批 await 在工具 wait_for timeout 之外(等人可无限等)。settings 开关 `PERMISSION_ENABLED`(默认开)+ oneshot/非交互(interactive=False)降级 allow 不挂起(显式判定+日志)。记忆:once/session(内存)。**留 backlog(已铺路)**:web 审批(复用注册表+DTO+事件三件套)、subagent 权限收窄、配置持久化、PermissionMode、reject_all 接进 turn 级 cancel(并发审批兜底)、safety 多空格/管道变体。

**手测揪出并修复 2 个 SIGINT bug**(逻辑层测不到的键盘交互,systematic-debugging 定位)。① 审批 Ctrl+C 曾被 `except BaseException` 吞成 deny(KI/CancelledError 是 BaseException 非 Exception 子类)→ 工具 error → 图继续 → 误触发 reflect;② 收窄后裸 raise KI 又崩顶层(审批用裸 PromptSession,重犯 2026-07-08 已修的 pt 默认 c-c binding 抛 KI 坑)。终修:审批 PromptSession 装自定义 c-c binding(复用 StdinInputSource 范式)`cancel_event.set()+app.exit()`,Ctrl+C 走既有软路径,与"任务期 Ctrl+C"完全同构(走同一套 cancel 补偿,Part 序列逐字一致)。诊断存 `mydocs/problems/2026-07-19-approval-prompt-bare-session-sigint.md`。

**reflect 连线暂时切断**(`08b6f9b`)。手测发现"多次取消同一命令后正常问答必触发 reflect",复现坐实根因:`_repeated_tool_args` 规则只比 ToolCall 签名、不看调用是否被取消/失败——反复调同一命令+取消,cancel 补偿留下的重复 ToolCall(status=cancelled)被误判为 agent 卡死。对照实验证明与审批/取消机制无关,是规则本身语义缺陷。切断:`route_after_agent` 直接 END,不调 should_reflect。**零删除**——reflect 节点/边/state 字段全保留,恢复只需还原一个分支;4 个断言 reflect 行为的测试标 `xfail(strict=True)`(恢复时提醒取消)。reflect 最终去留(彻底移除/保持切断/改按调用结果过滤)待决。

全套 1565 passed / 4 xfailed / 0 failed。涉及文件:`src/agent_lg/permissions/*`(新子包)、`tools/wrap.py`(接入)、`cli/{render,permission_prompt,repl,main}.py`、`config/settings.py`、`graphs/react.py`(reflect 切断)、对应 tests。

## 2026-07-19 — RAG 评测集扩充(多文档类型)+ rerank 多类型场景评估

目标:评估 rerank 在 md/docx/pdf **多文档类型**场景下的表现。先补数据缺口——原 `mydocs-real-v1`(40 条)qrels **全是 md,0 pdf/0 docx**,无法评估多类型;库里非 md 文档仅 8 篇(4 pdf + 4 docx),且现有合成脚本 `_sample_docs` 不能按类型过滤(108 个 md 会淹没采样),故走**手写黄金集**。

**新建 `mydocs-mixed-v1`**(16 条,`match_mode=source`)。8 篇非 md 各 2 条真实口语化 query(术语错位风格,同 real-v1 调性),qrels 手标。标注中逮到一个**真实 badcase**:英文 pdf `UG_sysarch-assignment-1`(仅 2 chunk)被同主题中文 docx `SoftArch-assignment2` 淹没 → 给 query 加文档独有锚点(Software System Design / 25 分 / 4 individual tasks / tactics)后 rank 1。

**`mydocs-real-v1` 扩充 40 → 60 条**。从库里 68 个未覆盖 md source 挑 20 篇主题分散的(mcp/subagent/multimodal/compaction/sigint/web-shell/qdrant/skill/cli 等)补 query。标注中修 3 条 spec/plan 混淆(q051/q054/q059):query 问"设计/为什么",语义本应命中 spec 而非 plan,golden 由 `plans/*` 改回更贴切的 `specs/*`(检索召回其实是对的)。

**rerank 评估(top-k=5,rewrite 全关,唯一变量 rerank on/off)**。四组正式跑:

| 集 / 指标 | recall@5 OFF→ON | mrr OFF→ON | ndcg@5 OFF→ON |
|---|---|---|---|
| `mydocs-real-v1`(纯 md,60 条) | 0.500 → **0.683** | 0.296 → **0.545** | 0.348 → **0.581** |
| `mydocs-mixed-v1`(pdf+docx,16 条) | 0.875 → **1.000** | 0.844 → **0.938** | 0.852 → **0.954** |

**结论**:rerank 两场景**全指标正收益、无一负向**(印证 `.env` `RAG_RERANK_ENABLED=true`)。纯 md 增益反而更大(mrr +0.249 vs +0.094)——因两集 OFF 基线悬殊:纯 md 是"口语化+术语错位"难 query,初排召不准,rerank 纠偏空间大;多类型那 8 篇主题区分度高(作业/面经/政策/模板),初排就基本对,rerank 只把顺序调到满分。**决定 rerank 收益的是 query 难度与文档间区分度,不是文件类型**。

涉及文件:`evals/datasets/mydocs-mixed-v1/{manifest,queries,qrels}.jsonl`(新建)、`evals/datasets/mydocs-real-v1/{queries,qrels}.jsonl`(40→60)。评测 run 存 `evals/runs/`(不追踪)。

## 2026-07-18 — RAG pdf 标题识别改进:PyMuPDF4LLM Layout 版面分类替代字号启发式 + splitter Bug1 修复

`feat/rag-pdf-layout` 分支(8 commit,ff 进 main `07832f6`→`b283fae`)。承接上一轮 pdf 支持暴露的策略缺陷(`mydocs/problems/2026-07-18-pdf-heading-heuristic-weak.md`),把标题识别的**判断单位从"字号几何"升级到"版面元素类别"**。经两轮实测 spike 坐实方向(Layout API 可用性 + 表格双通道/坐标系),brainstorm→spec→plan→SDD 全流程。许可:PyMuPDF 系 AGPL,已确认项目发布方式可接受。

**换库(parse 层整体重写)**。依赖 `pdfplumber` → `pymupdf4llm`+`pymupdf-layout`(pdfplumber 全仓零残留;reportlab 仍 dev 造真 pdf)。`PdfParser` 用 `pymupdf4llm.use_layout(True)` + `parse_document(fitz.open(path), force_text=True)` 拿到带 `boxclass` 的版面元素,映射到现有 `Block`:section-header/title→HEADING(level=header_level,兜底1)、text/list-item/caption/footnote→TEXT、table→`box.table["extract"]` 压平复用 `_flatten_table`、page-header/footer/picture/formula→丢弃、未知 boxclass→保守 TEXT。映射逻辑抽成纯函数(`_classify_box`/`_items_to_blocks`)可脱离 pdf 单测。`parse_document` try/except 返空文档逐份兜底。**Block 中间契约零改动**——换库是 parser 内部实现替换,消费方无感。

**两层护栏(都在 parser 层,不外溢到通用 splitter)**。① 跨页重复页眉检测:归一化 heading 文本在 ≥3 个不同页出现 → 判页眉丢弃(解 Layout 认不出的幻灯片式重复页眉,`_HEADER_REPEAT_MIN=3`,按不同页 set 计数非出现次数)。② heading_ratio 降级:剔页眉后 heading 占比 >0.4 **且** kept box 数 ≥8(`_DEGRADE_MIN_BOXES`,防短文档误降级)→ 整篇 heading 改 TEXT(section 自然为空,靠 TEXT 聚合切分),仅改 kind 不丢内容。

**splitter Bug1 修复(split 层通用缺陷,非 pdf 独有)**。连续 HEADING 之间无新正文时,flush 后 current 携带的 overlap 正文被反复 emit(用户实测"3 条 text 相同仅 section 不同")。加 `has_new_content` 标志:flush 时 current 纯 overlap 携带则不 emit。不回归正常 overlap 携带(`test_block_level_overlap_is_whole_paragraph` PASS)。

**真实验证(4 份 pdf 增量+召回,与首轮对比)**。`+47/-224/=3357`(-224 是首轮 pdfplumber 旧 chunk 替换)。首轮 3 个关键问题全部改善/修复:PDF1 Bug1 重复 chunk **已解决**(47 chunk 无文本重复)、封面装饰字已归 TEXT;PDF4 首轮**零标题→9 个正确 HEADING**(召回 score 0.77);PDF3 误判 **26%→13.04% 减半**;PDF2 heading_ratio 0.60 正常触发降级护栏。

**质量**。SDD 全流程,每 task spec+质量双 review。修了 2 个缺口:Task2 删旧测留下的空表跳过覆盖缺口(补 5 个 `_classify_box` 空表纯函数测)、Task4 reviewer 逮到的**降级护栏短文档误伤 Important**(1 标题+1 段→Layout 合 1 box→ratio 0.5>0.4 被误降级,违背 spec"宁漏勿误伤"——加最小 box 门槛修)。opus whole-branch 终审**可合并**,逐路径验调用顺序无双重计数、splitter 状态机无丢内容、跨修改正交。全套 1527 passed/11 skipped。

**留 backlog(不阻断)**:① `_TEXT_CLASSES` 死代码常量(行为靠 else fall-through 正确);② 既有 heading 测依赖 Layout 分块把正文切够 box(pymupdf4llm 已 lock `==1.28.0`,升级期回归监控);③ `_HEADER_REPEAT_MIN=3` 对只跨 2 页的页眉偏保守(PDF1 `n迭代一问题汇总` 未被剔,但 Bug1 已修故不再重复,仅多一层 section)。

涉及文件:`src/agent_lg/rag/parse/pdf.py`(重写)、`src/agent_lg/rag/split/block_aware.py`、`tests/unit/rag/parse/test_pdf.py`(重写)、`tests/unit/rag/split/test_block_aware.py`、`tests/integration/rag/test_pdf_pipeline.py`、`pyproject.toml`/`uv.lock`。

## 2026-07-18 — RAG 文件类型底座:pdf 支持(字号启发式恢复标题 + 表格压平)

`feat/rag-pdf-parser` 分支(4 commit,ff 进 main `d538937`→`55d3e07`)。文件类型底座第二块:让 RAG 支持有文本层 pdf 入库。复用 docx 轮定下的"parser 收路径"二进制入口,新增 PdfParser。范围经 brainstorm 锁定:**只做有文本层 pdf,OCR 不做**(扫描件/图片型页 warning 跳过)——避免引入 tesseract 系统依赖或云 API 数据外发,与本地 RAG 原则一致。

**PdfParser(parse 层新增)**。`pdfplumber`(生产依赖)+ `reportlab`(dev,造真 pdf 测试)。逐页 `extract_text_lines()` 抽正文行,综合判据恢复标题:`size > base_size`(必要,base=全文正文字号众数)且 `bold or is_short`(行宽<base×0.6)至少一 → HEADING;**全文级字号分档**(所有标题字号去重排序,最大→level 1)映射 level,喂进 splitter 形成 `h1 > h2` section 路径。表格 `find_tables()` 抽出压平成 TEXT(复用 docx 的 ` | ` 逻辑),正文行 top 落在表格 bbox 纵向区间内则从正文排除(去重),正文+表格按 top 合并排序保交错。图片型页(0 字符)逐页兜底跳过,不整篇失败。`build_parser` 加 `.pdf` 分派,`_DEFAULT_PATTERNS` 加 `*.pdf`。

**真实验证**。`test_rag/pdf/`(4 个真实 pdf:3 中文作业说明 + 1 SAP 英文政策)增量入库 +96 新增、旧内容 3485 未变;4 个 pdf 全部检索命中,实战确认:中英文都能抽、section 从字号标题恢复(`软件工程与计算Ⅲ > 软件学院-2026 > ...`)、表格 ` | ` 压平进 chunk。

**质量**。SDD 全流程,每 task spec+质量双 review(修了 3 个 Minor:未用 import、防御 docstring、间接断言收紧),opus whole-branch 终审**可合并**,八条契约核对通过,重点确认 section 语义链路(字号标题→level 稠密分档→splitter `section_path[:lvl-1]`)端到端打通。全套 1517 passed / 11 skipped。

**实测暴露的策略缺陷(记 `mydocs/problems/2026-07-18-pdf-heading-heuristic-weak.md`,不阻断合并,独立改进轮)**:
- **splitter Bug1(通用,非 pdf 独有)**:连续 HEADING 之间无正文时,overlap 机制把同段正文在每个 section 下重复 emit(用户实测"3 条 text 相同仅 section 不同")。md/docx 有封面/目录页同样中招。
- **标题策略弱**:字号启发式假设"正文单一字号"不成立——assignment2.pdf **26% block 被误判标题**(12.0 正文行 >众数10.4 + 加粗被放行);封面装饰字/页眉被当标题污染 section;SAP 政策(字号无层次)**0 标题**退化纯文本流。根因:只用几何信号,缺结构(编号/标题需正文跟随)、位置(页眉页脚/封面)、字号聚类信号。与"解析质量自检"backlog 同源,待外部求助定策略方向。

涉及文件:`src/agent_lg/rag/parse/pdf.py`(新)、`src/agent_lg/rag/{service,indexer}.py`、`src/agent_lg/rag/parse/models.py`、`tests/unit/rag/parse/test_pdf.py`(新)、`tests/integration/rag/test_pdf_pipeline.py`(新)、`tests/unit/rag/test_service.py`、`pyproject.toml`/`uv.lock`。

## 2026-07-18 — RAG 文件类型底座:docx 支持 + Parser 契约改路径

`feat/rag-docx-parser` 分支(叠在 `feat/rag-query-rewrite` 上,一并 ff 进 main)。为"多文件类型底座"落地第一块:让 RAG 支持 docx 入库(文本为主),并把解析层接口改成收路径,为后续 pdf/excel 统一二进制入口。动机:真实本地知识库混着 docx/pdf/excel,在只有 md/txt 的残缺库上做的评测无法外推——先补底座、完整入库,评测才真实。

**架构改造:Parser 契约 `str`→`Path`**。`Parser.parse(text: str)` → `parse(path: Path)`,读文件职责从 `indexer` 下沉到各 parser。md/txt 内部自己 `read_text()`,**解析逻辑逐字节不变**(回归护栏锁死);indexer 删掉外层 `read_text` try 块,读取/解码错误改由通用 `except Exception` 兜底 skip(行为等价)。这样 docx 等二进制格式各自决定怎么读,pdf/excel 后续复用同一入口。

**DocxParser(parse 层新增)**。`python-docx`(唯一新依赖)遍历文档 body **底层 XML**(`w:p`/`w:tbl`,而非拼 paragraphs+tables——那样丢交错顺序),压平成统一 `list[Block]`:标题样式 `Heading 1~9`→HEADING(level=N)、`Title`→HEADING(level=1)、正文→TEXT、空段落跳过;表格压平成 TEXT(单元格 ` | ` 连接、行 `\n`,全空表跳过);图片丢弃。`build_parser` 加 `.docx` 分派,`_iter_files` 的 `_DEFAULT_PATTERNS` 加 `*.docx`。`.doc` 老格式不支持(落兜底解码失败 skip)。

**真实混合库验证**。`test_rag/`(4 个真实 docx + 108 md)增量入库 +81 新增、旧内容 3404 未变(增量 diff 正确);4 个 docx 全部检索命中,实战确认:多级标题→section 路径(`八、复习抓手 > 1. 复习抓手`)、表格压平可检索(`等级 | 典型名称 | 职责证据…`)、长文走切分、跨文件语义召回。

**review 抓到的问题(全修)**:
- Critical(300f4f7,task review 逮到):接口迁移漏改唯一生产调用点 `indexer.py`——仍传字符串给已收 Path 的 parse,`build_index` 会崩。根因是计划把 indexer 下沉错放到后续任务,导致中间态生产代码不可用。修:读取下沉并入接口迁移任务,行为等价。
- Minor(f5cb63a):标题正则 `\d`→`[1-9]`(原会把 `Heading 0` 误判 level=0)+ 全空单元格表格返回 None 跳过(原产出 `"|"` 噪声块)。
- 终审(opus whole-branch)裁决**可合并**:接口迁移完整无残留、读取下沉行为等价、md/txt 逐字节不变、DocxParser 交错顺序真遍历 XML、测试真造 docx 不 mock 被测层,六项核对通过。留 backlog:docx 水平合并单元格文本按 grid 位重复(不崩、spec 未要求);`locator["para"]` 语义(无消费方)。

涉及文件:`src/agent_lg/rag/parse/docx.py`(新)、`src/agent_lg/rag/parse/{base,markdown,text,models}.py`、`src/agent_lg/rag/{indexer,service}.py`、`tests/unit/rag/parse/test_docx.py`(新)+ `test_{markdown,text}.py`(迁移)、`tests/integration/rag/test_docx_pipeline.py`(新)、`pyproject.toml`/`uv.lock`。全套 1509 passed / 11 skipped。

## 2026-07-18 — RAG 问题重写(query rewriting)+ 外部标准评测集验证

`feat/rag-query-rewrite` 分支(从 main 871d148 起)。给检索链加可插拔问题重写层,并引入真实问法/外部标准数据集验证其效果。**零新第三方依赖**(复用 create_chat_model)。

**问题重写功能(rag 层)**。新建 `src/agent_lg/rag/rewrite/`:`QueryRewriter` Protocol + `RewriteResult(queries, filter)`(接口设计成能容纳规范化/multi-query/decomposition/step-back/HyDE/self-query 全族,首轮实现前两个)+ `rrf_fuse` RRF 融合纯函数(多查询结果按排名融合去重,multi-query/未来 hybrid 共用)+ `NormalizeRewriter`(单 query 规范化)+ `MultiQueryRewriter`(N 变体 + 原 query 保首位)。`build_query_rewriter` 开关(默认关 `RAG_QUERY_REWRITE_ENABLED`)+ `Retriever` 注入。pipeline `retrieve` 重构成统一链路:重写→N腿召回(each fetch_k)→RRF融合→rerank(用原 query)→收窄 top_k;rewriter=None 退化成现行为(零破坏,回归护栏锁死)。降级契约:重写异常/None/空→退回原 query,某腿失败→跳过用剩余腿。同步(不复用 async LlmClient)。

**效果验证(诚实的负结果)**。三数据集对照(详见 `docs/rag-query-rewrite-eval-2026-07-18.md`):
- 新建两个评测资产:`synth_realistic.py`(口语化真实问法合成)+ `load_duretrieval.py`(C-MTEB/DuRetrieval 中文百科长文 → 独立索引 + 300 题评测集)+ `run_duretrieval_sweep.sh`。
- 结论:**问题重写(规范化/multi-query)在三数据集均边际或负收益**,远不及 rerank。规范化全程负;multi-query 微正(recall@5 +0.025~0.026)但 recall@1/MRR 略降。
- 关键洞察:① mydocs-v1 高分是"问法贴合文档"假象(问题照正文倒推,重写反帮倒忙);② 真实口语问法下 baseline recall@5 暴跌 0.74→0.40(真实用户召回水平);③ rerank 两种问法都碾压重写(真实问法 recall@1 翻倍、MRR +53%),因为它是"带候选上下文判断相关性"而非"盲改 query"。
- 决策:重写作为可插拔基础设施合并,**默认关**(数据证实默认关正确)。下一步 hybrid(BM25 补术语鸿沟)预期比重写更有效。

**review 抓到的问题(全修)**:
- Critical(d32b195,终审逮到):`rrf_fuse` 去重键 `(source,section)` 在 chunk 粒度不唯一——长 section 切成多子 chunk 时恒等,rewriter=None(默认路径,所有现存用户)下同章节多 chunk 被静默折叠成 1 条,破坏回归护栏 + 削减 rerank 候选池。三个 task reviewer 全漏(测试无一覆盖同 source+section 多 chunk)。改去重键为 `(source,section,text)`——本层内解决不动 core 模型。复现确认(修前 1 条→修后 3 条)+ controlled-break + 补护栏测。
- M1(802e36b):补 multi-query 全腿失败→[] 不崩护栏测。

涉及文件:`src/agent_lg/rag/rewrite/{base,models,fuse,normalize,multi_query}.py`(新)、`src/agent_lg/rag/{settings,service,pipeline}.py`、对应 tests、`evals/{synth_realistic,load_duretrieval,run_duretrieval_sweep}.*`。全套 1500 passed / 11 skipped。

## 2026-07-17 — RAG 主链路 rerank + B 层评测并行化

`feat/rag-rerank-eval-parallel` 分支(从 main ea6b1fb 起)。给检索链加可插拔 rerank 层,把 ragas 评测串行改并发,用上一轮建的基线量化 rerank 效果。**零新第三方依赖**(LLM rerank 复用 create_chat_model,并行化用 asyncio 标准库)。

**Task A — 评测并行化(evals 层)**。B 层 ragas 从串行改并发:`answer_fn` sync→async,`build_samples` 用 `asyncio.gather` 并发所有 query(保序:gather 结果顺序=输入顺序,当回归护栏),`run_ragas`/`run_ragas_cli`/`main` 连带 async 化,ragas `evaluate` 传 `RunConfig(max_workers=8)`(两段串行——答案生成 + judge 打分——都并发)。**检索链保持 sync 不动**(async 只进 evals 层,不违反 CLAUDE.md"不混用"红线;per-query 协程内同步调 search + await answer 是标准做法)。上轮串行 ~11min,并行后 judge 阶段可见 8 路并发。

**Task B — 主链路 rerank(rag 层)**。新建 `src/agent_lg/rag/rerank/`:`Reranker` Protocol(base)+ `RerankOrder` schema(models)+ `apply_order` 降级纯函数(reorder)+ `LLMReranker`(llm,listwise 一次调用出重排编号序列,同步 `with_structured_output(...).invoke`,不复用 async LlmClient)。`build_reranker` 开关(默认关 `RAG_RERANK_ENABLED=False`)+ `Retriever` 注入。**降级契约**:rerank 纯优化层,LLM 异常/None/漏项/越界/重复→退回向量原序,不抛不丢(`apply_order` 输出恒为输入排列)。默认关的决策被实测印证:rerank 让 A 层从秒级变 2+ 分钟,主 agent 高频 doc_search 不背此延迟。

**关键修正 — rerank 宽召回→精排→收窄**。首版实现漏了扩召回:窄召回(top_k=5 内重排)时 rerank **几乎无效**——recall@5 纹丝不动,因为排在第 6–20 名的相关文档进不了候选池。修:rerank 开时向量召回取 `max(top_k, rerank_top_n=20)` 宽池喂 rerank,精排后截 top_k。**实测 mydocs-v1:recall@5 0.7368→0.9474(+28%)、nDCG@5 0.6047→0.7754、MRR 0.5592→0.7149**。根因:向量召回 top-20 已覆盖 95% 正确答案,只是排在 6–20 名被窄窗切掉——"rerank 提升不大"是配置(窄召回)问题,非语料差。`Retriever` 加 `rerank_fetch_k` 参数(无 reranker 时 None,窄召回行为不变)。

**三档效果对照 + recall@1 分析**:见追踪文档 `docs/rag-rerank-eval-baseline-2026-07-17.md`(供后期审查)。recall@3=recall@5=0.9474 但 recall@1=0.50 → 召回问题已解决,剩"精排头部"细粒度区分(listwise 固有弱点 / 合成集单标注可能冤枉),留后续诊断。

**review 抓到的问题(全修)**:
- Critical(9a20a29):`test_pipeline.py` 编辑覆盖 `TestRetriever` 类壳 → 4 个既有方法沦为局部嵌套函数,pytest 静默不采集(踩测试红线"写了不跑")。改模块级函数,采集数恢复,1474→1478 passed。
- Important(fd546b1,终审逮到):`run_ragas_cli` 改 async 后,既有 E2E `test_ragas_e2e.py:49` 仍同步调用 → 一跑必崩(未 await 协程 `.macro` 抛 AttributeError)。加 `asyncio.run`。per-task reviewer 看不到"本分支未改但被波及"的既有文件,终审价值体现。

涉及文件:`src/agent_lg/evals/{ragas_eval,cli}.py`、`src/agent_lg/rag/rerank/{base,models,reorder,llm}.py`(新)、`src/agent_lg/rag/{settings,service,pipeline}.py`、对应 tests、`tests/e2e/evals/test_ragas_e2e.py`。全套 1481 passed / 11 skipped。

## 2026-07-17 — RAG 评测:真实基线建立 + B 层 answer_correctness=nan 根因修复

`feat/rag-parse-split` 分支。评测框架首次跑真实数据,暴露并修掉两个真 bug,建立 A/B 双层可信基线。

**真实数据集 mydocs-v1(38 题,LLM 合成 + 人工精修)**
- `evals/synth_dataset.py`:一次性合成脚本(非产品码)。从 qdrant 索引采样文档,取"概述型"chunk(`_overview_score` 避开代码块,防过拟合的代码行级问题)喂 LLM 合成设计意图类问答对,写 `evals/datasets/<name>/`。
- `evals/datasets/mydocs-v1/`:38 题(初合成 40,人工精修删 q005 废弃机制 / q008 必然未命中题)。`match_mode="source"`,qrels 标注按文档路径。

**A 层真实基线(retrieval,权威)**:recall@1=0.42 / recall@3=0.71 / recall@5=0.74 / MRR=0.56 / nDCG@5=0.60。这是纯向量检索裸基线,后续 hybrid/rerank/query 改写用它做 AB。

**Bug 1(A 层,已修 ec05216):chunk→doc 去重**。真实数据首跑 recall@5=1.775(归一化指标 >1 不可能)。根因:`retrieval.py` 把检索回的 chunk 逐个规约成 source 标识**未去重**,同一文档多 chunk 重复计数。修:`_dedup_preserve_order` 保序去重(top-k 后按 source 去重成文档序列),recall/nDCG 上限恢复 1.0。precision 分母保持恒为 k(口径不变)。

**Bug 2(B 层,本轮修):answer_correctness=nan**。ragas E2E 首跑五指标里 answer_correctness 恒为 nan。根因:ragas 内部走 `await embeddings.aembed_documents(...)`,而项目 `Embedder` Protocol 只声明同步方法(主检索链路从不用 async embedding,符合项目契约)→ `AttributeError` 被 ragas 吞成 nan。修:evals 层加 `_AsyncEmbedderAdapter` 把同步 embedder 适配出 async 接口(sync 透传、async def 内调 sync),**rag 主链路零改动**——缺陷不在 rag 层,是 ragas 的接口要求,按分层原则隔离在消费方 evals 层。修后 answer_correctness 出真值(_smoke 单样本探针 0.96,整批 0.475),且 E2E 耗时 216s→49s(失败的 embedding 不再在 tenacity 里反复重试超时)。

**B 层真实基线(ragas,语义参考,mydocs-v1 38 题)**:faithfulness=0.81 / answer_relevancy=0.73 / answer_correctness=0.48 / context_recall=0.64 / context_precision=0.59。

**A/B 召回口径对照(spec 定"对不上以 A 为准")**:A 层 recall@5=0.74 > B 层 context_recall=0.64。差距健康——A 层看标注 source 有没有命中(确定性),B 层 LLM 判语义支撑度(更挑剔)。双层交叉验证跑通,以 A 层 0.74 为权威召回。

**测试**:新增 `_AsyncEmbedderAdapter` 三条单测(sync 透传 / async 委托 / 四方法齐全,controlled-break 验证真断言);全套 `uv run pytest` → 1463 passed / 11 skipped(E2E 门控)。
- 涉及:`src/agent_lg/evals/cli.py`(适配器 + 装配)、`tests/unit/evals/test_cli.py`、`evals/synth_dataset.py`、`evals/__init__.py`、`evals/datasets/mydocs-v1/`。

## 2026-07-17 — RAG 评测基线收尾（smoke 数据集 + 公开 API + gitignore + 文档）

`feat/rag-parse-split` 分支，RAG 评测基线子系统（`src/agent_lg/evals/`）的最终收尾任务。

**A 层（retrieval，确定性护栏）**
- `models.py`：`Dataset` / `Query` / `Qrel` / `MatchMode` 数据集内存模型（qrels 式，命中判定按 source ± section）。
- `dataset.py`：`identifier`（source/section → 命中标识，单一权威）+ `load_dataset`（加载 `evals/datasets/<name>/` 三文件）。
- `metrics.py`：`recall_at_k` / `precision_at_k` / `mrr` / `ndcg_at_k` 四指标纯函数，无状态。
- `retrieval.py`：`run_retrieval` 编排（`search_fn` 注入，宏平均聚合）+ `RetrievalResult`。
- `report.py`：`HistoryEntry` + `append_history` / `last_entry` append-only 历史；`write_detail` 详细结果存盘；`render_diff` 涨跌箭头渲染。
- `cli.py`：`python -m agent_lg.evals retrieval --dataset <name>` 子命令（`--top-k`、`--k-values`、`--runs-dir`）；写 history + detail + 控制台 diff。

**B 层（ragas，语义参考）**
- `ragas_eval.py`：`build_samples`（`Dataset` + `RetrievedChunk` → ragas `EvaluationDataset`）+ `run_ragas`（`evaluate_fn` 注入，宏均聚合）+ `RagasResult`。
- `cli.py` ragas 子命令：`python -m agent_lg.evals ragas --dataset <name> --run-e2e`；`E2E=true` 门控，缺 key `xfail(strict=True)` 不静默 skip；`answer_fn` / `evaluate_fn` 可注入。

**本轮收尾（Task 8）**
- `evals/datasets/_smoke/`：冒烟假数据集（3 条 query/qrel，source 均为仓库真实文件：`docs/project-structure.md`、`CLAUDE.md`、`docs/changelog.md`），验管道能加载 + 匹配，不追求召回真高。
- `src/agent_lg/evals/__init__.py`：补全 A 层公开 API + `__all__`（17 个名字：四模型、两历史函数、两数据集函数、四指标、三报告函数、一编排类 + 函数）；ragas 相关不在顶层导出（避免 ragas import 兼容问题）。
- `.gitignore`：追加 `evals/runs/`（run 产物本地化）；`evals/datasets/` 不 ignore（数据集是资产）。
- `tests/unit/evals/test_package_exports.py`：验 `__all__` 每个名字均可导入。

**ragas shim 坑与解法**：ragas 顶层 import 在部分环境会触发兼容性问题，故 B 层 cli 用 `importlib` 懒加载 + 注入 `evaluate_fn`；`__init__.py` 只导 A 层，不在包顶层触发 ragas。

**测试**：`uv run pytest tests/unit/evals/ -v` → 38 passed（A 层 metrics/dataset/retrieval/report/cli 27 条 + B 层 ragas_eval 2 条 + E2E 基础架构 1 条（xfail） + package exports 1 条）。
- 涉及：`src/agent_lg/evals/`（全部文件）、`evals/datasets/_smoke/`、`tests/unit/evals/`、`.gitignore`。
- 设计见 `mydocs/plans/2026-07-17-rag-eval-baseline-plan.md`（本地不追踪）。

---

## 2026-07-17 — RAG 元数据过滤（路径 / section 前缀）

给 RAG 检索加元数据过滤，`search()` 可限定「只在满足条件的文档里检索」。本轮两维度：路径前缀 + section 前缀。

- 新增 `rag/metadata.py`：`path_prefixes`/`section_prefixes` 纯函数（层级路径拆成 tag 列表，把「前缀查询」转成「list 包含某 tag」的等值匹配）。
- `store.py`：`MetadataFilter{source_prefix, section_prefix}` 过滤契约 + `VectorStore.query` 加 `where` 参；ChromaStore 用 `where {$contains}` 下推、QdrantStore 用 `MatchValue` + payload keyword index 下推（前缀转 list 包含等值匹配，不漏召回、不应用层后过滤；实测两后端均无原生 startswith）。
- `indexer` 建库存 `source_prefixes`/`section_prefixes` 派生字段（空 list 省略——Chroma 拒绝空 list metadata，否则无标题文件会被静默跳过）。
- `search()`/`Retriever.retrieve` 透传 `where`；CLI `--source-prefix`/`--section-prefix`；web `/api/rag/search` 请求体加可选 `source_prefix`/`section_prefix`。
- **迁移影响**：新增派生字段 → 现有索引需 `--rebuild` 重建才能用过滤（不带 filter 时旧库仍正常）。
- **顺带修既有缺陷**：`OpenAIEmbedder.embed_documents` 按 token 预算分批（`_MAX_BATCH_TOKENS=250_000`，留余量于 API 30 万上限）。此前 indexer 一次性把全部 chunk 塞进单请求，真实规模文档（本地 test_rag：3404 chunk / 112 万 token）必超 embedding API 单请求上限报 400——此 bug 在 main 上既有，本轮造大语料手测时暴露并修（分批放 embedder 层，`Embedder` 契约不变、indexer 零改动；分批保序有受控破坏回归测护）。
- **不做**（本轮非目标）：时间过滤（mtime 不可靠）、命中跳原文、glob/任意字符前缀、hybrid/rerank/重写。
- 涉及：`rag/{metadata,store,indexer,pipeline,search}.py`、`web/rag_routes.py`、对应 unit/integration tests。
- 设计见 `mydocs/specs/2026-07-16-rag-metadata-filter-design.md`。

---

## 2026-07-16 — RAG 解析层 + 切分策略层（Parse/Split 三层解耦）

把 RAG「文件 → chunk」拆成可独立替换的解析(Parse)/切分(Split)/检索粒度三层，本轮实现前两层。

- 新增 `rag/tokenizer.py::count_tokens`（cl100k_base，复用已有 tiktoken 依赖；不复用 `compaction/estimate.py`——那里焊死 transcript 领域）。
- 新增 `rag/parse/`：`Parser` Protocol + `ParsedDocument`/`Block`/`BlockKind` 中间形态 + `MarkdownParser`（按行状态机：反引号围栏整块保护、围栏内 `#` 不误判标题、未闭合围栏收口到 EOF、标题 1~6；已知局限：不识别 `~~~` 波浪线围栏）+ `TextParser`（无标题按空行分段）。
- 新增 `rag/split/`：`Splitter` Protocol + `BlockAwareSplitter`（结构感知贪心聚合、**按 token 计量**、块级 overlap 预算封顶、代码块原子不切碎；预算判断用 joined 文本口径，消除 separator token 漏算）。
- `RagSettings.chunk_size`/`chunk_overlap` 语义从**字符**改为 **token**（默认 512/75）。
- `service.py` 加 `build_parser`（按扩展名分发 md/txt）/`build_splitter` 装配；`indexer.build_index` 改走 Parser→Splitter，移除旧 `split_markdown` 及其 langchain header-splitter 依赖。
- **迁移影响**：切法 + 计量单位都变 → chunk_id 全变，现有 `.qdrant`/`.chroma` 索引需 `--rebuild` 重建（换算法的预期行为，非 bug）。
- 涉及：`rag/{tokenizer,indexer,splitter,service,settings}.py`、`rag/parse/*`、`rag/split/*`、对应 unit/integration tests；删除旧 `tests/unit/rag/test_splitter.py`。
- 设计见 `mydocs/specs/2026-07-16-rag-parse-split-layers-design.md`。

---

## 2026-07-16 存储层抽象内聚（线1+线2）：SessionStore + BlobStore 双协议

- 把 archive_dir: Path 的 25 文件渗透收敛成两个独立存储协议 + 细粒度注入：
  SessionStore（Jsonl/Null 实现，封装 threads/sessions 读写）+ BlobStore
  （File 实现，封装 media/blob）。现有 JSONL/blob 逻辑原样套入，行为逐字等价。
- transcript 媒体投影 archive_dir → blob_store（兑现线2 去污染）。
- archive_dir 裸路径仅存于装配点（web/app.py lifespan + CLI 启动/oneshot）。
- 纯重构，不碰 SQLite/新后端（协议就位，将来换后端是干净增量）。RAG 独立不受影响。
- 涉及：archive/store.py（新）、media/blob.py、transcript/*、graphs/react.py、
  tools/*、cli/*、web/*、runtime/turn.py。
- 设计见 mydocs/specs/2026-07-16-storage-layer-abstraction-design.md。

---

## 2026-07-16 执行编排内聚(线3b 子集):补偿去重 + build_turn_inputs

- `runtime/turn.py` 补偿三件套去重:抽 `_write_compensation` 单一骨架(孤儿扫描
  + aupdate_state + append_diff),`_emit_cancel_compensation` /
  `_emit_recursion_compensation` 瘦成"配差异(status/文案/closing Parts)+ 调骨架"。
  两处 status 差异(cancelled/error)与文案差异(英文/中文 marker)保留,集成测双向断言。
- `context/assembly.py` 新增 `build_turn_inputs`(兑现 3a"第二个组装步骤"伏笔),
  `run_turn` 主体 history_parts if/else 收进它;cli/web 策略差异保留。
- 病灶2(GeneratorExit 双写防护)、病灶3-b(_ARCHIVE_NODE_NAMES 落盘时机)划非目标零接触。
- 涉及:context/assembly.py、context/__init__.py、runtime/turn.py。
- 设计见 mydocs/specs/2026-07-16-execution-orchestration-cohesion-design.md。

---

## 2026-07-16 上下文组装内聚(3a):base_state_fields 单一权威

- 新增 `context/assembly.py::base_state_fields()`,作为 ReactState non-transcript
  字段默认值的单一权威。
- `graphs/state.py::initial_react_state` 与 `cli/resume.py::apply_to_checkpointer`
  改为从 `base_state_fields()` 取字段,消灭 resume 对 initial 字段清单的手抄 drift。
- 反射守护测(`tests/unit/context/test_assembly.py`)锁"加 state 字段忘同步"漂移。
- 涉及:context/assembly.py、context/__init__.py、graphs/state.py、cli/resume.py。
- 设计见 mydocs/specs/2026-07-16-context-assembly-cohesion-design.md。

---

## 2026-07-16 — RAG 向量库 Qdrant 后端(QdrantStore)

给 RAG 内核加生产级向量库后端 Qdrant,与 Chroma 并存、`RAG_STORE_BACKEND` 切换。
纯向量替换不动 VectorStore 契约签名。score 统一为「相似度方向契约」(越大越近):
Qdrant Cosine 原样返、Chroma distance 转相似度(探活发现默认 L2 空间,切换为 cosine
并对旧 L2 库路径抛 ConfigError 兜底)。id 用确定性 UUID 映射(避 int64 溢出)。
QdrantStore 按 path/url 复用模块级 client 缓存,修嵌入式排他锁冲突(同路径多实例
各自构造 QdrantClient 会争锁)。build/search CLI 收尾时 close_qdrant_clients() 显式
释放锁(消除 __del__ 噪音 + 跨进程时间窗)、build 日志按 backend 显示路径。涉及:
rag/store.py(QdrantStore + _point_id + ChromaStore score 修正 + cosine 空间切换 +
client 缓存/close)、rag/service.py(build_store 分发)、rag/settings.py(store_backend/
qdrant_* 字段)、rag/models.py(score 注释)、rag/build.py+search.py(CLI 收尾)、
pyproject.toml(qdrant-client)。filter/hybrid 留后续独立特性。

---

## 2026-07-16 —— RAG 检索 web 视窗（独立于 agent 链路）

给 RAG 一个 web 检索视窗：搜索框输入 query（可选 top_k）→ 展示 RetrievedChunk 结果列表（source · section · score · 正文）。只读检索 MVP。核心诉求：**web 壳只针对 RAG，不碰 agent 链路**，方便独立开发排查 RAG。设计见 `mydocs/specs/2026-07-16-rag-search-web-design.md`。分支 `feat/rag-search-web`，基于 `feat/rag-core-extraction`（消费其 `search()`）。

**三点隔离（保证独立开发 + 未来零成本合并/拆分）**：
- **后端独立 app**：`web/rag_app.py::create_rag_app` —— 独立 FastAPI，**不 build graph / 不连 MCP / 不装 subagent**，只挂 `/api/rag/*` + 可选静态（SPA fallback 服 rag.html 而非 chat 的 index.html）。起得快，排查零 agent 干扰。
- **后端独立 router**：`web/rag_routes.py::router` —— `POST /api/rag/search` 调 `agent_lg.rag.search()`，错误映射 400（空 query）/ 503（RAG 未就绪）让前端可见不白屏。不 import chat 链路任何东西。
- **CLI 独立入口**：`agent-lg rag-web`（复用 --host/--port/--no-static），起 create_rag_app。
- **前端多页面 entry**：`frontend/rag.html` + `src/rag-main.ts` + `src/RagApp.vue` + `src/rag/api.ts`（searchRag 纯 TS 封装）；vite 改多 entry（index=chat, rag=检索）。RagApp 独立 vue app，与 chat 的 App.vue/store/composables 零共享。不引 vue-router/pinia/@vue/test-utils。

**连带修复**（集成测抓出的真 bug）：`rag_routes.py` 的 `from agent_lg.rag import search` 在 search 子模块已进 sys.modules 时拿到子模块对象而非函数（惰性导出 `__getattr__` 被 from-import 跳过）→ 所有请求 503。改 `from agent_lg.rag.search import search`。单元测的 monkeypatch 恰好掩盖了它，只有集成测真链路暴露。

**测试**：13 后端新测（4 router + 4 app + 3 CLI + 2 集成真链路只 fake embedding）+ 3 前端 vitest（searchRag，mock fetch）。全仓 1323 passed / 10 skipped；前端 vitest 18/18；prod build 双 entry（dist/index.html + dist/rag.html）。

- 涉及文件：新增 `src/agent_lg/web/{rag_app,rag_routes}.py`、`frontend/rag.html`、`frontend/src/{rag-main.ts,RagApp.vue,rag/api.ts}`、对应 tests；改 `src/agent_lg/cli/main.py`（rag-web 子命令）、`frontend/vite.config.ts`（多 entry）。不动 chat 壳（web/app.py、web/routes.py、App.vue）、不动 rag core。

---

## 2026-07-16 —— RAG core 抽离 + 双消费入口

把"检索能力"从 `doc_search` tool 抠成 rag core 层，拆开 embedding 与 store 两层。

- **新增 core 分层**：`rag/models.py`（RetrievedChunk）、`rag/embedding.py`（Embedder 协议 + OpenAIEmbedder）、`rag/pipeline.py`（Retriever 单阶段真管线）、`rag/service.py`（build_retriever 集中装配）、`rag/search.py`（search() 入口 + `python -m agent_lg.rag.search` CLI）。
- **store 改纯向量**：`rag/store.py` 从 `open_store`（Chroma+自动 embedding 焊死）改成 `VectorStore` 协议 + `ChromaStore`（只吃向量，by-vector 方法，embedding_function=None）。
- **indexer 复用装配**：build 与 search 共用 `service` 装配，保证建/查 embedding 一致；显式 embed 入库替代 Chroma 自动 embedding。行为等价（chunk_id/增量 diff 不变）。
- **doc_search 改薄壳**：调 `search()` 拼 markdown，检索逻辑归 core。agent 侧无感。
- **为规划留位**：Retriever 标注重写/重排插点；service 留切 DB/embedding 分发点（现各一条分支）；RetrievedChunk 为未来 ragas 评测提供结构化输入。
- 涉及文件：`src/agent_lg/rag/{models,embedding,store,pipeline,service,search,indexer,__init__}.py`、`tools/doc_search.py`、对应 tests。

---

## 2026-07-16 —— 多模态双方向:输入附件 + agent 自主加载(feat/multimodal-input + feat/multimodal-tool-result,一并合入 main)

**背景**:让 agent 能看图/PDF。分两个方向、两个分支顺次完成,最终 fast-forward 一并合入 main(HEAD `057d700`,从 `ac068c4` 快进)。设计见 `mydocs/specs/2026-07-15-multimodal-input-design.md` 与 `mydocs/specs/2026-07-15-multimodal-tool-result-design.md`。

**核心架构(两方向共用)**:中立表示 + 旁挂 blob + 投影分协议。
- **中立 `FilePart`**(`transcript/parts.py`):`{type:"file", mime, ref, filename}`,不绑 provider;图/PDF 同型靠 mime 分。
- **旁挂 blob 层**(`media/blob.py`,新增模块):content-address(sha256)存 `<archive_dir>/blobs/`,JSONL 只存 `ref` → 行瘦可 grep、load 不读字节。CLI 与 web 共用。
- **投影分协议单点**(`transcript/_internal.py` + `transcript.py`):anthropic 产原生 image/document block;openai 图走 image_url、PDF 降级占位。所有 provider 差异集中在投影层。

**方向一 · 输入(用户发图)**:
- CLI `@<路径>` 解析(`cli/attachments.py`,支持引号/空格贪婪回退/`@提及`保留)、web 上传端点(`web/routes.py`,共用 `validate_media` 大小上限)。
- `run_turn` / `initial_react_state` 加 `attachments` 可选参数(向后兼容);投影时注入 protocol + archive_dir。
- 视觉 token 保守预算(`compaction/estimate.py`),base64 绝不喂 tokenizer。
- E2E:真 anthropic 看红 PNG 答「红色」。

**方向二 · 工具结果(agent 自主加载)**:
- 新增 `read_media_file(path)` 工具(`tools/media_read.py`):整文件读进 blob(绕文本上限),返回 `(摘要, [FilePart])` 经 LangGraph `content_and_artifact` 机制;工厂 `make_read_media_tool(archive_dir)` 装配注入。
- `ToolResult` 加 `attachments: list[FilePart]`(复用输入方向 FilePart+blob);`emit.part_from_tool_message` 读 artifact 收进 attachments。
- 投影双路径:anthropic 把媒体塑进 `ToolMessage.content` block-list(原生 tool_result 多模态,实测 langchain-anthropic 1.4.6 支持);openai/litellm 抽出到紧跟的合成 HumanMessage。
- `wrap_tool` 透传 `response_format` 保住 artifact;后续根因修复:content_and_artifact 分支直调底层 `.func`/`.coroutine` 拿 tuple,消除内层事件冒泡导致的 tool_result 面板重复渲染(commit `057d700`)。
- E2E:真 anthropic 调 `read_media_file` 看红图答「红」,`on_tool_end` 确认工具真被调。

**非目标(记 Future)**:RAG 索引图片、AssistantText 多模态(模型产图)、音频/视频、openai PDF 渲染降级、精确视觉 token 计费、删会话连带清 blob、MCP 工具结果媒体透传。

**质量**:两分支各走 Subagent-Driven(输入 14 task / 工具结果 9 task),每 task spec+质量双 review,末尾 whole-branch review(opus,Ready to merge)。全套件 1288 passed / 9 skipped,ruff clean。手测清单 `mydocs/manual-tests/multimodal-input.md` + `multimodal-tool-result.md`。

## 2026-07-14 —— skill 系统 MVP:元工具 + catalog 渐进披露(feat/skill-system 分支)

**背景**:接入 skill 系统,对标 Claude Code / opencode 的 Agent Skills——skill = 一份 `SKILL.md`(frontmatter `name`/`description` + markdown body + 可选携带脚本/资源),把"可复用的任务专属指令包"按需注入 agent。双入口:① 模型按 catalog 自动 invoke;② 用户 `/skill <name>` 手动触发。分支 `feat/skill-system`,基于 main HEAD `8c8381f`(mcp-web-lifecycle 已合入),Subagent-Driven 4 task。

**调研基础**:一手读 CC 源码(`../Claude_code/claude-code/src/{skills,tools/SkillTool}`)+ opencode(`../opencode/.../skill`)。关键发现:CC 的 `SkillTool` 是**单个元工具**,body 不走 tool_result(只回占位符),而经侧通道作 `isMeta` user message 追加进历史;catalog(name+description)惰性注入、只占上下文 1% 预算。opencode 直接把 body 作元工具返回值。两者本质都是"工具执行后往 message 列表塞 body"——对 LangGraph 天然契合。

**核心价值 = 渐进披露**:启动只把 skill 的 `name`+`description`(catalog)常驻上下文(每个约一行),body 只在 skill 被 invoke 时才读盘注入,携带脚本/资源只给 base-dir 路径让模型按需自取。这让 agent 挂几十上百个 skill 而不撑爆常驻上下文——这是 skill 区别于"一堆平铺工具"的本质。

**落地**:

- **独立子系统 `src/agent_lg/skills/`**(领域中立):`spec.py`(SkillSpec frozen dataclass)、`frontmatter.py`(**手写**极简解析,不引 pyyaml)、`loader.py`(分层发现 project→user→`.claude` 兼容,first-wins)、`registry.py`(SkillRegistry,first-wins 忽略重名)、`catalog.py`(生成 name:description 清单,排除 disable_model_invocation)。
- **元工具 `skill(name, arguments?)`**(`tools/skill_source.py`):单个元工具(非每 skill 一个,避免撑 tool schema),description 动态承载 catalog(照 spawn_subagent 模式);invoke 时读盘组装 body(base-dir 前缀 + `$ARGUMENTS` 替换)作 ToolResult 回喂;未知 name / user-only → ToolError。`SkillSource` 照 RagSource 退化(无 skill 返 [])。(参数名用 `arguments` 而非 `args`——langchain 保留 `args`。)
- **body 防截断**:`skill` 加进 prune `protected_tools_for_llm` 默认名单(同 task_write),prune 永不截断 skill body。body 走 ToolResult **不碰静态 system prompt**(规避 reflection inject_hint 的 mid-stream SystemMessage 污染前车之鉴)。
- **用户入口 `/skill`**(`cli/slash_skill.py`,照 slash_mcp):无参列 catalog 表格 / `<name> [args]` 触发(body 作一轮输入喂 `repl._run_turn`)/ user_invocable=false 拒绝 / 未知提示。Repl 挂 `_skill_registry`(照 `_mcp_manager`)。
- **与 subagent 正交**:subagent=派发独立执行体,skill=注入主 agent 指令包,两者不引用。

**连带改动**:`assemble_tools` 返回从二元组改**三元组** `(tools, registry, skill_registry)`——连带所有调用点(web/oneshot/repl + 6 处测试真调点 + test_oneshot/test_repl 的 mock 替身)解包同步更新。

**验证亮点**:端到端 sanity check 实证——本机 `~/.claude/skills/` 下已有的真实 CC skill(servicenow-report / sn2jira-report)被自动发现(source=claude),坐实"兼容 `.claude/skills/` 零成本复用 CC 生态"契约。

**测试**:全套件 **1219 passed / 7 skipped**(比开工 +47:skills 内核 28 单元 + skill_source 7 单元 + 装配 3 集成 + /skill slash 9 单元,零回归)。新增 skill 文件 ruff clean(slash.py 那 7 条 E702 是 pre-existing `913716ba`,非本次)。

**涉及文件**:`skills/`(6 文件新增)、`tools/skill_source.py`(新增)、`cli/slash_skill.py`(新增)、`tools/assembly.py`(挂 SkillSource + 三元组)、`config/settings.py`(protected_tools 加 skill)、`cli/slash.py`(末尾 import)、`cli/repl.py`(挂 skill_registry)。

**MVP 非目标(留 backlog)**:context:fork(复用 subagent)/ 权限规则系统 / allowed-tools 强制白名单 / 条件激活 paths / compact 存活 / catalog 预算截断 / `!command` shell 注入 / `${VAR}` 变量 / MCP prompt 桥接 / 远程 skill 分发 / skillify 生成器 / bundled skills / `/skill` 触发 turn 的 Ctrl+C cancel 集成。

**关联**:spec `mydocs/specs/2026-07-14-skill-system-design.md`、plan `mydocs/plans/2026-07-14-skill-system-plan.md`、手测 `mydocs/manual-tests/skills.md`(均本地不追踪)。

---

## 2026-07-14 —— MCP 接入 web:形态① lifecycle task 根治 anyio 契约(feat/mcp-web-lifecycle 分支)

**背景**:Web 壳 Phase 1 手测遗留缺口③——MCP 未接入 web。①(上下文重建)②(subagent)已在 2026-07-10 修,③当时明确推迟为独立 spec,因为 MCP 是**带外部生命周期的有状态子进程**,与 web 常驻多请求进程的进程模型根本不同。分支 `feat/mcp-web-lifecycle`,基于 main HEAD `326afc1`,Subagent-Driven 5 task。

**根因(brainstorm 结论)**:难点不在"多接一个工具源",而在 **Python MCP SDK 的 anyio 结构化并发契约**——`stdio_client` 内部把 `stdout_reader`/`stdin_writer` 装进 anyio task group,要求 CM 的 `__aenter__`(连接)与 `__aexit__`(断开)**必须在同一个 asyncio task**(cancel-scope task-affinity)。CLI 能不改就跑是因为 `run_repl` 从头到尾是一个 task,MCP 搭了主 task 的顺风车(代价:shutdown 仍要 `asyncio.shield` 补丁止血);web 是每请求一个 task,照 CLI 逻辑硬塞会让连接在临时 turn task 里 enter、task 死后 anyio scope 归属死 task → shutdown 撞 `"Attempted to exit cancel scope in a different task"`。对照 opencode/CC:TS MCP SDK 用 Node child_process + Promise 无 task-affinity,是语言生态差异非 opencode 更聪明;共享粒度上单用户单进程 web 塌缩为**全进程共享一份**。

**改造(形态① lifecycle task)**:

- **`McpClient` 内部改造**(`mcp/client.py`):给每个 client 一个专属常驻 `_lifecycle` asyncio task 托管连接——`async with AsyncExitStack(): enter → set ready → await stop(park) → exit`,enter 和 exit 都在这一个 task 内,anyio 同-task 契约恒满足。`connect()` 起 task + 阻塞到 ready;`disconnect()` set stop + join task。对外签名语义**逐字不变**,`McpManager`/CLI/web 无感。`_try_connect_once` 重命名 `_enter_connection`(接外部 stack,不自 aclose);删 `self._stack`。remote 重连的 backoff 移入 `_lifecycle`(仍本 task,契约不破)。
- **turn 跨 task 借 session 发 call_tool 安全**:anyio 约束的是 CM 的 enter/exit(开关连接),不约束 scope 存活期对 stream 的读写(用连接)。park 期间 session 由 `_lifecycle` 持有并保持 connected,turn task 借它调 `call_tool` 安全——真 stdio 集成测实证。
- **web lifespan 装配**(`web/app.py`):MCP + graph + WebState 从同步 `create_app` 临时 loop 挪进 FastAPI **lifespan**(uvicorn 真 loop)。临时 loop 关则 anyio scope 悬空,故 MCP 只能在 lifespan 连。start-before-assemble(同 CLI Option A)。`WebState` 加只读 `tool_names`(可观测)。`mcp_enabled=False` 退化路径等价 Phase 1。
- **拆 CLI shield 补丁**(`cli/repl.py` + `cli/oneshot.py`):形态①保证 enter/exit 同 task,shutdown 不再撞 anyio scope,`asyncio.shield(mcp_manager.stop())` + 吞 `CancelledError` 补丁还原为直接 `await mcp_manager.stop()`。`_should_exit` flag 机制良性保留(注释补形态①更新说明)。

**守护契约测试(历史盲点的防线)**:两个漏网 anyio warning + Plan B 那次都因单元测用 `FakeTransportCM`(无 anyio)逃过真 SDK 契约。本次加**真 stdio MCP server 集成测**(`test_lifecycle_task.py`):connect → 显式另起 task 调 call_tool(验跨 task 借用)→ disconnect 全程无 `"different task"`/`"cancel scope"` warning;connect→disconnect→connect reconnect round-trip。有 npx 时真跑实证,caplog 覆盖全流程。web 端到端(`test_mcp_lifespan.py`):TestClient 触发 lifespan,断言 graph 工具表含 `mcp__fs__` 工具 + 干净起停。

**连带修复**:lifespan 只在 `with TestClient(app):` 触发,6 个现有 web 集成测的裸 `TestClient(app)` → `with TestClient(app) as client:`;3 个测的 `_settings()` 补 `MCP_ENABLED=False` 保确定性(不依赖本机无 mcp.json)。

**测试**:全套件 **1171 passed / 7 skipped**(比开工 +8:4 lifecycle 单元 + 2 真 stdio 契约 + 2 web lifespan,零回归;真 stdio 契约测本环境有 npx 真跑绿实证 anyio 无 warning)。ruff clean。

**涉及文件**:`mcp/client.py`(形态① core)、`web/app.py`(lifespan)、`web/deps.py`(tool_names)、`cli/repl.py` + `cli/oneshot.py`(拆补丁)、`tests/unit/mcp/test_client_lifecycle.py` + `tests/integration/mcp/test_lifecycle_task.py` + `tests/integration/web/test_mcp_lifespan.py`(新增)+ 6 web 集成测(lifespan 连带)。

**非目标(明确留 backlog,形态①已铺路)**:懒加载(用到才连)、运行时 reload/enable/disable 的 web HTTP 端点(对齐 opencode `handlers/mcp.ts`)、Manager 级并发启动、web `--mcp-config` 参数。

**关联**:spec `mydocs/specs/2026-07-14-mcp-web-lifecycle-refactor-design.md`、plan `mydocs/plans/2026-07-14-mcp-web-lifecycle-refactor-plan.md`、anyio 根因笔记 `mydocs/problems/2026-07-07-mcp-anyio-task-affinity.md`(§5/§6 早给出 lifecycle-task 方向)(均本地不追踪)

---

## 2026-07-10 —— Web 壳收尾修复:每 turn 从 archive 重建上下文 + 装 subagent

**背景**:Web 壳 Phase 1 手测暴露 `create_app` 装配相对 CLI 缺两块——① 打开已有会话继续对话时 LLM 感知不到之前的上下文;② web 没装 `spawn_subagent` 工具(用户让它开 subagent 只能答"我没这能力")。同根:`create_app` 是"最小能跑"装配,没跟 CLI 对齐。续在 `feat/web-shell-phase1` 分支,3 commits。

**根因(①)**:web 是常驻多会话进程,进程级 `InMemorySaver` 里没有旧 session 的 state(进程重启 / 别的进程写的 archive),`GET /api/sessions/{id}` 只从 archive 读历史**给前端看**,没灌回 checkpointer → `run_turn(thread_id=session_id)` 从空 checkpoint 起跑。CLI 能靠 checkpointer 跨轮累积是因为"一进程一会话"(内存态可信),web 进程模型不同。

**修复(对照 opencode:每 turn 从磁盘重建、无内存记忆层)**:

- **checkpointer 角色重定义**:web 里从"跨 turn 记忆库"降级为"单 turn 草稿"。跨 turn 记忆权威改为 archive(磁盘)。续杯 / 取消补偿仍用 checkpointer,但只在单 turn 内。
- **`run_turn` 加两个向后兼容可选参数**(`runtime/turn.py`):`history_parts`(web 传 archive 全量历史,拼进 initial state;None 走 `initial_react_state` 原行为)+ `archive_thread_id`(archive 文件名;None 回退 thread_id)。解耦"checkpoint key / archive 文件名"双身份。CLI 两参数都不传 → **逐字等价原行为**(单元测守护)。
- **archive 只写增量**:web 灌全量历史当 initial state,但 archive 入口只写本轮新 `UserText`(不重写回放历史,否则 archive 二次增长——checkpointer 翻倍的镜像)。
- **web driver 每 turn 重建**(`web/driver.py`):`load_session`(只读不加锁)+ `sanitize_transcript`(补孤儿 ToolResult,纯函数不落盘)→ `history_parts`;临时 checkpoint id(`{session_id}::t{hex}`,fresh 空 namespace 防 `operator.add` 翻倍)+ 稳定 archive id(session_id)。
- **装 subagent**(`web/app.py`):`create_app` 补 `assemble_subagent_tool`(与 CLI 同款,层数=1)。事件流 / 嵌套卡片 / archive 落盘复用 Phase 1 已铺(子 graph 独立 InMemorySaver + uuid,与临时 checkpoint id 无碰撞)。

**守护契约测试**(两个漏网 bug 都因缺此类测试才漏):`test_run_turn_history_parts.py`(向后兼容 + archive 只写增量)、`test_context_rebuild.py`(打开旧会话 → run_turn 收到历史 Parts)、`test_subagent_assembled.py`(图工具表含 spawn_subagent)。

**全分支 review(opus)**:READY TO MERGE。端到端链路闭合(reopen → 历史到达 LLM → 输出落 sess1 → 下轮读到)/双 id 一致 + 续杯取消自洽 / 翻倍双侧避免(checkpoint fresh namespace + archive 增量)/ sanitize 幂等无 synthetic 泄漏 / subagent×重建无碰撞——全验证。

**测试**:全套件 **1163 passed / 7 skipped**(+7 本次新测,零回归;CLI run_turn/续杯/取消/resume 全绿证明向后兼容)。

**遗留 backlog**(非阻塞):临时 checkpoint namespace 内存缓慢增长(单用户可忽略,真涨了加清理);driver `history_parts` 冗余初始化(cosmetic)。

**非目标**:③ MCP 接入 web —— 单独后续 spec(async 生命周期在常驻进程是独立设计难题)。

**关联**:spec `mydocs/specs/2026-07-10-web-turn-context-and-subagent-design.md`、plan `mydocs/plans/2026-07-10-web-turn-context-and-subagent-plan.md`(均本地不追踪)

---

## 2026-07-10 —— Web 壳 Phase 1:vite+vue 单页 + FastAPI SSE(feat/web-shell-phase1 分支)

**分支**:`feat/web-shell-phase1`,基于 `main` HEAD `8c7baeb`,单分支 13 commits(11 feat/test + 2 fix),目标合入 main。

**能力**:给现有前端无关的 kernel(`run_agent_stream` astream_events 流)加**第二个消费者**——一个浏览器打开即用的类 gpt 对话视图。新增 CLI 入口 `agent-lg web [--host H] [--port P] [--no-static]` 起单进程 FastAPI + uvicorn。发消息逐字看回复(打字机)、看 tool_call/result 卡片、看 subagent 嵌套卡片、侧边栏切历史会话。**web 与 CLI 共享同一份 archive 会话**(web 跑的会话 CLI `--sessions` 能看、`--resume` 能续;反之亦然)。一版连接驱动(断连即取消),二版后台续跑另开 plan。

**核心决策**(spec Q1-Q11):后端吐**语义帧**(不透传原始 astream_events,翻译逻辑留 Python 侧,`sse.py` 是 `PanelRenderer` 姊妹实现);vite+vue 单页(用户熟);单进程内嵌(dev proxy / prod StaticFiles);driver 复用 `run_turn`(自带 archive 落盘 + 补偿,兑现 web↔CLI 共享);`answer_delta` 逐 token(消费 `on_chat_model_stream`);帧协议 + channel 接口按二版拆分形态设计(二版零返工)。

**唯一动核心**:subagent 补 `tool_call_id`(`InjectedToolCallId` 注入)——建立父子语义边界(web 嵌套 / CLI debug / 未来 archive 轨迹),非 web 专用补丁。

**施工**(Subagent-Driven,10 task + 全分支 review):

- **Task 1 —— `web/frames.py`**:语义帧协议全集(13 帧类 + `Frame` 判别联合),公共头 `type`/`session_id`/`seq`。帧必 JSON 可序列化,绝不含 LangChain 对象
- **Task 2 —— `web/sse.py`**:`SseTranslator` 把 astream_events dict 翻译成帧(镜像 `render.py::_dispatch`),消费 `on_chat_model_stream` 产 `answer_delta`;`_extract_text`/`_format_tool_call_summary` 语义重写非照抄 render.py(review-gate 判定不抽公共模块)
- **Task 3 —— `web/channel.py`**:`EventChannel` 每会话单订阅 `asyncio.Queue`(生产者 driver / 消费者 SSE 端点),二版原地扩多订阅接口不变
- **Task 4 —— subagent 补 `tool_call_id`**(`tools/spawn_subagent.py` + `agents/executor.py`):`InjectedToolCallId` 注入 + 透传,写 child config.metadata + 三 phase subagent_event data。连带修 `wrap.py`:`InjectedToolCallId` 工具须用 ToolCall dict 调 `ainvoke`(普通工具零影响——缺 `tool_call_id` kwarg 走原路径)
- **Task 5 —— `web/sse.py` subagent 帧**:方式 D 两通路去重(通路 B metadata 标记丢弃)+ inner 字段提取(只抽 `on_tool_start` 的 tool_name,绝不塞原始 dict)+ `parent_tool_call_id`
- **Task 6 —— `web/{deps,driver,routes,app}.py`**:`POST /api/chat/stream`(SSE 合并端点)+ `GET /api/sessions`;driver 跑 `run_turn` 翻译推 channel;断连 → token.cancel + 清理 channel。新增 fastapi + uvicorn 依赖
- **Task 7 —— `web/history.py` + `GET /api/sessions/{id}`**:archive Part 序列 → 历史帧投影(§3.4 决策 A,历史实时共用前端渲染);补 `UserFrame`(历史 user 消息投影)
- **Task 8 —— `agent-lg web` CLI 子命令**:argparse + decide_mode 加 web 分支 + uvicorn.run;prod `StaticFiles` 挂 `frontend/dist` + SPA fallback(`/api` 双层防护不被 catch-all 截)
- **Task 9 —— `frontend/` vite+vue 工程**:App + `useChat`(SSE 消费 + answer_delta 累加打字机)+ pinia store + 侧边栏 + MessageList;`frames.ts` 对齐 `frames.py` 13 帧;vitest smoke
- **Task 10 —— 前端 subagent 嵌套卡片**:`SubagentCard`(子步骤按 `parent_tool_call_id` 嵌到父 spawn_subagent 卡片下)+ `ToolCallCard`(可折叠 + status 色);6 vitest 嵌套测;prod build 验证

**两处 fix(review 抓出)**:① Task 6 `create_app` 用 `asyncio.run` 替 deprecated `get_event_loop().run_until_complete` + sessions 返回类型收窄 + driver flush_answer 契约;② 全分支 review 后 compact 帧读 `output.compact_events[-1]` 对齐 render.py(原读错层级,生产会带 0;含修假绿测试)。

**全分支 review(opus)**:READY TO MERGE,无 merge-blocker。验证帧协议端到端一致 / run_turn archive 落盘 / UserFrame 无双渲染 / subagent tool_call_id 全链路 + wrap.py 普通工具零影响 / 断连清理无泄漏。

**测试**:全 Python 套件 **1156 passed / 7 skipped**(比开工 +53 web/subagent 测试,零回归);前端 vitest 7 passed;prod build 成功。

**遗留 backlog**(非阻塞):`_saw_delta`/`flush_answer` YAGNI 残留(answer_end 自带完整 markdown 兜底);抽公共 presentation 模块(render.py/sse.py/history.py 三处 _summary 类似,spec §9 review-gate);useChat 跨 chunk 边界测;`wrap.py` `tool_call_id` 撞名(现无);SPA guard `startswith("api")` 可收紧。

**非目标(二版/独立 plan)**:后台续跑(切走不中断)/ abort 端点 / 多订阅广播 / 接 MCP 到 web / 多模态 / 认证多租户。

**关联**:spec `mydocs/specs/2026-07-10-web-shell-design.md`(本地不追踪)、plan `mydocs/plans/2026-07-10-web-shell-phase1-plan.md`(本地不追踪)、手测清单 `mydocs/manual-tests/web-shell.md`(本地不追踪)

---

## 2026-07-10 —— CLI 通用 UX 原语(confirm + pick)

**重构**:抽 `cli/prompts.py`(通用 `confirm` y/N + 泛型 `pick` ↑↓ 选单,零 domain)
+ `cli/format.py`(`relative_time` 纯时间工具)。`session_picker.pick_session` 缩成
薄封装(注入 session 专属 `_format_session_row`)。纯重构,零行为变化。

**动机**:`/resume` 就地 `[y/N]` 确认 + session picker 都是就地实现,未来危险操作
确认(如 `/session delete`、`write_file` 覆盖确认)+ 其他选择场景要复用。

**设计**:
- `confirm(prompt, *, default=False) -> bool`:取消(Esc/Ctrl+C/Ctrl+D)均回 default,危险操作传 default=False 永远安全;底座 PromptSession 文本行
- `pick(items, *, render_row, header, footer) -> T | None`:返选中 item 本身(泛型),render_row 回调是唯一 domain 注入点
- tty 独占约束写进模块 docstring:confirm/pick 独占 tty raw mode,只能 slash dispatch 时调
- 纯 CLI/pt 组件,不做前端无关抽象(YAGNI)

**契约保持**:`pick_session` 签名+返回(thread_id)不变 → `resolve_by_picker` / `exclude_thread_ids` 过滤一行不改(过滤在 resolve 层)。`confirm` 比原 `/resume` 就地实现更健壮(catch KeyboardInterrupt/EOFError)。

**涉及**:新增 `cli/{prompts,format}.py` + `test_{prompts,format}.py`;改 `cli/{session_picker,slash,resume}.py` + 对应测试。5 commits(feat×3 + refactor×2)。全仓 1103 passed。

**关联 spec**:`mydocs/specs/2026-07-10-cli-prompts-ux-design.md`(本地不追踪)

---

## 2026-07-09 —— Phase 2B.1 完工:REPL Resume(feat/repl-resume 分支)

**分支**:`feat/repl-resume`,基于 `main` HEAD `182d44c`,单分支 12 commits(10 feat/test + 2 fix),目标合入 main。

**能力**:REPL 支持跨进程会话恢复。新增 CLI 入口 `agent-lg --resume [PREFIX]`(无参弹交互 picker / 带 uuid 前缀精确匹配) / `-c`(--continue,resume 最近一次) / `--sessions`(列出本目录 session 后退出,TTY 走 rich 表格、pipe 走 TSV);REPL 内 `/resume`(二次确认 → picker 切换) / `/sessions`(列表) 两个 slash。走**现成 archive JSONL 层 replay**,零新持久层依赖(不引 SqliteSaver),checkpointer 仍是 `InMemorySaver`,只是初始 state 灌了历史 transcript。subagent 天然不 resume,只有主 transcript 里的 `spawn_subagent` Part 随主一起恢复。

**核心决策**(spec Q1-Q10):只 resume transcript,non-transcript state(reflection_count / *_events / last_input_tokens / compact_failure_streak)归零(影响可忽略);孤儿 ToolCall 补 synthetic `ToolResult(status="cancelled")`;fcntl.flock per-thread 独占锁(POSIX only);oneshot 模式不 resume(脚本化契约)。

**施工**:8 个代码 task + 集成测 task + docs 收尾,共 12 commits。

- **Task 1 —— `archive/sanitize.py`**:`sanitize_transcript(parts) -> (full, appended)` 纯函数,扫尾部孤儿 ToolCall **追** synthetic `ToolResult(status="cancelled")`(语义对齐运行时 cancel_compensation),不做 I/O
- **Task 2 —— `archive/lock.py`**:`acquire_thread_lock` context manager,`fcntl.flock LOCK_EX|LOCK_NB` 独占,锁文件 `<archive_dir>/threads/<tid>.lock`;进程崩溃内核自动释放无 stale lock。新增 `SessionLockError` / `ResumeError` 挂 errors 家族
- **Task 3 —— `archive/loader.py`**:`load_for_resume(archive_dir, tid) -> LoadedSession` 编排 查index → 加锁 → load_session → sanitize → 有孤儿则 ensure_session(幂等接续水位) + append_new 落盘;锁生命周期契约(成功交 caller / 失败前释锁)
- **Task 4 —— `cli/session_picker.py`**:prompt_toolkit Application `pick_session(entries)`,↑↓ Enter Esc/q/Ctrl+C;`_relative_time` / `_format_row` 辅助函数(9 单测)
- **Task 5 —— `cli/resume.py`**:resolver 三入口(`resolve_by_prefix` 0/1/多命中 / `resolve_by_picker` / `resolve_latest`)+ `apply_to_checkpointer`(aupdate_state 灌 transcript + 6 字段归零,不追加 UserText)+ `format_resume_banner` + `list_sessions_command`(TTY rich.Table / pipe TSV)
- **Task 6 —— `cli/main.py`**:argparse 新增 --resume/-c/--sessions;`decide_mode` 加 list_sessions 分支
- **Task 7 —— `cli/repl.py`**:`Repl.__init__` 加 `resume_from` / `archive_dir`;`Repl.run()` 首轮 apply + banner(在 try 内保证 apply 异常时 finally 释锁)+ finally 释锁;`run_repl` 顶层 resume flag 路由
- **Task 8 —— `cli/slash.py`**:`/resume`(PromptSession.prompt_async 二次确认 → picker → 锁切换先接管新再释放旧 → apply + 重建 renderer + banner)+ `/sessions`(委派 list_sessions_command)
- **Task 9 —— 集成测**:`tests/integration/cli/` 3 条真跑 build_react_graph + InMemorySaver + ArchiveWriter(round_trip 2 / orphan / lock_conflict)
- **手测清单**(`mydocs/manual-tests/resume.md`,本地不追踪):12 场景,controller 已实测 10 条 CLI 场景全绿(A/B/D/E/F/G/H/I/J/K:--help / --sessions 空 / 打表 / 无匹配 exit1 / 前缀 resume banner / 多命中 ambiguous / -c 最近 / -c 空降级 / 跨进程锁冲突 / 孤儿补 synthetic 落盘),picker ↑↓ 交互 + REPL 内 /resume /sessions 需真 tty 手测

**遗留 minor findings**(8 task review 累积,均非阻塞):

- **Task 1**:`sanitize_transcript` 用 `Transcript.orphan_tool_calls()` 全局扫描(非仅尾部),行为更安全但测试未固化"中间孤儿"case
- **Task 4**:`_relative_time` 的 `delta.days==1` 把 25-47h 都判 "yesterday"(picker 显示用,语义隐患影响极轻)
- **Task 4 / Task 6**:各一条恒真/缺 docstring 的测试风格问题
- **Task 8**:slash.py 模块内 import 用 # noqa: E402(避免顶部循环 import);conftest minimal_repl_kwargs 返回类型裸 dict
- **Task 9**:orphan 集成测磁盘落盘验证只断言数量未断言 status=="cancelled"(严格性稍弱)

触发条件:某条引起实际 bug 或进 Phase 3 抽 runtime 时批量清。

**关联**:
- Spec: `mydocs/specs/2026-07-09-resume-design.md`(本地不追踪)
- Plan: `mydocs/plans/2026-07-09-resume-plan.md`(本地不追踪,10 tasks)
- 手测清单: `mydocs/manual-tests/resume.md`(本地不追踪)

---

## 2026-07-09 —— Phase 2B 完工:subagent 委派(分支 A + B + C)

**分支**:`feat/subagent`,合入 `feat/mcp-integration` 收尾 Phase 2B。总 14 commits(Task 1-11)+ 本条 docs 收尾。前置分支 A(`run_agent_stream` 抽取)+ B(`CancellationToken.spawn_child()` 父子树)已合入。

**能力**:主 agent 通过 `spawn_subagent(agent_name, prompt)` 工具委派子任务给 worker,worker 带独立 transcript、独立工具白名单(spec.allowed_tools 过滤)、独立 recursion 预算、独立 checkpoint。跑完返 XML `<task_result task_id="..." agent="..." status="...">...</task_result>` 字符串塞回主 agent 消息流。首版内置 `researcher`(readonly 工具白名单:read_file / glob_search / web_search / doc_search)。

**分支 A(`run_agent_stream` 抽取,已合入)**:

- 把 `runtime/turn.py` 里 astream_events(v2) + recursion 补偿 + cancel 兜底的核心循环抽成 `runtime.run_agent_stream(app, inputs, config, token, recursion_config, on_recursion_compensate=None)`,`run_turn` 变成薄壳
- executor 复用同一个内核跑子 graph,recursion / cancel 语义与主 turn 完全对齐
- `on_recursion_compensate` 回调让子 turn 撞顶时不写主 transcript,只吐 `on_recursion_limit` 合成事件给 executor

**分支 B(`CancellationToken` 父子树,已合入)**:

- `CancellationToken.spawn_child()` + `_children: WeakSet[CancellationToken]` + sentinel 泄漏兜底
- 父 cancel 广播到所有子(subagent 主动取消 / SIGINT 到主 都级联到 worker)
- 子 cancel 不影响父(subagent OOM/timeout 不牵连主 agent)
- ContextVar 内 `current_token()` 语义不变

**分支 C(`feat/subagent`,本次)**:

- **`src/agent_lg/agents/spec.py`** —— `SubAgentSpec` frozen dataclass(name/description/system_prompt/allowed_tools/model_override 5 字段 + regex 校验)
- **`src/agent_lg/agents/registry.py`** —— dict-based `SubAgentRegistry`,register/get/list_specs/`__len__`
- **`src/agent_lg/agents/builtin.py`** —— `RESEARCHER` spec + `BUILTIN_SUBAGENTS` tuple
- **`src/agent_lg/agents/executor.py::run_subagent`** —— subagent 执行主体。四分支返回(completed / cancelled 穿透 / error XML / timeout XML);内部构造 child InMemorySaver + `build_react_graph(llm, filter(main_tools, allowed_tools), ...)` + 跑 `run_agent_stream` 复用分支 A;`llm_step_count` + `tool_call_count` 双计数;`_subagent_recursion_compensate` 回调兜住撞顶 → XML error 分支;`_short_traceback` 截断到 200 字防主 LLM 上下文被吞
- **`src/agent_lg/tools/spawn_subagent.py::make_spawn_subagent_tool`** —— 装配阶段工厂,闭包捕获 registry / main_tools / settings / llm;description 动态罗列已注册 subagent name + description 给主 LLM 挑选
- **`src/agent_lg/config/settings.py`** —— 新增 `subagent_timeout_default_sec: float = 300.0`
- **CLI 装配**(`cli/oneshot.py::_assemble_subagent_tool` + `cli/repl.py:497-560`):`assemble_tools` 后追加 `wrap_tool(spawn_subagent_raw, timeout=subagent_timeout_default_sec)` 到主 agent tools
- **renderer 分流**(`cli/render.py::_render_subagent_event`):非 debug 单行摘要(`▸ [researcher] running... / ↳ tool_name / ▸ [researcher] 7 steps, 14 tool_calls, 4.2s`),debug 展开子事件加 `[subagent:<task_id>]` 前缀;通过 `event.metadata.agent_lg_subagent` 分流,避免与主 astream_events 双显(**方式 D**,Task 11 手测修)
- **集成测**(3 个):`test_subagent_e2e_flow`(3 测,主 graph 装配 → 主 LLM tool_call → executor 跑子 → XML 返;含"child_tools 不含 spawn_subagent"契约测)+ `test_subagent_cancel_cascade`(3 测,主 turn 中 subagent → root_token.cancel → 主+子 transcript 都有 Cancelled Part)+ `test_subagent_failure_matrix`(4 测,timeout / recursion / exception / completed 四分支 XML 结构)
- **单测**:`test_executor.py` 15 条(含 FakeChatModelWithTools 覆盖装配 / 未知 agent_name / 空 tools 过滤 / recursion / timeout / cancelled 穿透)+ `test_render_subagent.py` 11 条(renderer 分流)
- **手测清单**(`mydocs/manual-tests/subagent.md`,本地不追踪):5 条 5-10 分钟跑完;条 1-4 已过;条 5 pt 交互功能未受 subagent 分流侵扰
- **Task 11 手测修 3 个 UI 缺陷**:(1) 方式 D metadata 分流消除双显(commit 6242045);(2) `step` 语义从 astream_events chunk 数改为 LLM step + tool_calls 双计数(commit 2e84f46);(3) 任务期取消后空闲期 Ctrl+C 无反应 —— `_request_cancel` 尾部加 `cancel_event.clear()`(commit 6254871)+ 集成测防复发(commit 1f40d5c)

**契约保证**:

- `spawn_subagent` 只在**主 agent** tools 里,executor 传给子 `build_react_graph` 的 tools **必然不含** spawn_subagent —— `test_subagent_e2e_flow::test_child_tools_never_contain_spawn_subagent` 集成测守护
- subagent transcript 独立 InMemorySaver,函数返回后 GC,与主 checkpointer 不交叠
- CancelledError 穿透而非包 XML(主 turn 的 cancel_compensation 会补孤儿 ToolResult;这里 cancelled 分支 XML 写出来也不会被消费)

**非目标(spec §非目标,不做)**:

- Resume / background / 多层递归(default subagent tools 不含 spawn_subagent)
- 并发 subagent(首版串行,虽 task_id 已派)
- 子 transcript 持久化(函数返回即 GC)
- model_override 切换(spec 留字段,首版复用主 agent llm)

**遗留 backlog(不阻塞合并)**:

- **`wrap_tool` 双层结构在 subagent 里产生 `↳ tool_name` 双显**(Task 11 手测 3 轮侦查锁定):`wrap_tool._runner` 内 `t.ainvoke` 触发内层原始工具的独立 LangChain run,子 graph 内每次 tool_call 发 2 个 `on_tool_start`。方案 C 变体施工 plan 完整(assembly 返回 `AssemblyResult` NamedTuple + `tool_timeout_map`,executor 内部按子专属 timeout wrap),暂挂 backlog。**根因笔记**:`mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md`。UI 装饰性 bug,不影响正确性 / 性能 / cancel 语义
- Method D `↳ tool_name` 与 wrap_tool 双层 bug 同源,合并处理
- `[subagent:xxx]` 前缀在 debug 模式的位置微调(cosmetic)
- subagent transcript recursion 补偿的完整性(Task 10 review L1)

**关联**:
- Spec: `mydocs/specs/2026-07-08-subagent-design.md`
- Plan: `mydocs/plans/2026-07-08-subagent-plan.md`(本地不追踪)
- 手测清单: `mydocs/manual-tests/subagent.md`(本地不追踪)
- 根因笔记(遗留): `mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md`(本地不追踪)

---

## 2026-07-08 —— 方式 E:pt key binding 接管 Ctrl+C + shield 恢复(方案三部分收回)

**分支**:`fix/sigint-pt-keybinding`,基于 `feat/mcp-integration` 切出,合回同一分支。

**背景**:方案三(2026-07-07)合入后手测发现空闲期单击 Ctrl+C 直接抛 traceback。
根因诊断:pt 3.x 在 raw mode 下把 tty ISIG 关闭(`vt100.py:262`),用户手按
Ctrl+C 只产生 stdin 字节 `\x03`,**不产生 SIGINT signal**;方案三改造的
signal handler 空闲期从未被激活。方案三 e2e 4 条全绿是盲点 —— e2e 用
`_NoOpApp` 不启 MCP + `os.kill(pid, SIGINT)` 走 syscall 直发绕过 raw mode。

**修法(方式 E)**:

- **`src/agent_lg/cli/stdin_source.py`**:构造 `PromptSession(key_bindings=kb)`
  时注入自定义 `KeyBindings`,override pt 默认 `@handle("c-c")` binding。
  pt 默认行为 `event.app.exit(exception=KeyboardInterrupt())` → 抛 KI;
  我们改为 `cancel_event.set() + event.app.exit()`(无 exception)→
  `prompt_async` 干净返回 None → `read_line` 观察到 None → clear event
  → `raise KeyboardInterrupt`。双击防重入:`if cancel_event.is_set(): return`
  避免 pt 已在 shutdown 中时重复 `app.exit()`。
- **`src/agent_lg/cli/stdin_source.py::_install_sigint_guard_unix`**:新增
  `get_pt_app_exit` 可选参数。真 SIGINT 到达时(`os.kill` / 外部杀 /
  非 raw mode 场景)handler 除 `cancel_event.set()` 外也调
  `loop.call_soon_threadsafe(session.app.exit)` 让 `prompt_async` 打断,
  与 pt binding 路径出口对齐(都是 `prompt_async` 返回 None)。
- **`src/agent_lg/cli/stdin_source.py::read_line`**:从方案三的 asyncio.wait
  双等**大简化**为直接 `await prompt_async` + 判 None → 翻译 KI。空闲期
  无 signal path,不再需要在同一层等 signal event。
- **`src/agent_lg/cli/repl.py` + `src/agent_lg/cli/oneshot.py`**:**恢复**
  方案三拆除的 `asyncio.shield(mcp_manager.stop())` + `try/except
  CancelledError` 补丁。方案三假设 shield 是给 signal path 用的 —— 手测
  证明**即使 `/exit`**(不走 SIGINT)也撞 anyio "different task cancel
  scope",根因是 MCP stdio_client 的 anyio TaskGroup shutdown 阶段自身的
  scope cancel 传播,与 signal 无关。shield 必要,方案三拆除是错的。
- **单测**:`tests/unit/cli/test_stdin_source.py` 里 4 条方案三 asyncio.wait
  双等分支测**删除**;新增 4 条方式 E 测(正常返回 / None→KI + clear /
  EOF 冒泡 / key binding 装配检查)。922 unit tests 全绿。

**方案三的净收益(不 revert)**:

- 方式 E 让用户手按 Ctrl+C 单击提示、双击退出走通(方案三之前根本走不通)
- `has_current_turn` closure 彻底删除 —— handler 逻辑收敛,`_request_cancel`
  是唯一取消入口。Phase 2B subagent tree cascade 只需在集中点加一行
  `token.cancel_tree()`,不用改 handler
- pt 交互层与 signal 层解耦认知:前端 native cancellation(Web/TUI 未来
  接入时)可照抄"binding/handler → set event → 主循环消费"这条 pattern
- CancellationToken tree cascade 就绪:Layer 3 一字未改

**残留(defer 到 backlog)**:

- MCP shutdown 阶段 2 条 anyio "different task cancel scope" warning
  (shield 独立 task 与 REPL main task 跨 task 关 AsyncExitStack)——
  cosmetic 无害,与 `docs/todo.md` Backlog "anyio TaskGroup 并发化改造"
  合并处理(每个 client 独立 task 用 shield 隔离能自然消除)
- 方案三 spec(`mydocs/specs/2026-07-07-sigint-guard-cancel-event-design.md`)
  的 "shield 可拆除"假设作废;根因笔记落 `mydocs/problems/2026-07-08-
  pt-raw-mode-swallows-sigint.md`。方案三 spec **不删**,作为"假设错误
  被手测推翻"的历史记录

**Phase 2B subagent 施工前置洞察**:

- **e2e 盲点**:方案三 e2e 用空 `_NoOpApp` 骗过了 opus final review。Phase 2B
  必须有含真 subagent(至少最小 async task)的 e2e,不能纯 mock
- **anyio scope task-affinity**:worker 若也用 anyio TaskGroup(比如跑真
  MCP client),cleanup 路径要用 shield 或独立 task 隔离
- **取消入口收敛**:signal / stdin byte / Web message / TUI event 都应
  通向同一 `cancel_event` 或未来的 `token.cancel_tree()`。Layer 1 不再
  判"任务期/空闲期",判断在 `_request_cancel` 集中点

**关联**:
- Spec: `mydocs/specs/2026-07-07-sigint-guard-cancel-event-design.md`(假设错误已在 problem 笔记标注)
- Plan: `mydocs/plans/2026-07-07-sigint-guard-cancel-event-plan.md`
- 根因笔记: `mydocs/problems/2026-07-08-pt-raw-mode-swallows-sigint.md`(本地不追踪)

---

## 2026-07-07 —— SIGINT 单入口重写 + shield 拆除(方案三)

**分支**:`feat/sigint-cancel-event-single-entry`,已合回 `feat/mcp-integration`。

**变更**:

- `src/agent_lg/cli/stdin_source.py`:SIGINT handler 去分支,一律
  `cancel_event.set()`;不再调 `signal.default_int_handler`(后者让
  Python 3.11+ asyncio 底层 cancel main task,污染 anyio scope 契约)。
  `read_line` 重写为 `asyncio.wait([prompt_task, cancel_task], FIRST_COMPLETED)`
  双等;cancel 先到 → `self._session.app.exit()` 干净还原 pt raw mode
  → `raise KeyboardInterrupt`。`_install_sigint_guard_unix` /
  `_install_sigint_guard` / `StdinInputSource.__init__` 三处签名删
  `has_current_turn` 参数。
- `src/agent_lg/cli/repl.py` + `src/agent_lg/cli/oneshot.py`:finally
  拆 `asyncio.shield(mcp_manager.stop())` + `try/except CancelledError`
  补丁(见历史 commit b77371f);直接 `await stop()`,与 anyio scope
  同 main task,契约干净。
- `tests/unit/cli/test_stdin_source.py`:改写空闲期测(断言 cancel_event
  被 set,不再 raises KI);新增 4 条 read_line 双等分支测(cancel→KI +
  clear 检查、正常 prompt + task 清理、EOF 冒泡不误翻、app.exit 异常兜底)。
- `tests/e2e/test_repl_sigint.py`:新增 `test_double_sigint_shutdown_no_anyio_scope_error`
  作为方案三验收锚点(stderr 断言无 "different task cancel scope" /
  "Attempted to exit cancel scope" / "Traceback")。
- `tests/e2e/_repl_driver.py`:与生产代码签名对齐,去 `has_current_turn`
  forward-reference 闭包。
- `mydocs/manual-tests/sigint-cancel-event.md`:5 条手测清单(本地不追踪)。
- `mydocs/architecture.md`:取消机制章节 Layer 1 描述从"两条分派"改成
  "单入口 cancel_event"。

**未动**:CancellationToken API(Layer 3);`_request_cancel` 集中点
(Layer 2);ToolWrapper `raise_if_cancelled` + `wait_for`(Layer 4);
MCP 生产代码;Windows stub 行为(退化到 prompt_async 直等);
`tools/shell.py` 的 shield(无关领域);`_should_exit` flag(仍服务于
双击退出的正常 return 路径)。

**Phase 2B 联动**:未来 subagent 落地时,`_request_cancel` 内加一行
`root_token.cancel_tree()` 即可级联所有 child token —— SIGINT 单入口已就位,
不再需要多路对齐。

**关联**:
- Spec: `mydocs/specs/2026-07-07-sigint-guard-cancel-event-design.md`
- Plan: `mydocs/plans/2026-07-07-sigint-guard-cancel-event-plan.md`
- 前身 Spec(三件套保留): `mydocs/specs/2026-05-28-sigint-guard-design.md`

---

## 2026-07-07 —— Plan C (MCP 集成收尾：e2e 测试 + 文档 + Minor 清扫)

Spec: `mydocs/specs/2026-07-06-mcp-integration-design.md` §8 Step 12-13
Plan: `mydocs/plans/2026-07-06-mcp-integration-plan-C.md`
分支: `feat/mcp-integration` (Plan A + B + C 合计 ~36 commits，准备合 main)

**新增**:
- `tests/integration/mcp/test_filesystem_e2e.py` (Task 1) — 起真
  `npx -y @modelcontextprotocol/server-filesystem` 子进程走真 mcp SDK,
  覆盖 5 个测试:
  * connect + list_tools + Roots handler 装配
  * call read_file 真调 SDK
  * cancel in-flight tool call (session 保留)
  * disconnect 干净退出 (anyio task-affinity 回归防护)
  * McpManager start-before-assemble 顺序契约 (Plan B Task 9 修的坑)
- `mydocs/manual-tests/mcp-e2e.md` (Task 3, 本地不追踪) — Plan B 手测 10 条
  形式化, 未来手测有清单
- README MCP 段 (Task 3) — 新人可复制粘贴的 .agent-lg/mcp.json 示例 + 3 层
  配置说明 + `/mcp` slash 命令表 + CLI flag 表

**门控**:
- e2e 测试用 `skipif(shutil.which("npx") is None)` 单层门控, 无 npx 静默跳过
- 每测 90s asyncio.wait_for 兜底 (含 npx 首次拉包上限)
- CI 有 Node.js 环境即自动跑; 本地 `uv run pytest tests/integration/mcp -v`

**Minor 清扫** (Task 2, 1 commit, 13 items):
- `mcp/client.py`: `_build_roots_callback` 显式类型 `Callable[[object], Awaitable[object]] | None`,
  去掉 `# type: ignore[return]`; `_cb` 参数/返回从 `Any` 改 `object`
- `tools/mcp_source.py`: 删已过期的 `try/except ImportError` fallback (McpManager
  已在 `agent_lg.mcp.__all__`)
- `cli/banner.py`: 删 `_print_sequential` 里的 dead `triggered` 状态跟踪
- `cli/repl.py:43` / `cli/oneshot.py:15` / `tools/assembly.py:19`: submodule import
  `from agent_lg.mcp.manager import McpManager` → `from agent_lg.mcp import McpManager`
- `tests/unit/mcp/test_client.py`: `if cb is not None:` → `assert cb is not None`
  (mcp>=1.0 是硬依赖, 松守卫让 SDK 若坏了退化 vacuous pass 是漏洞)
- `tests/unit/tools/test_assembly.py`: `original_wrap_tool` → `original_wrap_tools`
  (名字对齐语义)
- Task 1 review 补 5 items (根因分析 / 类型完整性 / 错误处理 / 文档精确 / 边界覆盖)

**验证**:
- 全项目 `uv run pytest -q`: 946 passed / 6 skipped
- 有 npx 环境: `uv run pytest tests/integration/mcp -v`: 5 passed (~2-4 min)
- 无 npx: `5 skipped [100%]`
- 手测 10 条对照 `mydocs/manual-tests/mcp-e2e.md` 走过

**分支合并准备**: Plan A + B + C 收口, feat/mcp-integration 可合 main。

---

## 2026-07-07

### 修 compact 触发链路两个 bug（`fix/last-input-tokens-cross-turn` 分支，2 commits）

**背景**：用小窗口配置（`MODEL_CONTEXT_WINDOW=8000 + COMPACT_BUFFER_TOKENS=3000 →
threshold=5000`）测试压缩时，第一次撞出两个从早期就在但被大默认值遮蔽的 bug。

**Bug 1**：`ReactState.last_input_tokens` 跨 turn 被抹为 0（`47fa684`）

Reducer 是纯覆盖式 `lambda _old, new: new`，而 `initial_react_state` 每 turn 都塞
`last_input_tokens: 0` 进 inputs schema。LangGraph 合并时 `reducer(5662, 0) → 0`,
checkpoint 里上 turn 的真值被抹掉 → `_route_compact` 拿到 0 → 走 chars/4 fallback →
即使 toolbar 已经显示撞线也不触发自动压缩。

修法：reducer 改成 `lambda old, new: new if new > 0 else old`，把 0 语义化为
"本次无更新"（一致对齐 call_llm 中 provider 不返 usage 的降级路径 —— 那种情况下
保留上次真值反而更正确）。

从 6-16 引入字段就存在，默认阈值 108K 极难撞到而躺了 20 天。

**Bug 2**：`pick_split_point` 内部估算重复计入 tools_schema（`424797e`）

`tail_budget_tokens` 语义 = "conversation 内容额度"（caller 通过
`effective_tail_budget()` 已把 tools_schema + system_prompt 等固定 overhead 从
context_window 里扣掉了）。而 `pick_split_point` / `_step_split_into_tail`
内部 per-turn / per-step estimate_tokens 调用**透传** tools_schema_text →
tools_schema（~2000 tokens）被重复计入每个 step 的预算 → tail_budget 较小时任何
step 都秒穿 budget → 全部 `tail_too_large` noop。

修法：镜像上次 `system_prompt_text` 的处理（`ce8d700`），把 tools_schema_text
从 `pick_split_point` / `_step_split_into_tail` 三处内部 estimate 调用去掉；
函数签名保留参数保 API 对称 + 未来 wire_overhead 建模透传口径。

`should_compact` / `estimate_tokens` 面向 LLM 定义域（加 tools_schema）；
`pick_split_point` 面向 conversation 切分（不加）。两侧口径明确分离。

涉及文件：
- `src/agent_lg/graphs/state.py`: `last_input_tokens` reducer 改新语义 + docstring 复盘
- `src/agent_lg/compaction/policy.py`: `pick_split_point` / `_step_split_into_tail`
  三处内部 estimate 不再透传 tools_schema_text；docstring 合并 tools_schema /
  system_prompt 语义说明
- `tests/unit/graphs/test_state.py`: reducer 语义单元测更新（4 case: 覆盖 / 保留 /
  首轮零 / 跨 turn 保护）
- `tests/unit/graphs/test_react.py`: 加 `test_last_input_tokens_survives_across_turns`
  集成守护（真 checkpointer + fake `AIMessage.usage_metadata` 验证跨 turn 保留）
- `tests/unit/compaction/test_policy.py`: 加两条 tools_schema 不透传守护
  （view-fits 早退路径 + step 下沉切分路径）

全量 801 unit + integration 通过。

### MCP 集成 Plan A —— 底层通路（`feat/mcp-integration` 分支，14 commits，未合并）

**里程碑**：`src/agent_lg/mcp/` 子系统内核就位。能用 `McpClient` 走完 connect →
list_tools → call_tool → disconnect 全链路（mock SDK 单元测过），Plan B 只需
在装配层拼一个 `McpManager` + `McpSource` 就能接入主图。**不含**：McpManager、
`tools/mcp_source.py`、CLI 接入（`--no-mcp` / banner / `/mcp` slash）、Roots
handler、真实 filesystem server 集成测试、README/changelog 用户可见段。这些
在 Plan B / Plan C。

**架构骨骼**（`mcp/` 内单向依赖）：`types → config → adapter / transport /
lifecycle / logs / reconnect → client`。所有内部模块只从 `agent_lg.mcp` 顶层
（Plan B / C 消费）走 9 个符号：`McpClient`、四个 config 类、`load_mcp_config`、
`McpServerStatus` / `TransportKind` / `ServerStateSnapshot`。

**逐 task 交付**（Task 0-12，subagent-driven-development 每 task 一 subagent
+ spec/quality 双段 review）：

- Task 0 (`3b64d58`)：分支从 `main` 拉起 + `pyproject.toml` 加 `mcp>=1.0`
  和 `psutil>=6.0` + 建 9 个 `mcp/` 空模块 + `tests/unit/mcp/` 目录
- Task 1 (`dad25d7`)：`mcp/types.py` — `McpServerStatus` / `TransportKind`
  enum + `ServerStateSnapshot` frozen dataclass；`errors/types.py` 加
  `McpError(AgentError)` + `errors/__init__.py` 重导出
- Task 2 (`9687110`)：`mcp/config.py` pydantic 单 server 模型（Stdio/Http/Sse
  discriminator union）+ `expand_env_vars` 支持 `${VAR}` 与 `${VAR:-default}`
  语法（未定义变量硬报错）+ `_load_single_file` 内部辅助
- Task 3 (`82f396d`)：`load_mcp_config()` 3 层合并（CLI > project > user，
  覆盖式）+ server 名含 `__` 拒绝（避免与 `mcp__<server>__<tool>` 前缀冲突）
- Task 4 (`2ee58e3`)：`mcp/adapter.py` `mcp_tool_to_base_tool` — MCP Tool →
  LangChain StructuredTool，name 前缀 `mcp__<server>__<tool>`，args_schema
  直接透传 JSON Schema dict（LangChain 1.4 原生支持）
- Task 5 (`dab8fc8`)：`format_tool_result(result) → (text, is_error)` —
  text 内容用 `\n` 连接；image / resource 等其他类型 → `[unsupported content
  type: {type}]` 占位；`isError=True` 由 caller 决定包 ToolError
- Task 6 (`8d3f059`)：`mcp/transport.py` `create_transport(config)` 工厂
  按 config.type 分派到 SDK 的 `stdio_client` / `streamablehttp_client` /
  `sse_client`；env 空 dict 走 SDK 继承（`dict(env) or None`）
- Task 7 (`855ddc7`)：`mcp/lifecycle.py` `shutdown_stdio_process` POSIX
  信号阶梯 SIGINT→100ms→SIGTERM→400ms→SIGKILL + `psutil` 递归杀子孙进程；
  实测发现 macOS 两处必要偏离：`_is_alive` 过滤 `STATUS_ZOMBIE`（否则
  `psutil.pid_exists` 对 zombie 返 True 让 wait 循环白转）+ snapshot-family-
  once（不 per-step 重走 —— shell wrapper zombie-exit 后 Python 孙进程
  reparent 到 PID 1，per-step 走不到）
- Task 8 (`5742957`)：`mcp/logs.py` `StderrCollector` 后台 pump `stderr`
  → `logs/mcp/<name>.log` + 按 `max_bytes`（默认 10MB）rotate 保留 3 个 +
  `tail(n)` API 用 `deque(maxlen)` 内存安全
- Task 9 (`29dee5a`)：`mcp/reconnect.py` `reconnect_with_backoff` 纯函数
  默认 [1s, 2s, 4s]；`CancelledError` 透传；`sleep_fn` 可注入方便测试
- Task 10 (`3e70ce7` + fix `3eb710c`)：`mcp/client.py` `McpClient` 单
  server 完整生命周期 —— `connect` / `list_tools` / `disconnect` 用
  `AsyncExitStack` 管理 transport + session 两层 CM；`_call_tool_impl`
  留 stub 待 Task 11 补
  - **round 1 finding（Important）**：`connect()` 重入时不 close 旧
    `_stack` → 泄漏 subprocess/HTTP 连接
  - **round 2 fix**：`connect()` 顶部加 `if self._stack is not None: await
    self.disconnect()` 排空旧栈；加回归测试
    `test_client_reconnect_closes_previous_stack`
- Task 11 (`00956f4`)：`_call_tool_impl` 真实实现 —— unavailable 抛
  `ToolError("[MCP <name>] server unavailable")`；session 异常 wrap 成
  `ToolError`；`format_tool_result` 拿 `(text, is_error)`，`is_error=True`
  → `ToolError`。`status_snapshot()` 打包 `ServerStateSnapshot`
- Task 12 (`354129b`)：`mcp/__init__.py` public API 收口 —— `__all__`
  精确 9 个符号，无 `_` 前缀内部辅助泄漏；`test_public_api.py` 守护

**测试**：76 个 mcp/ 单元测试全绿；全项目 877 passed / 6 skipped，无回归。

**Final whole-branch review**：Ready to merge。3 个跨文件集成 seam
（adapter.CallFn ↔ client.\_call\_tool\_impl 签名 / format\_tool\_result 元组解
↔ client 解包 / AsyncExitStack transport-first + session-second 生命周期）
全部验证正确。0 Critical / 0 Important。6 Minor findings 归到 Plan B 里手：

- `lifecycle.py:84,86` — `get_event_loop().time()` 应改 `get_running_loop().time()`
- `lifecycle.py:85` — `_wait_until_gone(timeout_ms=0)` 仍会 sleep 一次 20ms
- `lifecycle.py:49` — `_is_alive` 只 catch `NoSuchProcess`，`AccessDenied` 未兜
- `config.py:106` — `_expand_env_in_config_dict` 用裸 `dict` 注解（私有辅助）
- `config.py:32-38` — `_USER_CONFIG_PATH` 从常量改成函数（为 test monkeypatch，
  语义等价）
- `test_adapter.py:130` — test 侧 `dict[str, Any]` 与生产 `dict[str, object]`
  不一致（cosmetic）
- `transport.py` — `dict(config.env) or None` 让空 dict 变继承父环境（默认合理，
  Plan B 视需要显式化）

Plan B 装配点（明确延期）：`reconnect_with_backoff` 尚未在 `McpClient.connect`
里装配；Roots/list capability handler 未注册；`McpManager` 层若要"clean
disconnect"独立状态需自己扩。

**分支处置**：暂不合入 main、不 push；等 Plan B 也施工完再一起合。

### MCP 集成 Plan B —— 装配 & CLI 接入（`feat/mcp-integration` 分支续 Plan A，17 commits，未合并）

**里程碑**：REPL 启动看见 MCP banner 逐 server tick、`/mcp` slash 命令可
运行时控制、LLM 能调 `mcp__<server>__<tool>` 工具（面板走 `server: tool(arg=preview)`
摘要、错误带 `[MCP <server>]` 前缀）。端到端手测在真 filesystem MCP server 上
全绿。**不含**：`tests/integration/mcp/` 自动化集成测试、手测清单 10 条形式化、
README MCP 使用段 —— 归 Plan C。

**逐 task 交付**（Task 0-13，subagent-driven-development）：

- Task 0 (`db81b39` + fix `1c0629d`)：Plan A 尾巴清扫（6 Minor findings 全清）+
  Roots handler 装配（生产路径 `list_roots_callback` 走 SDK `ClientSession.__init__`，
  返 `ListRootsResult(roots=[Root(uri=file://<cwd>, name="workspace")])`）+
  remote transport reconnect 装配（exp backoff 3 次）+ `disconnect()` 语义化
  `connected → disabled`（区分"运行时禁用"vs"failed"）。
- Task 1 (`c19a5a6` + fix `60be962`)：`McpManager` 骨架 —— `start(progress_cb)` +
  `stop()` + `servers()` accessors。fix round 补 failed progress 事件覆盖 +
  `stop()` 清 `_clients` 避免 Task 3 reload 循环里累积重复。
- Task 2 (`6a40f10`)：`list_tools()` 聚合 + `list_servers()` 快照。
- Task 3 (`4ec931d`)：`disable(name)` / `enable(name)` / `reload(name=None)`
  运行时控制（幂等 + 未知 name 走 warning）。
- Task 4 (`c8efed0`)：`tail_logs(name, lines=200)` — 走 `<log_dir>/mcp/<name>.log`
  用 `deque(maxlen)` 内存安全。
- Task 5 (`48feb40`)：`tools/mcp_source.py` — `McpSource` 是 `ToolSource` 契约
  第三个实现 + `get_tool_timeout(name, default)` 提供 per-server timeout 查询。
- Task 6 (`2541dc4`)：`assemble_tools(settings, mcp_manager=None)` 改造 —
  内置+RAG 一批走 `wrap_tools(timeout=settings.tool_timeout_default_sec)`，
  MCP tool 逐个 `wrap_tool(timeout=mcp_source.get_tool_timeout(...))`。
- Task 7 (`60f4903`)：`Settings` 加 `mcp_enabled` / `mcp_timeout_default_sec` /
  `mcp_debug` 三字段 + `.env.example` 追加 MCP 段。
- Task 8 (`089fb58`)：CLI argparse `--no-mcp` / `--mcp-config PATH` /
  `--mcp-debug` 三 flag。
- Task 9 (`4bf846d` + fix `9158939`)：`run_repl` / `run_oneshot` 顶层构造
  McpManager + try/finally 保 stop；`Repl.__init__` 收 `mcp_manager` 可空参数。
  **fix round 修 correctness bug**：原来 `assemble_tools` 在 `manager.start()` 之前调，
  `McpSource.load()` 返 `[]` 让图冻在无 MCP 工具的状态 —— reorder 到 start 先，
  Repl 只接一个已启动的 manager（Option A：Repl 不再拥有 MCP 生命周期）。
- Task 10 (`eeab8b3`)：`cli/banner.py` — `rich.Live` 逐 server tick（tty 分支）
  + 非 tty sequential fallback；替换 run_repl/run_oneshot 里的裸 `manager.start()`。
- Task 11 (`9c392d5`)：`cli/slash_mcp.py` — `/mcp` 单命令内部分派 5 个子命令
  （无参列表、reload、enable、disable、logs）+ `rich.Table` 状态颜色。
- Task 12 (`d4787c2`)：`cli/render.py::_format_tool_call_summary` 加 `mcp__`
  前缀通用分派 —— `_render_mcp_generic(name, args)` 走 `server: tool(arg=preview)`
  格式，不硬编具体 server。
- Task 13 (`cdf104a` + fix `b474712`)：`mcp/__init__.py` `__all__` 追加 McpManager
  （9→10 符号，插在 McpClient 之后不打乱 Plan A 顺序）。**fix round 修手测暴露的
  anyio cancel scope bug**：MCP SDK 的 `stdio_client` 用 anyio TaskGroup，要求
  同一 asyncio task 内 enter/exit；`McpManager.start`/`stop` 用 `create_task` +
  `gather` 让 push 和 aclose 分不同 task 违反契约。单元测用 `FakeTransportCM`
  逃过，真 SDK 抛 `"cancel scope in a different task"` + `stop` 泄漏
  `CancelledError`。修法：串行 `for c in ...: await c.disconnect()`，
  牺牲并行度换正确性（3 个 server 启动 ~6s vs 并行 ~2s，可接受）。加 2 个
  regression test 用 `asyncio.current_task()` 断言 same-task affinity。

**测试**：MCP 相关单元测约 20（Plan A 76 → Plan B 后 ~100+，含 test_manager 19、
test_mcp_source 7、test_assembly 4+existing、test_banner 4、test_slash_mcp 9、
test_render 5+existing）；全项目 941 passed / 6 skipped。

**端到端手测**（controller 层验证）：起真 filesystem MCP server：
- banner 逐 server tick 输出 `⏳ fs connecting... → ✓ fs 14 tools`
- Roots handler **生产路径工作**：filesystem server 打
  `Updated allowed directories from MCP roots: 1 valid directories`（Plan A 时
  日志是 `Client does not support MCP Roots`，Task 0 装配后消失）
- assemble_tools 返 20 工具（6 内置 + 14 MCP，全部 `mcp__fs__*` 前缀正确）
- disable / enable / reload / stop 语义正确 + 无 anyio 报错

**Plan A 遗留清理**（Task 0 一次收干净）：
- `lifecycle.py` deprecation `get_event_loop().time()` → `get_running_loop().time()`
- `_wait_until_gone(timeout_ms=0)` 早退
- `_is_alive` 加 `psutil.AccessDenied` catch
- `_expand_env_in_config_dict` 用 `_JsonValue` type alias 替代裸 `dict`
- `test_adapter.py` test 侧 `dict[str, Any]` → `dict[str, object]`
- `transport.py` env `{} → None` 决策注释显式化

**Fix round 累计**：4 个 task 走了 fix 循环（Task 0/1/9/13），每个都是先 review
发现问题、派 fix subagent、re-review 通过。fix wave 命中 3 类:测试覆盖缺口
(Task 1 failed 事件)、correctness bug (Task 9 assemble 顺序错、Task 13 anyio
cancel scope)、Plan A 遗留装配 (Task 0 Roots real wiring)。

**分支处置**：仍不合入 main、不 push；Plan C 施工完再一起合。

---

## 2026-07-06

### tool schema 纳入本地 token 估算 + 合并 estimate 单入口 (方向 8)

**BREAKING**: `TOKEN_ESTIMATE_CALIBRATION` 默认值 `1.4` → `1.0`。

补齐 tools schema 到本地估算：图工厂启动时用 `convert_to_openai_tool` 把 tools 列表
转成 OpenAI function-calling JSON schema，作为 `tools_schema_text` 参数单向透传给
`should_compact` / `pick_split_point` / `compact_transcript` / `context_status`。
实测 7 个工具场景下估算差值 ~2300 tokens 已消除。

**同步补齐 system prompt**：`estimate_tokens` 新增 `system_prompt_text` 参数，图工厂/REPL
从 `prompt_text` 单向透传，与 tools_schema_text 完全同构。语义分层：
- `should_compact` 的估算含 system prompt（对应 LLM 真值 `input_tokens` 的完整口径）
- `pick_split_point` 的 per-step / per-turn 估算**不**含 system prompt（`tail_budget_tokens`
  语义是 "conversation content 额度"，system prompt 是每轮固定 overhead，不属 tail）

**已知残差 ~800 tokens**：e2e baseline 实测 `real=3922 estimate=3111 rel_err=20.7%`
(short prompt + 全量 tools 场景)，剩余偏差来自 Anthropic wire 包装（tool 定义的
provider-specific 编码、message envelope、metadata），是**固定 overhead 不随对话放大**。
未用 calibration 补——calibration 是乘法系数，补固定成本会在长对话下过头；未来若做
wire overhead 显式建模再收紧 e2e 阈值。当前 e2e 阈值定 25%。

原 1.4 隐含地补偿了 tools schema 缺失；补齐后 1.4 会导致高估，因此改为中性默认 1.0。
用户升级后建议按自身语料重新校准 —— `/context` 命令可观察 tokenizer 估算 vs
`last_input_tokens` 的实际比值。

同时删除早期 debug patch `estimate_tokens_from_messages`（内部函数，无外部消费者），
回归 `mydocs/specs/2026-06-18-token-estimate-tokenizer-design.md` 的单入口设计。

涉及文件:
- `src/agent_lg/compaction/estimate.py`: 加 `build_tools_schema_text` helper，
  `estimate_tokens` 加 keyword-only 参数 `tools_schema_text` 与 `system_prompt_text`,
  删 `estimate_tokens_from_messages`
- `src/agent_lg/compaction/policy.py`: `should_compact` / `pick_split_point` 加透传参
  （`pick_split_point` 内部按 tail_budget 语义只透传 tools_schema_text，不透传 system_prompt_text）
- `src/agent_lg/compaction/runner.py`: `_estimate_view_tokens` / `compact_transcript` 加透传参
- `src/agent_lg/graphs/react.py`: `build_react_graph` 算 `tools_schema_text` 并把
  `prompt_text` 与 `tools_schema_text` 一并向下游注入
- `src/agent_lg/cli/repl.py`: `Repl.__init__` 加 `tools` 与 `system_prompt` 参数,
  `context_status` 透传两者
- `src/agent_lg/config/settings.py`: `token_estimate_calibration` 默认 `1.4` → `1.0`；
  两处 description 同步更新
- `tests/e2e/compaction/test_token_estimate_vs_real.py`: e2e 护栏,阈值 25%,
  记录 Anthropic wire 包装的固定 overhead 作为 baseline

---

## 2026-06-16 — 方向 4:tail_budget 硬上限 + L5 熔断 (spec mydocs/specs/2026-06-16-compaction-direction-4-design.md)

**修改文件**:
- `src/agent_lg/config/settings.py`:**删** `compact_preserve_recent_chars`(方向 3 字段);**加** `tail_budget_tokens: int|None`(显式覆写,留空走 `effective_tail_budget()`)、`tail_candidate_turns: int=2`(候选窗口大小,对齐 OpenCode `DEFAULT_TAIL_TURNS`)、`compact_failure_streak_max: int=3`(L5 熔断阈值,对齐 CC `MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES`);加 `effective_tail_budget()` 方法(`min(8000, ctx//4)` 默认上限,对齐 OpenCode `MAX_PRESERVE_RECENT_TOKENS`)
- `src/agent_lg/compaction/policy.py`:`pick_split_point` 重写 — 三态返回(0=head_empty / `len(transcript)`=tail_too_large / 物理 split idx),双层 turn→step 切分,严格硬上限 `tail_tokens <= tail_budget_tokens`
- `src/agent_lg/compaction/runner.py`:`compact_transcript` 新签名 `(*, transcript, client, tail_budget_tokens, compact_threshold_tokens=0, failure_streak_max=3, prior_streak=0, tail_candidate_turns=2, summary_max_chars, trigger="auto"|"manual")`;`CompactStats` 加 11 个观测字段(`noop`/`noop_reason`/`kept_turns`/`kept_steps`/`tail_tokens`/`tail_budget_tokens`/`summary_output_tokens`/`post_compact_view_tokens`/`still_overflow`/`streak_after`/`breaker_tripped`),**删** `success`/`trigger`/`chars_*`/`error_message`(方向 3 旧字段);streak 规则:`head_empty` 不增(上游误判)/ `tail_too_large` 与 `still_overflow` +1 / 成功且非 still_overflow → 0 / LLM 异常抛 `CompactionError` 不写 stats
- `src/agent_lg/errors/types.py`:加 `CompactionError(AgentError)`,从 `agent_lg.errors` 导出
- `src/agent_lg/graphs/state.py`:`ReactState` 加 `compact_failure_streak: Annotated[int, lambda _o, n: n]`;`initial_react_state` 默认 0
- `src/agent_lg/graphs/react.py`:`_route_compact` 加 `failure_streak_max: int` 参数,优先级 `enabled → streak >= max → should_compact → call_llm`(streak 触顶时短路 call_llm,不再 compact);`_make_compact_node` 改用新 `compact_transcript` 签名,return 带 `compact_failure_streak: stats.streak_after` 让 reducer override;`build_react_graph` 两处 `add_conditional_edges` 串 `failure_streak_max=settings.compact_failure_streak_max`
- `src/agent_lg/cli/repl.py`:`_run_compact_now` 改用 `tail_budget_tokens=settings.effective_tail_budget()`,`prior_streak=0` reset 语义(spec §4.5,用户手动触发=reset 信号),`trigger="manual"`;失败合并 `except Exception` + `_logger.exception` 留 traceback,跳 `aupdate_state` 不脏 state
- `src/agent_lg/cli/render.py`:`_render_compact_status` 加三新分支 — `breaker_tripped` 红 panel("⛔ Compact 熔断" + 提示用户 /compact 重置或 /reset 重开 turn)、`noop+head_empty` 黄文本(`tail_budget=N 装下整个 view`)、`noop+tail_too_large` 黄文本(`末步超 budget`);成功路径改用 `tokens_before/tokens_after`,不再读 `chars_*`

**用户迁移**:
- `.env` 里的 `COMPACT_PRESERVE_RECENT_CHARS=...` 已删,被 `extra="ignore"` 静默忽略
- 想调 tail 预算: 设 `TAIL_BUDGET_TOKENS=N` 显式覆写 `effective_tail_budget()`(否则走 `min(8000, ctx//4)`)
- 想调候选窗口: 设 `TAIL_CANDIDATE_TURNS=N`(默认 2,只在最后 N 个 turn 找切点;过小会 tail_too_large,过大会牺牲压缩比)
- 想调熔断阈值: 设 `COMPACT_FAILURE_STREAK_MAX=N`(默认 3;连续 N 次结构性失败后 `_route_compact` 短路 call_llm,需要用户手动 /compact 重置)
- 红 panel 触发条件: `stats.streak_after >= compact_failure_streak_max`,这时再触发的压缩会自己写红 panel + reset state

**架构含义**:
- `pick_split_point` 三态返回是核心解耦点 — runner / repl / route 都不再自行判定 head/tail 边界,统一从 stats 上读 `noop_reason`
- streak 写回路径: graph 路径走 `_make_compact_node` return 字典 → reducer override;repl 路径走 `aupdate_state` 显式写 `compact_failure_streak: stats.streak_after`(用户手动 = `prior_streak=0` → 成功 reset / 失败 streak_after≤1)
- 红 panel 渲染时机走 spec 选项 (a):`breaker_tripped` 落在 `CompactStats` 字段上,渲染层只读 event,不读 state

**测试**:
- 全量 690 passed,5 skipped(e2e 默认跳)
- 单元覆盖:`pick_split_point` 8 个用例(三态全覆盖)、`compact_transcript` 在 head_empty/tail_too_large/still_overflow/正常 4 路径上的 streak 计算、`_route_compact` 熔断短路、`PanelRenderer._render_compact_status` 3 个新 panel、`_run_compact_now` 在 success/swallow/skip 三态
- e2e `tests/e2e/test_compact_e2e.py` 改用 `TAIL_BUDGET_TOKENS=125`(token 等价于旧 `PRESERVE_RECENT_CHARS=500`)

**已知遗留**:
- `LLMClient.summarize` 协议返 `str` 不返 `usage`,`CompactStats.summary_output_tokens` 永远 None;若后续要做 summary 成本审计,需扩协议
- repl 红 panel 用 `console.print` 文本,不是真正的 rich Panel(Repl 主路径文本输出风格,与 graph 内 Panel 异步渲染区分)

---

## 2026-06-16 — 方向 3:压缩触发判定改用真实 input_tokens (spec mydocs/specs/2026-06-15-real-token-compaction-trigger-design.md)

**修改文件**:
- `src/agent_lg/compaction/policy.py`:`should_compact` 改为 `(*, last_input_tokens, transcript, threshold_tokens) -> bool`,token 优先 + chars/4 降级,边界从 `>` 改 `>=`
- `src/agent_lg/graphs/state.py`:`ReactState` 加 `last_input_tokens: Annotated[int, lambda _old, new: new]` 覆盖式 reducer;`initial_react_state` 默认 0
- `src/agent_lg/config/settings.py`:**删** `compact_trigger_chars` 字段 + `_check_compact_thresholds` validator;**加** `compact_buffer_tokens=20_000`(对齐 OpenCode) + `compact_threshold_tokens()` 方法
- `src/agent_lg/graphs/react.py`:`_make_call_llm` 从 `reply.usage_metadata.input_tokens` 提取并写回;`_route_compact` 签名 `trigger_chars=` → `threshold_tokens=`;两处 `add_conditional_edges` 用 `settings.compact_threshold_tokens()`
- `.env.example`:加 `COMPACT_BUFFER_TOKENS=20000` 注释段

**用户迁移**:
- `.env` 里的 `COMPACT_TRIGGER_CHARS=...` 现在被静默忽略(`Settings.model_config` 是 `extra="ignore"`),启动不会报错但参数失效
- 想调触发线: 设 `COMPACT_BUFFER_TOKENS`(默认 20_000) 或 `MODEL_CONTEXT_WINDOW` 覆写
- 触发线公式: `effective_context_window() - COMPACT_BUFFER_TOKENS`(tokens)
- 16K 小窗口模型 + 默认 20K buffer → 阈值为负 → 每轮触发(合理:小窗口本应频繁压缩)

**降级路径**: 首轮 LLM 调用前 / provider 不返 `usage_metadata` / 字段非法 → `last_input_tokens=0` → 用 `estimate_chars(transcript) // 4` 估算。方向 2 已收紧工具输出到 30K,降级误差可控。

**已知遗留**: 单 turn 内多轮 ToolResult 累积时,tools 出口 `_route_compact` 看到的 `last_input_tokens` 是上一次 call_llm 的旧值,会有"累积超线但本轮不触发"的小窗口期(下一次 call_llm 入口立刻触发)。方向 4 `tail_budget_tokens` 严格硬上限会从 tail 端兜底。

---

## 2026-06-15 — model_specs 注册表 + 工具输出限制收紧（compaction 重构方向 1+2）

落地 `mydocs/specs/2026-06-15-model-specs-and-tool-output-limits-design.md`，两条改动并到一个分支 `feat/model-specs-and-tool-limits`。

**方向 1：model_specs 注册表 + `effective_context_window`**

新建 `src/agent_lg/llm/model_specs.py`：`ModelSpec(model_id, context_window)` dataclass + `_SPECS` 注册表（gpt-4o-mini/gpt-4o=128K、gpt-4.1*=1M、claude-3-5-*=200K、claude-{sonnet,opus,haiku}-4=200K）+ `get_model_spec()` 最长前缀匹配。`Settings` 新增 `model_context_window: int|None`（`MODEL_CONTEXT_WINDOW`，pydantic `gt=0`）和 `effective_context_window()` 方法，优先级：`.env > registry > 128K + warning`，warning 用 `lru_cache(maxsize=None)` 进程级单次。`tests/conftest.py` autouse fixture 同步清空 `_emit_unknown_model_warning_once.cache`，避免跨测试 caplog 漏检。**本期没有调用方**——为方向 3（real-token 触发判定）预留 API。

**方向 2：工具输出限制收紧 + 显式分页**

- `read_file(path, offset=0, limit=1000)`：行级分页 + 40KB 字节硬上限。文件未读完追加 `[showing lines A-B of N total. Pass offset=K to continue]`；单行超限时返回 "line N too large to read" **不带** continue 提示（防 LLM 死循环）。删掉原 200KB 直接报错分支。
- `glob_search(pattern, base=".", max_results=100)`：默认 100 / 硬上限 1000，超出抛 `ToolError`。截断提示用 peek-next-iter 方式判断，**不会**在 match 数恰好 == max_results 时虚假报截断。文案统一英文：`Narrow the pattern or re-run with max_results={2N} (hard limit 1000)`。
- `run_shell`：stdout 上限 200KB → 30KB，截断提示英文 `[output truncated, X bytes more]\nHint: re-run the command piping through | head -100 or | tail -100, or narrow the filter (e.g. grep | sed)`。stderr 走 `subprocess.STDOUT` 合并，单一截断路径。

**涉及文件**：
- 新建：`src/agent_lg/llm/model_specs.py`、`tests/unit/llm/test_model_specs.py`
- 修改：`src/agent_lg/config/settings.py`、`tests/conftest.py`、`tests/unit/config/test_settings.py`
- 修改：`src/agent_lg/tools/{filesystem,shell}.py`、`tests/unit/tools/test_{filesystem,shell}.py`

**非目标**：不动 `compact_trigger_chars` / `compact_preserve_recent_chars`（方向 3）；不引入 input_tokens 触发；不动 `web_search` / `task_write` / `doc_search`。

**spec**：`mydocs/specs/2026-06-15-model-specs-and-tool-output-limits-design.md`

---

## 2026-06-15 — `StepFinish` → `TurnEnd` 改名（compaction 重构方向 0）

把 transcript Part `StepFinish` 重命名为 `TurnEnd`，type 字面量 `"step_finish"` → `"turn_end"`。语义零变化：仍是"整轮终止信号，每个 turn 至多一次"，写入位点（react `call_llm` 末尾、reflection force_finish、recursion limit 兜底、cancel 兜底）和 reason 字段值（`normal/interrupted/recursion_limit/cancelled`）原样保留。改名缘由：历史命名按 step 边界命名，但实际承担 turn 边界职责，与 `StepStart`（每 step 一次）语义错位。`StepStart` 不动。

**涉及文件**：
- `src/agent_lg/transcript/{parts.py,__init__.py,_internal.py,emit.py,transcript.py}`：核心类型名 + literal + Part union + export
- `src/agent_lg/graphs/{react.py,reflection/node.py}`、`src/agent_lg/runtime/{turn.py,checkpoint.py}`、`src/agent_lg/compaction/estimate.py`、`src/agent_lg/archive/reader.py`、`examples/inspect_session.py`：所有引用同步
- 14 个测试文件：类引用、字符串断言、测试函数名、注释表述全部跟改

**迁移指引**：旧归档不兼容（pydantic discriminated union 路由失败）。merge 后请清空本地归档目录：

```bash
rm -rf .agent-lg/archive/threads/*.jsonl
```

不写迁移工具、不引入归档 schema 版本号、不做双识别 reader。

**spec**：`mydocs/specs/2026-06-15-rename-stepfinish-to-turnend-design.md`

---

## 2026-06-12 — 递归续杯 + /recursion slash（feat/recursion-extension 分支）

把 ReAct 主循环从单字段 `react_recursion_limit` 改为四字段策略：`soft_limit + extension_grants + extension_size + hard_ceiling`；撞 soft_limit 自动续杯（黄面板，transcript 零写入），grants 用尽或 step+extension_size 超 hard_ceiling 红面板硬退（reason=grants_exhausted | hard_ceiling），走原补偿 Parts 路径。新增 `/recursion show|set|preset` slash，REPL 运行时态（`/clear` 不重置, REPL 重启回 `.env`）。Ctrl+C 优先级 > 续杯。

**涉及文件**：
- 新建 `src/agent_lg/runtime/recursion.py`（`RuntimeRecursionConfig` + `PRESETS`）
- `src/agent_lg/config/settings.py`：删 `react_recursion_limit`，加 `react_soft_limit / extension_grants / extension_size / hard_ceiling` 4 字段
- `src/agent_lg/runtime/turn.py`：`run_turn` 加 `recursion_config` 形参 + `while True` 续杯主循环
- `src/agent_lg/cli/render.py`：加黄面板 `_render_extension_granted`，红面板 title 区分 reason
- `src/agent_lg/cli/repl.py`：`Repl.recursion_config` 进程态
- `src/agent_lg/cli/oneshot.py`：从 settings 构 RuntimeRecursionConfig 透传
- `src/agent_lg/cli/slash.py`：新增 `/recursion` 命令
- `tests/`：`test_recursion.py` / `test_turn_extension.py` / `test_slash_recursion.py` / `test_recursion_e2e.py`
- `.env.example` / `docs/changelog.md`

**迁移指引**：老 `.env` 里 `REACT_RECURSION_LIMIT=N` 改成 `REACT_SOFT_LIMIT=N`（行为更宽容，默认会续 3 次×50 step，共 200 step；要回到老行为设 `REACT_EXTENSION_GRANTS=0`）。

**spec**：`mydocs/specs/2026-06-12-recursion-extension-design.md`

---

## 2026-06-08 — RAG / doc_search（feat/rag-doc-search，6 个 commit）

**新增**：本地 markdown 文档向量检索工具 `doc_search`，按需装配——配齐凭证 + 跑过
build 才出现在工具列表里，否则 LLM 看不到，避免调到一个会报错的工具。

**架构分层**：
- **`src/agent_lg/rag/`** 内核（settings / splitter / store / indexer / build CLI）
  - `RagSettings`：embedding 凭证独立于 `LLMSettings`（embedding 常走另一家 API），pydantic-settings 读 `.env`，必填 `RAG_EMBEDDING_BASE_URL` / `RAG_EMBEDDING_API_KEY`，可覆盖 `RAG_CHROMA_PATH` / `RAG_EMBEDDING_MODEL` / `RAG_CHUNK_SIZE` 等
  - `split_markdown`：`MarkdownHeaderTextSplitter` 按 header 一次切，超长 chunk 走 `RecursiveCharacterTextSplitter` 二次切（代码块边界优先）
  - `open_store`：Chroma + `OpenAIEmbeddings` 工厂，`fresh=True` 时 `clear_system_cache()` 释放 chromadb rust bindings 全局连接池后再 `rmtree`——否则新建同路径库会拿到"只读"状态的旧连接
  - `build_index`：三元组哈希 `chunk_id = sha256(source_uri + chunk_idx + content)`，Chroma `ids` 做事实来源做 diff（added / deleted / unchanged），单文件失败 warn 跳过不阻断
- **`src/agent_lg/tools/doc_search.py`**：同步 `def`，返回 markdown 字符串带 `[N]` 编号 + source_uri 引用，方便 LLM 直接拼答
- **`src/agent_lg/tools/registry.py::RagSource`**：两道门探测——`RagSettings()` 能实例化 + `chroma_path.exists()`，任一不满足返回 `[]`，**不污染工具列表**

**两条 build 路径**：
- 外部 CLI：`uv run python -m agent_lg.rag.build --source <dir>... [--rebuild]`
- REPL 内 slash：`/rag-build <source>... [--rebuild]`，`asyncio.to_thread(build_index, ...)` 不堵事件循环；失败用 `console.print_exception()` 直接打 traceback，不吞——proxy / 凭证类问题靠它排查

**关键修法**（commit `8138bd2`，端到端测试时遇到的两个真问题）：
1. **LiteLLM proxy 兼容**：`OpenAIEmbeddings` 加 `model_kwargs={"encoding_format": "float"}` + `check_embedding_ctx_length=False`。OpenAI SDK 默认请求 `encoding_format=base64`，LiteLLM proxy 后端不识别这种响应格式，所有 `embed_documents` 一律 `PROXY_READ_ERROR for openai provider`；改成 float 输出 + 关掉 token-level 二次切片，请求体最干净。
2. **`RagSource._enabled()` 删冗余 env 检查**：之前另起 `os.environ.get("RAG_EMBEDDING_API_KEY")` 一道门，把 `.env` 里写了 key 但没 `export` 的合法用户挡在外面。`RagSettings` 通过 pydantic-settings 自己读 `.env`，那是事实来源；env 检查只能监到 shell export 一种路径，是窄化的。删它，由 `RagSettings()` 实例化代为兜底凭证检查。

**涉及 commits**（feat/rag-doc-search 分支，时间序）：
1. `586de14` 内核——RagSettings + splitter + store + indexer（9 文件，628 行；含单测覆盖 chunk_id 稳定性、diff 集合、单文件失败不阻断、`embed_with_section` 开关）
2. `2a58e47` build CLI + 集成测试（真 Chroma + fake embedding 走 hash 投影，验 build → search 正常路径、增量更新、rebuild 清空）
3. `f9dd1f6` `doc_search` 工具 + `RagSource` 装配（含单测：no chroma、no env、settings init 失败，三种 disabled 路径都返回 `[]`）
4. `674d2a0` 依赖声明（langchain-chroma + langchain-text-splitters）+ `.env.example` RAG 段
5. `8138bd2` LiteLLM proxy 兼容 + RagSource 凭证走 .env（端到端发现的问题修复）
6. `0830f9d` `/rag-build` slash 命令在 REPL 内重建索引（不走图）

**手测验收**：`/rag-build mydocs/specs` 在 REPL 内首次 `+1885 新增`，二次 `=1885 未变`（增量正确）；REPL 启动 banner `loaded 7 tools from 2 sources` 含 `doc_search`；`doc_search("RagSource 探测什么")` 返回相关 chunk，markdown 带 `[1] [2]` 编号。

**设计文档**：`mydocs/specs/2026-06-08-rag-doc-search-design.md` / `mydocs/plans/2026-06-08-rag-doc-search-plan.md`（本地不追踪）

---

## 2026-06-05 — ToolRegistry + wrap_tools（feat/tool-registry-and-wrap，6 个 commit）

**两层抽象**：
- **B 层（来源管理）`ToolRegistry`**：聚合多个 `ToolSource.load()`，单 source 失败 → warning 跳过，**不影响其他 source**。内置工具是 fallback 安全网（"agent 部分能用 > 启动崩"）。**不单例**——CLI 在 `main()` 里显式构造，配合"工具集合按 workspace 切"的扩展点。
- **A 层（运行时纪律）`wrap_tools`**：每个工具入口 `current_token().raise_if_cancelled()` + `asyncio.wait_for(tool, timeout)` 包一层。给同步实现的工具（`read_file` / `write_file` / `glob_search` / `task_write`）留**最后的取消窗口**——这类工具没有 `await` 边界，asyncio `CancelledError` 注入对它们无效。Timeout 触发 → `ToolError("Tool 'X' timed out after Ts")`；`CancelledError` 不拦截（上层 `run_turn` cancel 补偿依赖它原样传播）。

**关键模块**：
- `src/agent_lg/tools/registry.py`：`ToolSource` Protocol（`name: str` + `async load() -> list[BaseTool]`），`ToolRegistry`（`register` / `list_tools` / `__len__`），`BuiltinSource`（包 `BUILTIN_TOOLS` 静态 list）
- `src/agent_lg/tools/wrap.py`：`wrap_tool(tool, *, timeout)` 用 `StructuredTool.from_function(coroutine=_runner)` 重建工具，schema/name/description 透传给 LLM；`wrap_tools(tools, *, timeout)` 批量
- `src/agent_lg/tools/assembly.py`：`assemble_tools(timeout) -> tuple[list[BaseTool], ToolRegistry]`，oneshot + repl 共享装配，banner 输出留给各 CLI（visibility 偏好不同）
- `src/agent_lg/config/settings.py`：新增 `tool_timeout_default_sec=30` + `tool_timeout_max_sec=300`（预埋未来 LLM 申请长 timeout 的硬上限；当前所有工具 schema 不暴露 timeout 字段，LLM 不感知）

**修复 wrapper 嵌套引发的 render bug**（commit `aedf46b`）：
`wrap_tool` 用 `StructuredTool.from_function(coroutine=_runner)` 重建工具后，`ToolNode` 在 graph 里跑会先 emit 外层 wrapper 的 `on_tool_end`（output 是 `_runner` 函数 return 的 raw `str`），再 emit 内层 ToolMessage 那次。dispatcher 对每次 `on_tool_end` 都走 `_render_tool`，首次拿到裸 str 时 `msg.content` 抛 `'str' object has no attribute 'content'`——之前没 wrap 时 `ToolNode` 直接 emit ToolMessage，只一次，藏住了。修法：dispatcher 在 `on_tool_end` 检查 `isinstance(output, ToolMessage)`，非 ToolMessage 跳过——治本不治标，对未来任何套娃 wrapper 都健壮。

**涉及 commits**（feat/tool-registry-and-wrap 分支，时间序）：
1. `de9bb71` ToolRegistry 骨架 + ToolSource Protocol + BuiltinSource（76 + 64 行，单元 11 case）
2. `ab71378` wrap_tools 兜底 token 检查 + timeout（61 + 92 行，含 13 case 含同步工具 timeout / cancel 路径）
3. `8b4eecd` oneshot + repl 装配走 ToolRegistry + wrap_tools（启动 banner "loaded N tools from M sources"）
4. `36c6172` 抽 `assemble_tools` 共享装配 + `ToolRegistry.__len__`（review 反馈：消除 oneshot/repl 装配重复 + 不让 CLI 戳 `_sources` 私有属性）
5. `0aaa1b0` 同步工具 cancel 后 500ms 内退出的活体验证（`read_file` 是同步 `Path.read_text()`，没有 await 边界，必须有活的证据证明 wrap 入口的 token 检查能让它提前退出——这是整次设计的命题作文）
6. `aedf46b` `on_tool_end` 跳过非 ToolMessage 输出，修 wrap_tools 嵌套触发的 AttributeError

**设计文档**：`mydocs/specs/2026-06-05-tool-registry-and-wrap-design.md` / `mydocs/plans/2026-06-05-tool-registry-and-wrap.md`（本地不追踪）

---

## 2026-06-04 — Transcript JSONL 归档（feat/archive-jsonl）

新增 `src/agent_lg/archive/` 模块：把 `state["transcript"]` 持久化到本地
JSONL（每 thread 一文件 + sessions.json 索引）。**只读旁路视图**，不参与
agent 状态主路径——失败仅 warn，不影响 agent 流。

落地点 `runtime/turn.py`：节点 `on_chain_end` 触发（白名单
`call_llm` / `tools` / `reflect` / `compact` / 顶层 `LangGraph`）→ 调
`ArchiveWriter.append_diff(transcript)`，writer 内部 `_last_id` 水位做幂等
差量追加。GraphRecursionError 补偿写回 state 后也归档一次。

存储路径：`<cwd>/.agent-lg/archive/{sessions.json, threads/<thread_id>.jsonl}`
（dev 默认；可由 `AGENT_LG_ARCHIVE_DIR` 覆盖；`AGENT_LG_ARCHIVE_ENABLED=false`
关闭）。`tests/conftest.py` autouse fixture 默认关，避免测试污染文件系统。

配套 `examples/inspect_session.py`：无参列出全部 thread；带 thread_id 用
Rich 渲染该 thread 的 Part 流。

**涉及文件**：
- `src/agent_lg/archive/{__init__,paths,index,writer,reader}.py`（新）
- `src/agent_lg/config/settings.py`（+2 字段 `archive_enabled` / `archive_dir`）
- `src/agent_lg/runtime/turn.py`（接入 writer + 节点白名单）
- `tests/unit/archive/`（新，25 cases）
- `tests/integration/runtime/test_turn_archive.py`（新，4 cases）
- `tests/conftest.py` / `.gitignore` / `examples/inspect_session.py`
- `mydocs/specs/2026-06-03-archive-jsonl-design.md` / `mydocs/plans/2026-06-03-archive-jsonl-plan.md`

## 2026-06-03 — LLM 层重构 Step 4：provider 注册表（feat/llm-layer-refactor-step4）

**BREAKING**：删除 `LLM_PROVIDER` 字段；新增 `LLM_API_PROVIDER` / `LLM_MODEL_PROVIDER`。
老 .env 必须改：
- 直连 anthropic：`LLM_API_PROVIDER=anthropic`（model_provider 留空）
- 走 litellm 网关（之前的默认场景）：`LLM_API_PROVIDER=litellm` + `LLM_MODEL_PROVIDER=anthropic` + `LLM_BASE_URL=...`

新增 `src/agent_lg/llm/providers.py` 注册表模块：每个 provider key 对应
`{chat_class_path, needs_base_url, client_protocol}` 三字段元数据。当前注册三个
key（anthropic / openai / litellm）。加新 provider（如 deepseek / moonshot）只需
加一行 + 同步 settings 的 Literal 类型。

`factory.py` 重写为按注册表查类 + 延迟 import（`langchain-anthropic` 仅在
api_provider=anthropic 时才被加载）。新增 `resolve_client_protocol(settings)`
helper 替代旧 `cfg.llm_provider`，支持"直连场景注册表写死 client_protocol /
litellm 场景由用户填 LLM_MODEL_PROVIDER"两条路径。

**实施方式**：在新分支 `feat/llm-layer-refactor-step4` 上从 `acc6749`（PR2 收尾）
单 commit 落地。Step 3 的五个 commit（`cfbdb19` / `c7fe075` / `289f522` / `fde50c4`
/ `132820f`）作为历史归档保留在 `feat/llm-layer-refactor` 分支上。原因：Step 3
五个 commit 里夹了字段改名 / 回退 / bug 修，最终代码完全不同（注册表方案），
新分支干净从头来更清晰；老分支留痕方便回溯设计演进。

**涉及文件**：
- `src/agent_lg/llm/{providers.py(新),factory.py}`
- `src/agent_lg/config/settings.py`
- `src/agent_lg/graphs/react.py`、`src/agent_lg/cli/repl.py`（调用方）
- `tests/unit/llm/{test_providers.py(新),test_factory.py,test_client.py}`
- `tests/unit/config/test_settings.py`
- `tests/unit/graphs/test_compact_node.py`、`tests/conftest.py`
- `.env.example`、`docs/{changelog,project-structure}.md`

## 2026-06-01 — Compact 上下文压缩（feat/compact-context）

**新增**：长对话自动/手动压缩，避免撞 LLM 上下文窗口。

- 新增 `Compaction` Part 类型（只存 `tail_start_id` 指针）+ `AssistantText.metadata`
- 新增 `transcript.filter_compacted` 投影前过滤函数（独立、不读其他 Part 类型内容）
- 新增 `compaction/` 模块：`estimate_chars`、`should_compact`、`pick_split_point`、`compact_transcript`
- LangGraph 拓扑：`START → route_compact → {compact, call_llm}`
- REPL：`/compact` 斜杠命令手动触发；`Repl._run_compact_now()` 直接调 runner 不走图
- 渲染：新增 compact start/end 事件面板（成功显示字数变化，失败显示错误）
- 配置：`compact_enabled=true`、`compact_trigger_chars=60000`、`compact_preserve_recent_chars=32000`、`compact_summary_max_chars=4000`

**关键设计**：压缩**只追加**两条 Part（summary AssistantText + Compaction 锚点），从不修改/删除历史。投影链路从两步变三步（`filter_compacted → parts_to_messages → ensure_protocol_legal`），新增 Part 类型不需要改压缩链路。

**涉及文件**：`src/agent_lg/transcript/{parts,derive,__init__}.py`、`src/agent_lg/runtime/checkpoint.py`、`src/agent_lg/compaction/*`、`src/agent_lg/graphs/{state,react}.py`、`src/agent_lg/cli/{render,slash,repl}.py`、`src/agent_lg/config/settings.py`，及对应单测/集成测试。

---

## 2026-06-01 — 消息流分层 + Part 化（feat/transcript-layering，15 个 commit）

**根治"到处打补丁"问题**：之前 `state["messages"]` 同时承担 Anthropic 协议层 / LangGraph 节点 IPC / 用户可见日志三种角色，三者不变量打架——任何中断（GraphRecursionError、Ctrl+C、未捕获工具异常）都会留下违反协议契约 1 的尾巴（孤儿 `tool_calls`），靠 hotfix B 的 `normalize_for_anthropic` 在调 LLM 入口合成 fake ToolMessage 占位。每加一个新中断路径都得记得过 normalizer，长期看是补丁堆。

**新架构**：消息流分两层（参考 opencode SessionLegacy / ModelMessage 双体系）——
- **transcript 层**（事实记录）：`list[Part]`，append-only，6 种 Part 类型（`UserText` / `AssistantText` / `ToolCall` / `ToolResult` / `StepStart` / `StepFinish`），每个 Part `frozen=True` + 默认 `id=uuid4()` + tz-aware datetime。runtime 只动 transcript，节点写回也只走 transcript。
- **protocol view**（派生视图）：`derive_for_llm(transcript) -> list[BaseMessage]`，单向投影，内部链式跑 `parts_to_messages → ensure_protocol_legal`（孤儿 tool_calls 修补 + user-side 终止）。所有"协议层归一"自然内置在 derive 里。tools 节点用 `parts_to_messages` 裸投影（不能用 derive_for_llm，否则会把当前要执行的 ToolCall 误判成孤儿）。

**关键模块**：
- **`src/agent_lg/transcript/`**（新建）：`parts.py` 定义 6 种 Part；`derive.py` 实现 `parts_to_messages` + `ensure_protocol_legal` + `derive_for_llm` + `derive_for_reflect`；`emit.py` 反向 `messages_to_parts`（cancel 兜底用）；`inspect.py` 提供 `find_orphan_tool_calls` / `_transcript_tail_is_final_answer` 等查询 helper。
- **`src/agent_lg/graphs/state.py`**：`ReactState` 加 `transcript: Annotated[list[Part], operator.add]`，**删除 `messages` 字段**（Step 8.3）。`initial_react_state` 现在只返 `{transcript, reflection_count, reflection_events, prune_events}`。
- **`src/agent_lg/graphs/react.py`**：`call_llm` 入口 `derive_for_llm(state["transcript"])`、写回只 `{"transcript": ...}`；tools 节点 `tool_node.ainvoke({"messages": parts_to_messages(state["transcript"])})`、把返回的 ToolMessage 翻成 `ToolResult` Part 写回 transcript；`route_after_agent` 扫描 transcript 倒序找最近的 `AssistantText`/`ToolCall` 决定路由（跳过 StepStart/StepFinish）。
- **`src/agent_lg/graphs/reflection/{node,policy}.py`**：`reflect_node` 用 `derive_for_reflect`；force_finish 写 `[AssistantText, StepFinish(reason="normal")]`；policy 的 turn-aggregator 与 router 全部读 `transcript`，工具调用签名走 `_tool_call_signature(tc: ToolCall)` 配 `sort_keys=True`。
- **`src/agent_lg/runtime/turn.py`**：`GraphRecursionError` 捕获后 `find_orphan_tool_calls` 找出孤儿，给每个补一条 `status="error"` 的 `ToolResult`、再追 `AssistantText(friendly_text)` + `StepFinish(reason="recursion_limit")`，整批走 `aupdate_state` 写回 transcript（仅有 thread_id 时；oneshot 模式只 yield 合成事件）。合成事件 `on_recursion_limit` 的 `data` 现在是 `{"content": str}`（Option B），与 transcript 里的 `AssistantText.content` 共用同一份字面量（抽到 `_recursion_limit_text(limit)` 函数）。
- **`src/agent_lg/cli/repl.py`**：`_cancel_current_turn` 通过 `find_orphan_tool_calls` 在 transcript 上找未配对 ToolCall，给每个写 `ToolResult(content="[CANCELLED] User pressed Ctrl+C. This tool call was not executed.", status="error")`，`aupdate_state` 写回——LLM 下一轮看得见"上次任务被用户取消"，行为可解释、不崩协议。
- **`src/agent_lg/cli/render.py`**：`_render_recursion_limit` 改读 `event.data.content`；其余渲染路径（answer / tool_call / tool_result / task_write live / reflection / prune）全部不动。
- **删除**：`src/agent_lg/graphs/_messages.py` + `tests/unit/graphs/test_messages.py`（`normalize_for_anthropic` 的 16 个 case 已搬到 `tests/unit/transcript/test_derive.py` B 段，以 `ensure_protocol_legal` 形式覆盖）。

**测试**：`tests/unit/transcript/`（新建，63 case） + 各下游单测/集成的 fixture 全量从 `messages` 迁到 `transcript`。最终 `uv run pytest tests/unit tests/integration -q` 326 passed，ruff 0 警告。

**涉及 commits**（feat/transcript-layering 分支，时间序）：
1. `ef7a77f` Step 1 — Part 类型 + inspect helper
2. `aad2458` Step 2 — `derive_for_llm` 含 `ensure_protocol_legal`
3. `d9ead9d` Step 3 — state 加 transcript 字段（与 messages 并存）
4. `a263397` Step 4a — call_llm 双写 transcript
5. `d9709f6` Step 4b — tools 节点双写 ToolResult Parts
6. `bd5fdff` Step 4c — runtime 入口 transcript 透传断言（test only）
7. `4655c2d` Step 4d — runtime GraphRecursionError 双写补偿 Parts
8. `d5f6a5d` Step 5 — call_llm 切到 derive_for_llm（read 路径切换）
9. `1d9603f` Step 6 — reflect 切到 derive_for_reflect
10. `2007a4c` Step 7 — tools 节点改读 transcript（用 parts_to_messages 裸投影）
11. `3297f5e` Step 8.1 — policy + router 切 transcript
12. `e079c87` Step 8.2 — REPL synthetic interrupt 切 transcript
13. `4c70bf6` Step 8.3+8.4 — 删 state.messages 字段 + 全量 fixture 迁移 + on_recursion_limit Option B
14. `f83a751` Step 8.3 follow-up — 收紧 render test 断言（content 真出现在 panel 里）+ 修 turn.py 过期 docstring
15. `7e49110` Step 8.5 — 删 `_messages.py` + `test_messages.py` + 文档残留扫除

**手测验证**：长会话（>50 步）正常进 LLM 不漏 user-terminal；REACT_RECURSION_LIMIT=10 触发后红色 ⚠️ panel + 下一轮提问不再 400；Ctrl+C 取消后 transcript 里能看到 `[CANCELLED]` 占位、LLM 下一轮看得见。

**设计文档**：`mydocs/specs/2026-05-31-message-stream-layering-design.md`、`mydocs/plans/2026-05-31-message-stream-layering.md`（本地不追踪）

---

## 2026-05-31 — Phase 2A 收尾包：prune-context 上下文裁剪 + 两个 hotfix

**主线（prune-context，13 个 commit）**：给 `_make_call_llm` 加上下文裁剪环节，避免长会话把 token 喂爆 LLM。每次进 LLM 前对 `state["messages"]` 做临时拷贝裁剪（不写回 state），保留最近 N 轮完整对话 + 早期 ToolMessage 截断到 K 字节；`task_write` 工具调用受白名单保护不截断。整个特性可由设置 `prune_keep_turns` / `prune_tool_output_max_chars` / `prune_protected_tools` 三项配置；裁剪事件落 `state["prune_events"]`，`/debug` 模式下 PanelRenderer 渲染分组面板。

- **context 模块**（`src/agent_lg/context/prune.py` 新建）：`PruneStats`（pydantic frozen BaseModel）+ `prune_for_llm(messages, *, keep_turns, tool_output_max_chars, protected_tools)` 纯函数。turn 边界以 HumanMessage 为锚——保留最后 N 个 HumanMessage 起算的"近端"完整不动；早期 ToolMessage（不在保护表里的）content 截断到 `tool_output_max_chars` + 末尾追加 `[...truncated K chars]`；保护表里的工具调用一字不改。同时返 PruneStats（原始消息数 / 截断条数 / 节省字符数 / 完整保留轮数 / 命中保护工具）。
- **settings**（`src/agent_lg/config/settings.py`）：新增 4 个字段 —— `react_recursion_limit: int = 50`（之前裸用 LangGraph 默认 25）、`prune_keep_turns: int = 2`、`prune_tool_output_max_chars: int = 2000`、`prune_protected_tools: list[str] = ["task_write"]`。
- **state**（`src/agent_lg/graphs/state.py`）：`ReactState` 加 `prune_events: Annotated[list[PruneStats], operator.add]`，让多轮裁剪事件在一个 thread 里累积。
- **react.py 接线**（`src/agent_lg/graphs/react.py`）：`_make_call_llm` 入口先调 `prune_for_llm`，stats.changed 时 return 的 update dict 带 `prune_events: [stats]`；裁剪后再过 `normalize_for_anthropic`（见 hotfix B）。`build_react_graph` 从 settings 读 3 个 prune 参数透传给工厂。
- **runtime 注入 recursion_limit**（`src/agent_lg/runtime/turn.py`）：`run_turn` 把 `app.astream_events` 的 config 加 `recursion_limit: settings.react_recursion_limit`，并 try/except 捕 `langgraph.errors.GraphRecursionError`，转成合成 `on_recursion_limit` 事件 yield 给上层（带兜底 AIMessage 写入 state）。
- **render**（`src/agent_lg/cli/render.py`）：`/debug` 模式下，`prune_events` 渲染成 `📦 上下文裁剪` 分组面板（节省字符数 / 截断条数 / 命中工具）；`on_recursion_limit` 渲染成 `⚠️ 已中止` 红边 Panel（详见 hotfix）。
- **policy 砍 _near_recursion_limit**（`src/agent_lg/graphs/reflection/policy.py`）：原本 step ≥ HARD_LIMIT-5 触发 reflect 的规则与 prune 重复了——prune 已经能让长 history 不撑爆 LLM，reflect 在临近 limit 时即使判 force_finish 也会再走一轮 call_llm 导致 RecursionError。删规则、删对应 policy 测试，保留另两条。

**Hotfix（同期发现的两个 bug）**：

1. **render 漏 on_recursion_limit + PruneStats msgpack 警告**（commit `748d37d`）：
   - render `_dispatch` 没处理 runtime 合成的 `on_recursion_limit` 事件，用户触发 RecursionError 后看到的是空白退出而非红色 ⚠️ panel；新增 `_render_recursion_limit` 走红边 Panel + Markdown 渲染兜底 content。
   - `PruneStats` 从 dataclass 改 pydantic BaseModel 后仍报"Deserializing unregistered type"——LangGraph 1.2 起 checkpointer 默认 permissive 模式下 `JsonPlusSerializer.with_msgpack_allowlist()` 是 no-op；改成 REPL 启动时显式构造 `JsonPlusSerializer(allowed_msgpack_modules=(PruneStats,))` 注入 `InMemorySaver(serde=...)`，警告消除。

2. **孤儿 tool_calls 修复 normalizer**（commit `8c82f48`）：
   - `GraphRecursionError` 等中断会留下 `AIMessage(tool_calls=[...])` 后面没对应 `ToolMessage` 的"残缺尾巴"，下一轮调 LLM 时 Anthropic 协议直接 400 `tool_use ids were found without tool_result blocks`。这是 state["messages"] 同时承担"协议层 / 节点 IPC / 用户日志"三种角色的固有冲突——任何中断都会留下违反契约 1（每个 tool_call 必须配对 ToolMessage）的形态。
   - 修法：所有调 LLM 的入口（`call_llm` / `reflect_node`）先过新的 `normalize_for_anthropic`，链式跑 `repair_orphan_tool_calls + ensure_user_terminal`。给每个孤儿 tool_call 合成一条 `status="error"` 的 fake ToolMessage 占位，content 标明"工具调用未执行：本轮被中止"，name 用原 tool_call.name 让 LLM 看清是哪个工具断了。
   - 幂等：`_has_orphan_tool_calls` 预扫 + `ensure_user_terminal` 末尾合法时 `return msgs`，合法 messages 直接返回原对象不做无效拷贝。
   - **这是 hotfix 不是根治**——根治方案见下面 todo "下一步：消息流分层 + Part 化"，参考 opencode SessionLegacy/ModelMessage 双体系。

**测试**：`tests/unit/context/test_prune.py` 新增 prune_for_llm 的 13 个 case；`tests/unit/graphs/test_messages.py` 新增 normalize_for_anthropic + repair_orphan_tool_calls 的 16 个 case；`tests/unit/cli/test_render.py` 加 `on_recursion_limit` 红 Panel 渲染 + missing message 兜底 2 个 case；`tests/integration/test_prune_multi_turn.py` 起多轮裁剪集成测试。最终 `uv run pytest tests/unit tests/integration -q` 235 passed，ruff 0 警告。

**涉及 commits**（feat/prune-context 分支，按时间从早到晚）：`9071212` scaffold → `63e217a` 失败测试 → `bdfc8fe` 实现 → `073ef75` review 清理 → `b54b732` settings 4 项 → `f8a092d` state prune_events → `7ded6b7` 失败的 wiring 测试 → `6227ba1` 接线 → `ccd33ec` 砍 _near_recursion_limit → `82dd658` runtime recursion_limit + GraphRecursionError → `dc22652` 多轮 prune 集成测试 → `f517214` /debug 渲染 → `a6b15b0` ruff F401 清理 → `748d37d` hotfix render + msgpack → `8c82f48` hotfix orphan tool_calls。

**手测验证**（用户）：长任务正常裁剪不爆 token；REACT_RECURSION_LIMIT=10 触发 GraphRecursionError 后看到红色 ⚠️ panel + 下一轮提问不再 400；`/debug` 模式下能看到 `📦 上下文裁剪` 面板；msgpack 警告消失。

**设计文档**：`mydocs/specs/2026-05-31-prune-context-design.md`、`mydocs/plans/2026-05-31-prune-context-plan.md`（本地不追踪）

---

## 2026-05-31 — reflection 最小修复：schema 收窄 + policy 精简 + call_llm 入口断言

**背景**：之前手测出"主 agent 给完 final answer 后 reflect 把 critique 当用户输入开演下一轮"症状（symptom B），加上更早的 `OutputParserException: Unknown tool type: 'task_write'` / `NoneType.judgment` 解析崩溃（A1/A2，已在 `1f79821` 通过 include_raw 兜底治标）。最小修复方案治本：把 reflect 的角色从"mid-loop 干预者"收敛成"final-time 复审者"，删除 mid-stream SystemMessage/HumanMessage 写入路径。

**变更内容**：

- **schema 收窄**（`src/agent_lg/graphs/reflection/schema.py`）：`ReflectionVerdict.suggested_action` 从 `Literal["continue", "inject_hint", "force_finish"]` 收窄成 `Literal["continue", "force_finish"]`。旧 LLM 万一仍输出 inject_hint 被 pydantic 拦在解析层，include_raw 兜底降级成 continue。`hint_message` docstring 改为只服务 force_finish。
- **policy 精简**（`src/agent_lg/graphs/reflection/policy.py`）：删除 `_finishing_after_recent_failures` / `_finishing_with_unfinished_tasks` 两条规则；保留 3 条核心（consecutive_tool_failures / repeated_tool_args / near_recursion_limit）。补"触发时机说明"段，澄清 policy 在图拓扑上是 final-time reviewer 触发器（mid-loop AIMessage(tool_calls) 会被 route_after_agent 抢先送去 tools，policy 拿不到判断权）。
- **node 简化**（`src/agent_lg/graphs/reflection/node.py`）：删 `inject_hint` 分支与 SystemMessage 导入；只剩 continue（不动 messages）/ force_finish（写 `source=reflection-finish` AIMessage）两条出口。Layer 2 include_raw 兜底（`1f79821`）保留。
- **react.py 加固**（`src/agent_lg/graphs/react.py`）：
  - `route_after_reflect` 改成无条件 → END。设计要义：reflect 是 final-time 复审者，continue 放行 final / force_finish 覆盖 final，无论哪种 verdict 都不该回 call_llm 让 LLM 重写答案——回 call_llm 的边正是 mid-stream 协议污染源（`ensure_user_terminal` 见末尾 AIMessage 会追加伪 HumanMessage）
  - 抽 `_make_call_llm` 工厂便于单测（之前是 build 内部 closure）
  - call_llm 入口断言：末尾是无 tool_calls 的 AIMessage 时直接 `RuntimeError`，防御未来谁加新规则又把 final 形态喂回 call_llm 时立刻爆炸而非静默演下去

**测试**：

- `tests/unit/graphs/reflection/test_schema.py` 新增 2 条钉死 schema 收窄行为
- `tests/unit/graphs/reflection/test_policy.py` 新增 2 条 `test_finishing_*_does_not_trigger` 钉死规则已删
- `tests/unit/graphs/reflection/test_node.py` 删 inject_hint 分支测试，Layer 2 兜底测试改用新 schema
- `tests/unit/graphs/test_react.py` 重写 3 条 reflection-flow 测试（boom→tool(err) 失败堆积触发 final-time reflect → continue/force_finish → END）；新增 4 条 `test_call_llm_*_terminal` 钉死 call_llm 入口的合法/非法终端形态

**涉及 commits**：`9df9125` schema+node 删 inject_hint；`40b8e68` policy 砍 finishing_*；`4f6b36f` react.py 入口断言 + route_after_reflect → END

**设计文档**：`mydocs/specs/2026-05-31-reflection-minimal-fix-design.md`、`mydocs/plans/2026-05-31-reflection-minimal-fix-plan.md`、`mydocs/problems/2026-05-31-reflection-node-fragility.md`（状态更新到已修）

**验证**：`uv run pytest tests/unit -v` 206 passed。

---

## 2026-05-31 — Phase 1.5 收尾包：Rich 信息密度收敛 + InputSource Protocol

**Rich 信息密度收敛**：
- task_write 工具结果改用 `rich.live.Live` 原地刷新，同 turn 多次调 task_write 复用同一面板（`transient=False` 保留最终态，与之前的 ANSI 折叠"消失"行为不同）
- tool_call panel 内容从多行 JSON 改成按工具名查表的单行摘要：read_file/write_file/run_shell/web_search/glob_search/task_write 各自定制关键字段；未知工具走 fallback（args 首键截断）。表落 `cli/render.py` 入口层，核心层零污染
- thinking panel 默认折叠成单行 `💭 思考 (N 字)`，`debug=True` 出原 panel
- answer panel 用 `rich.markdown.Markdown` 渲染，自动出代码块语法高亮
- `_dispatch` 返回类型从 `list[Panel]` 放宽到 `list[ConsoleRenderable]`（thinking 折叠后是 `Text` 而非 `Panel`）

**InputSource Protocol（级别 2）**：
- 新增 `agent_lg.cli.input_source.InputSource` Protocol：`read_line()` + `cancel_event` + `close()`
- 新增 `agent_lg.cli.stdin_source.StdinInputSource`，搬迁 `_install_sigint_guard*` 系列从 `repl.py` 过来；签名改为 `(loop, cancel_event, has_current_turn)` —— SIGINT handler 不再直接调 callable，改为 `cancel_event.set()`，REPL 主循环 `asyncio.wait` 监听后调 `_request_cancel`
- `Repl.__init__` 加 `source: InputSource` 必填参数；删除 `_session` / `_read_line` / sigint guard 内联代码（~80 行）；主循环改 `asyncio.wait([turn_task, cancel_waiter], FIRST_COMPLETED)` 双等待
- REPL 主循环负责每轮开始前 `source.cancel_event.clear()`（前端只 set 不 clear）
- `run_repl` 工厂用 closure + `repl_holder` 字典解决 forward reference（StdinInputSource 构造时要 has_current_turn callable，但 has_current_turn 要读 repl 字段）

**`/debug` 热切**：
- `slash.py` dispatch 签名从 `cmd(repl)` 改为 `cmd(repl, args)`，现有 3 个命令加形参不读
- 新增 `/debug [on|off]` 命令，无参数时 toggle；用 `hasattr(repl.renderer, "debug")` 防御非 PanelRenderer 实现

**测试**：
- 新增 `tests/unit/cli/test_input_source.py`、`tests/unit/cli/test_stdin_source.py`
- `tests/unit/cli/test_repl.py` 改：`scripted_input` fixture 改返 fake `InputSource` 实例（不再 patch `PromptSession.prompt_async`）；`_make_repl` 加 `source` 参数；4 个 sigint 相关测试搬到 test_stdin_source.py；新增 cancel_event 触发链测试 2 个
- `tests/unit/cli/test_render.py`：重写 5 个 finalize/task_write 测试（去 ANSI 折叠断言，改 Live 句柄断言）；新增 7 个测试覆盖 Live 行为、thinking 折叠、tool_call 单行化、answer Markdown、fallback
- `tests/unit/cli/test_slash.py`：dispatch 签名变更适配；新增 6 个 `/debug` 测试

**涉及文件**：
- 新增：`src/agent_lg/cli/input_source.py`、`src/agent_lg/cli/stdin_source.py`、`tests/unit/cli/test_input_source.py`、`tests/unit/cli/test_stdin_source.py`
- 修改：`src/agent_lg/cli/repl.py`、`src/agent_lg/cli/render.py`、`src/agent_lg/cli/slash.py`、`tests/unit/cli/test_repl.py`、`tests/unit/cli/test_render.py`、`tests/unit/cli/test_slash.py`

**手测发现的修复**（同期追加）：
- `_render_task_write` 字段名错误：spec 写的是 `todos`，实际 schema 是 `tasks`，导致 task_write 工具调用摘要永远显示"0 项"。改 `args.get("todos", [])` → `args.get("tasks", [])`，加 2 个测试覆盖正常计数与空数组边界
- thinking 折叠阈值兜底：模型偶尔不听 prompt、把代码块/最终答案塞进工具循环 content，非 debug 模式下原本会被折叠成单行用户完全看不到。新增 `THINKING_FOLD_MAX_CHARS = 300` 类常量，超长时即使非 debug 也展开成 Panel，加 2 个边界测试
- ReAct prompt 两轮迭代：先加"工具循环里 content 不写代码块"约束，再补"最终答案必须完整且独立、汇总表 ≠ 用户要的代码、清单全 completed ≠ 任务完成"。三处规范呼应（调用规范 / 回答规范 / 任务节奏第 4 步），手测验证 4 段语言 hello world 任务能正常输出完整产物
- `_format_tool_call_summary` 异常收窄：`except Exception` 改为 `except (KeyError, TypeError, AttributeError)`，只兜 args 形状不对的常见情况，不再吞渲染器自身 bug
- `render()` 异常路径兜 Live：用 `except BaseException + raise` 而非 `try/finally`——只在异常路径 stop Live 并清 handle，正常路径仍由 `finalize()` 收尾。新增 1 个测试 `test_render_exception_path_stops_live_and_clears_handle` 钉死兜底语义

**已知遗留**（归档进 `mydocs/problems/2026-05-31-reflection-node-fragility.md`，不在本期修）：
- reflection 节点稳健性 bug：`bind_tools(ReflectionVerdict)` 后，message history 里残留的 task_write 等历史 tool_call 会被 LLM 模仿输出，触发 `OutputParserException: Unknown tool type: 'task_write'`；同源 bug 还有 `AttributeError: 'NoneType' object has no attribute 'judgment'`。是 Phase 2A 早期就有的，与本期更新正交，单独修

**Phase 1.5 至此整段关闭，进 Phase 2A reflection 准备阶段。**

## 2026-05-31 — Phase 1.5: 取消机制基础（CancellationToken）

加显式 `CancellationToken` 抽象，作为 Phase 2B Subagent 与未来 Web/TUI 前端的取消机制基础。这一步**不改变任何现有用户行为**：现有 SIGINT → task.cancel → `[CANCELLED]` ToolMessage 路径完整保留；新机制把"cancel 要做的事"集中到 `Repl._request_cancel`，由它同时 cancel token + task。

- 新增 `agent_lg.runtime.cancellation`：`CancellationToken`（薄包装 `asyncio.Event`，cancel 不可逆）+ `_SentinelToken` 兜底（永不 cancel 的 dummy） + `_current_token` ContextVar + `current_token()` 函数 + `_set_current_token` 内部 setter。
- `agent_lg.runtime` 包级 re-export `CancellationToken` / `current_token`。
- `runtime.run_turn` 加可选关键字参数 `token: CancellationToken | None = None`。每轮显式 set ContextVar（None 时 set sentinel），保证同一 asyncio task 内连续跑多轮不会让上一轮 token 泄漏到下一轮——施工期发现这条边界 case，spec § 「ContextVar 不显式 reset」原文不再准确，改成"每轮显式 set"。
- `Repl.__init__` 加 `_current_token: CancellationToken | None = None`；`run` 主循环每轮新建/清空 token（与 `_current_turn_task` 同节奏）；`_run_turn(prompt, token)` 接 token 透传；新增 `_request_cancel` 集中点（同时 cancel token 与 task，空闲态幂等）。
- `_install_sigint_guard` / `_install_sigint_guard_unix` 接口从 `(loop, get_current_task)` 换成 `(loop, request_cancel, has_current_turn)`。handler 闭包变薄——所有"取消要做的事"集中在 `Repl._request_cancel`，Phase 2B 加 subagent 级联取消时只动那里。
- 6 个内置工具一行不改（read_file / write_file / glob_search / web_search / run_shell / task_write 都是单 await 形态，task.cancel 已覆盖）；oneshot.py 一行不改（无外部 cancel 需求，工具拿到 sentinel）。
- 测试：`tests/unit/runtime/test_cancellation.py` 8 case；`tests/unit/runtime/test_turn.py` +4 case（ContextVar 透传 / sentinel 兜底 / 协作式取消端到端 / 不串味）；`tests/unit/cli/test_repl.py` +5 case（`_request_cancel` 集中点 / 空闲 noop / 每轮新 token / token 清理 / SIGINT → request_cancel 路径）+ 3 case 适配新 sigint guard 接口。`uv run pytest tests/unit -q` → 177 passed。
- 作用域：单 token / 单 turn。Subagent 级联取消（token 树）留待 Phase 2B 起 subagent spec 时一并设计。
- 涉及文件：
  - 新增：`src/agent_lg/runtime/cancellation.py`、`tests/unit/runtime/test_cancellation.py`
  - 修改：`src/agent_lg/runtime/__init__.py`、`src/agent_lg/runtime/turn.py`、`src/agent_lg/cli/repl.py`、`tests/unit/runtime/test_turn.py`、`tests/unit/cli/test_repl.py`
- 设计文档：`mydocs/specs/2026-05-31-cancellation-design.md`、`mydocs/plans/2026-05-31-cancellation-plan.md`（本地不追踪）。

## 2026-05-31 — Phase 1.5: runtime 上提

把"跑一轮 graph"的核心逻辑从 CLI 收回 `agent_lg.runtime`，让 CLI 只做渲染，为后续 TUI / Web 化奠基。

- 新增 `agent_lg.runtime.run_turn`：async generator，签名 `(app, user_input, *, thread_id=None)`；内部调 `app.astream_events("v2")` 并透传事件流；不 catch 异常（与决策 #12 兼容）。
- 新增 `agent_lg.graphs.state.initial_react_state`：ReactState 初始字典工厂；把 state schema 知识从 CLI 收回 graphs 层。
- `cli/oneshot.py` / `cli/repl.py` 改用 `run_turn` 调一轮 graph，删 inputs dict 手拼 + 顶部 `HumanMessage` import（repl 仍因 `_cancel_current_turn` 保留 AIMessage / ToolMessage）。
- `_cancel_current_turn` 路径不动，仍走 `self.app.get_state` / `update_state`。
- 测试：runtime 4 case + state 工厂 2 case；CLI 测改 mock `run_turn` 本身（避免 `_FakeApp` 模拟 graph runtime 协议），REPL 仍保留 cancel / sigint / state 路径相关测试。
- 关键设计——**runtime 不 catch 异常**：oneshot 让其冒泡到 `main` 走非零退出码；REPL 自己 try/except 渲染错误面板。**当前是函数不是类**：升级到 `Runtime` 类的触发信号写在 `runtime/turn.py` 源码 docstring（cancel token / per-thread metrics / 事件钩子三选一就升）。
- 验证：`uv run pytest tests/unit -q` → 160 passed；手测 oneshot 正常路径 / REPL 多轮 + Ctrl+C / `unset LLM_API_KEY` 抛 ConfigError 退非零 / REPL 启动期 ConfigError 直接退（当前设计行为，已记 backlog）。
- 涉及文件：
  - 新增：`src/agent_lg/runtime/{__init__,turn}.py`、`tests/unit/runtime/{__init__,test_turn}.py`、`tests/unit/graphs/test_state.py`
  - 修改：`src/agent_lg/graphs/state.py`、`src/agent_lg/cli/oneshot.py`、`src/agent_lg/cli/repl.py`、`tests/unit/cli/test_oneshot.py`、`tests/unit/cli/test_repl.py`
- 设计文档：`mydocs/specs/2026-05-31-runtime-design.md`、`mydocs/plans/2026-05-31-runtime-plan.md`（本地不追踪）

## 2026-05-30 — Phase 2A reflection 节点

- 给 ReAct 图加 "agent 卡住自检" 能力：5 条事件触发规则 + LLM reflect 节点 + 结构化 verdict。
- 触发规则（policy 纯函数）：连续工具失败 / 重复 args / 临近 recursion limit / 准备 final 但有未完成 task / 准备 final 但近期失败。
- 替掉 LangGraph 内置 `tools_condition` 为 `route_after_agent`（tools / reflect / END 三选一）。
- ReactState 新增 `reflection_count` / `reflection_events` 字段（Phase 2A 唯一 state 形态变化）。
- CLI 加 `--debug` flag，PanelRenderer 在 debug 模式下渲染 reflection panel；默认安静。
- 新增 30 条测试（schema 5 / policy 11 / node 6 / react 集成 5 / render 3）。
- 设计：`mydocs/specs/2026-05-30-reflection-design.md`；施工：`mydocs/plans/2026-05-30-reflection-plan.md`。
- 涉及文件：`src/agent_lg/graphs/reflection/{__init__,schema,policy,node}.py`、`src/agent_lg/graphs/state.py`、`src/agent_lg/graphs/react.py`、`src/agent_lg/cli/{main,oneshot,repl,render}.py`。

## [2026-05-30] Feature —— task_write 工具：LLM 自管长任务步骤清单

新增 `task_write` 工具让 LLM 在长任务里自管步骤清单（对标 CC 的 TodoWrite）。
schema：`tasks: list[{content: str, status: "pending"|"in_progress"|"completed"}]`，
全量覆写式调用，"最新一次 ToolMessage 即真理"。

**架构原则**：守"基础型 agent 红线"——不动 state schema、不动 ReAct 图、不动节点；
task_write 是普通 `@tool`，数据自然落在 `state["messages"]` 的 ToolMessage 里。

**接口**：`task_write(tasks: list[TaskItem])` —— 抛 ToolError 拒绝空列表 / 多项 in_progress。

**CLI 渲染**：
- task_write 工具结果走青色 `📋 任务清单` 面板（普通工具仍走黄色 tool_result）
- 每轮结束（oneshot 单次 / REPL 一轮）调 `Renderer.finalize()`：TTY 下折叠本轮
  task_write 面板（ANSI cursor up + erase）并打分隔线；非 TTY 仅打分隔线

**Prompt 改动**：
- 工具列表追加 task_write 一行
- "任务节奏"段重写：教 LLM 何时调（复杂任务才调）+ 状态机推进规则

**涉及文件**：
- 新建 `src/agent_lg/tools/task_write.py`、`tests/unit/tools/test_task_write.py`
- 修改 `src/agent_lg/tools/__init__.py`（加进 BUILTIN_TOOLS）
- 修改 `src/agent_lg/prompts/react.py`（任务节奏段重写）
- 修改 `src/agent_lg/cli/render.py`（task_write 面板 + finalize 折叠）
- 修改 `src/agent_lg/cli/oneshot.py`、`src/agent_lg/cli/repl.py`（调用 finalize）
- 修改 `tests/unit/cli/test_render.py`（追加 6 个新 case）
- 修改 `tests/unit/cli/test_oneshot.py`、`tests/unit/cli/test_repl.py`（FakeRenderer 跟进 Renderer Protocol）

**Spec / Plan**：`mydocs/specs/2026-05-30-task-write-tool-design.md`、
`mydocs/plans/2026-05-30-task-write-tool-plan.md`

## [2026-05-30] Feature —— ReAct 图接入 system prompt

给 `build_react_graph` 加 `system_prompt: str | None = None` 参数，None 或空串走默认；
`call_llm` 每次 ainvoke 临时 prepend `SystemMessage`，不进 state、不进 checkpoint。
默认 prompt（B 档，~25 行）覆盖路径规范、调用规范、回答规范、任务节奏。

**接口**：`build_react_graph(llm, tools, checkpointer=None, system_prompt=None)`
- `system_prompt=None` → `DEFAULT_REACT_SYSTEM_PROMPT`
- `system_prompt=""` → `DEFAULT_REACT_SYSTEM_PROMPT`（脚枪保护）
- `system_prompt="..."` → 覆写

**为什么独立子包 `prompts/`**：与 `graphs/` / `tools/` 平级，未来 plan / research
模式各自一个 `prompts/<mode>.py`。不读 `.md` 文件，避免 IO + 打包 + 路径处理。

**涉及文件**：
- 新建 `src/agent_lg/prompts/__init__.py`、`src/agent_lg/prompts/react.py`
- 修改 `src/agent_lg/graphs/react.py`（加参数、import SystemMessage、prepend）
- 修改 `tests/unit/graphs/test_react.py`（追加 `_CapturingFake` + 4 case）

**Spec / Plan**：`mydocs/specs/2026-05-30-react-system-prompt-design.md`、
`mydocs/plans/2026-05-30-react-system-prompt-plan.md`

## [2026-05-29] Feature —— `web_search` 内置工具

LLM 经 Tavily API 搜索实时网页信息，摘要模式 + AI 直接答案。

**接口**：`web_search(query: str, max_results: int = 5) -> str`
返回编号摘要列表；如有 AI 直接答案放首行。
需配置 `TAVILY_API_KEY`，缺失时抛 `ToolError`。

**涉及文件**：
- 新建 `src/agent_lg/tools/web_search.py`（~70 行）
- 修改 `src/agent_lg/tools/__init__.py`（注册到 BUILTIN_TOOLS）
- 新建 `tests/unit/tools/test_web_search.py`（10 个 case，全 mock）

**Spec / Plan**：`mydocs/specs/2026-05-29-web-search-tool-design.md`、
`mydocs/plans/2026-05-29-web-search-tool-plan.md`

## [2026-05-29] Feature —— `run_shell` 内置工具（最小可用）

LLM 经 `/bin/sh -c` 跑 shell 命令、看结果、再决策。

**取舍**：phase 1 故意做最小化——不持久化 session、不流式回传、不后台模式。
对标 Claude Code Bash tool 的增强项已落 `docs/todo.md` § Backlog。工具不是
agent 核心；接下来重心转 agent 推理模式。

**接口**：`run_shell(command: str, timeout_seconds: int = 30) -> str`
返回 `"exit code: N\n<stderr 合流到 stdout>"`，超 200KB 截断，超时 / cancel 走
SIGTERM(15) → 5s grace → SIGKILL(9) 清理。CancelledError 不吞，配合 REPL
SIGINT 守护合成 [CANCELLED] ToolMessage。

**约束**：
- cwd 锁 `Path.cwd()`，跨目录写 `cd x && cmd`
- stdin 始终 DEVNULL，避免交互式挂死
- 仅 Unix；Windows 直接抛 ToolError，不静默降级

**关键实现细节**：用自起 `read_task`（`proc.stdout.read()` 读全部）+ `asyncio.shield`
替代 `wait_for(proc.communicate())`——后者超时被 cancel 时会丢已收到的 stdout；
同时 `read(N)` 限长读会在输出超限时导致 pipe 死锁（子进程写端阻塞），改为读全部后
在 `_format_output` 截断。

**涉及文件**：
- 新建 `src/agent_lg/tools/shell.py`（~120 行）
- 修改 `src/agent_lg/tools/__init__.py`（注册到 BUILTIN_TOOLS）
- 新建 `tests/unit/tools/test_shell.py`（18 个 case：参数校验 / 主路径 /
  pipes / cwd / stdin / 截断 / 超时 / cancel / 注册）

**Spec / Plan**：`mydocs/specs/2026-05-29-run-shell-tool-design.md`、
`mydocs/plans/2026-05-29-run-shell-tool-plan.md`

## [2026-05-28] Fix —— SIGINT 守护：根治第 3 次任务期 Ctrl+C 必崩

### 修改
- `src/agent_lg/cli/main.py` —— `asyncio.run` 换 `_run_async`：自起 `new_event_loop` + `loop.run_until_complete`，finally 段先 cancel + gather pending task 再 close。**绕开 `asyncio.run` 的 `Runner._on_sigint`**——后者 `_interrupt_count` 第 2 次起从 signal handler 栈帧抛 `KeyboardInterrupt`，协程层 try/except 接不住、整 Runner 生命周期累加无重置 API，与 REPL "消化 Ctrl+C 继续运行"语义根本冲突
- `src/agent_lg/cli/main.py` —— `main()` 顶部 Windows 警告：未经测试，建议 WSL 或 oneshot
- `src/agent_lg/cli/repl.py` —— 新增 `_install_sigint_guard*`：Unix 走 `signal.signal` + `signal.set_wakeup_fd` + `loop.add_reader` 三件套（**不是** `loop.add_signal_handler`，后者与 prompt_toolkit `prompt_async` 不能共存——已实证否决）；返回 `(reinstall, cleanup)` 二元组
- `src/agent_lg/cli/repl.py` —— `Repl.__init__` 加 `_current_turn_task` 字段；`Repl.run()` 装哨兵、每个 turn 单独 `create_task`、handler 通过 closure 只 cancel 当前 turn；`prompt_async` 三种退出路径（EOFError 除外）后都 `reinstall()` —— prompt_toolkit pop 不还原 wakeup_fd 链，必须自己重装；finally 段 `cleanup()` restore 旧 handler/wakeup_fd、关 pipe
- `src/agent_lg/cli/repl.py` —— hotfix：handler 在没活 turn task 时回退到 `signal.default_int_handler` 抛 KI。原版只 `t.cancel()`，空闲态 `current_turn_task is None` → no-op，单击 Ctrl+C 被吞，"再按一次"提示与双击退出全部失效。e2e `test_sigint_during_idle_prompt_does_not_exit_on_single_press` 在子进程 pipe 模式下复现命中
- `src/agent_lg/cli/repl.py` —— Windows stub `_install_sigint_guard_windows_stub`：`RuntimeWarning` + no-op (reinstall, cleanup)。真支持需 `socket.socketpair` + `SelectorEventLoop` + 重新评估 prompt_toolkit Windows 后端，预计 ~16-24h，作为独立课题
- `tests/unit/cli/test_repl.py` —— 3 条新增：windows stub warns / install + cleanup 调用次数 / reinstall 在每次 prompt 退出后被调
- `tests/e2e/_repl_driver.py` —— 加 `_FakeSlowApp` 模式，env var `AGENT_LG_DRIVER_SLOW=1` 切换
- `tests/e2e/test_repl_sigint.py` —— `test_three_sigints_during_tasks_no_traceback`：subprocess + `start_new_session=True` 独立 pgid + 真 SIGINT × 3，断言 stdout/stderr 不含 `Traceback` / `runners.py`
- `README.md` —— 加"平台支持"段：macOS/Linux 一等公民、Windows REPL 未经测试建议 WSL

### 关键设计
- **handler 不直接 raise（任务期）**：`signal.signal` handler 内调 `loop.call_soon_threadsafe(t.cancel)` 把 cancel 派给 loop。raise 路径会从信号栈帧抛、绕过协程 try/except，是旧版 `asyncio.run` 第 3 次必崩的同款病灶
- **handler 在空闲态必须 raise**：当前没 turn task 可 cancel 时，handler 必须抛 KI（调 `signal.default_int_handler`），让 `_read_line` 的 `except KeyboardInterrupt` 走双击窗口；否则 SIGINT 在空闲态变 no-op。这是初版漏掉的边角，e2e 才捞出来
- **wakeup_fd 是 select 唤醒的唯一路径**：Python signal handler 在 select 阻塞时不会被 dispatch，必须靠 `set_wakeup_fd` 写一字节让 selector 醒；`loop.add_reader(rfd, drain)` 注册成 read-ready 让 loop 走一次循环、把 cancel 派出去
- **每次 prompt 后 reinstall 是关键补丁**：prompt_toolkit `prompt_async` push/pop 自己的 SIGINT handler，pop 时不还原 wakeup_fd 链——这是 S1（loop.add_signal_handler）失败的根因。S1' 用 signal.signal 在同一层 API 共存，但仍要每次 prompt 退出后重装，否则下一次任务期 SIGINT 走的是 prompt_toolkit 残留链
- **per-turn create_task**：handler 只 cancel `self._current_turn_task`，不动 prompt_toolkit Application 的 task。逐 turn 替换字段不需要重装 handler，因为 closure 读的是属性当前值
- **不动既有逻辑**：双击退出窗口、`_run_turn` try/except、`_handle_idle_interrupt`、`_cancel_current_turn`（合成 `[CANCELLED]` ToolMessage）全部保留

### 验证
- `uv run pytest -q` —— 69 单测全过（含 3 条新增）
- `uv run pytest --run-e2e -q` —— 72 测全过（含 3 个 SIGINT e2e）

### 教训
- `asyncio.run` 是为"一次性脚本"设计的，不适合"长生命周期 + 反复中断不退出"的 REPL 场景。`_interrupt_count` 在 Runner 生命周期累加且无公开重置 API，与 REPL 设计契约根本冲突
- `loop.add_signal_handler` 与 prompt_toolkit `prompt_async` 不能共存：prompt_toolkit push/pop 抹掉 loop 的 wakeup_fd 链，loop callback 永不被调度。这是栈级别的事实约束，不是版本 bug
- handler 内**任务期**禁止 raise：必须只 `call_soon_threadsafe`，让 cancel 在协程 await 点抛 `CancelledError` 而不是从信号栈帧抛 KI
- 但**空闲态**反过来：必须 raise 才能让 `_read_line` 的 KI 路径接管，否则 SIGINT 被吞。两态分开是初版漏点

### 关联文档
- 设计文档：`mydocs/specs/2026-05-28-sigint-guard-design.md`
- 施工计划：`mydocs/plans/2026-05-28-sigint-guard-plan.md`

## [2026-05-28] Tools —— 加 write_file 与 glob_search 凑齐"读改找"闭环

### 新增
- `src/agent_lg/tools/filesystem.py` —— `write_file(path, content)`：cwd jail / 200KB 上限 / 总是覆盖 / 自动 mkdir -p / 目标是目录则拒。失败顺序：先 jail → 后 size → 后 dir 检查 → 最后 mkdir + write，超大失败不留空目录
- `src/agent_lg/tools/filesystem.py` —— `glob_search(pattern)`：基于 `Path.cwd().glob`，pattern 显式以 `.` 起头才命中 dotfile（pathlib glob 不区分 dotfile，故在结果上做后置过滤实现"默认跳"）。pattern 含 `..` 或绝对路径直接 ToolError；只返文件、相对 POSIX；累计 1000 条截断，末尾追加 `... (truncated, showing first 1000 matches)`
- `tests/unit/tools/test_filesystem.py` —— 14 条新边界（write 7 + glob 7）

### 修改
- `src/agent_lg/tools/__init__.py` —— `BUILTIN_TOOLS = [read_file, write_file, glob_search]`

### 关键设计
- 三工具同放 `filesystem.py` 复用 `_MAX_BYTES`，cwd jail 校验内联不抽 helper —— 工具体量太小，提前抽象增加读路成本
- glob 走标准库 `Path.glob` 而非 os.walk + fnmatch：`**` 递归 / `[abc]` 字符类是免费的标准库行为；dotfile 过滤在结果层做后置（pathlib 实际不天然跳 dotfile，spec 假设有误，已在实现注释里写清楚）
- `write_file` 操作顺序保证"失败不留副作用"：超大内容会被拒但不会创建空中间目录（专项测试 `test_write_file_rejects_oversize` 验证）

### 验证
- `uv run pytest tests/unit -q` —— 此前用例 + 14 条新增全过（67 passed）
- `uv run pytest --run-e2e -q` —— 不退化（69 passed）
- import 烟测：`from agent_lg.tools import BUILTIN_TOOLS` 长度为 3

## [2026-05-28] UX —— Ctrl+C 语义反转：任务期单击取消，空闲双击才退出

### 修改
- `src/agent_lg/cli/repl.py` —— `run()` 把 `_read_line` 抛 `KeyboardInterrupt` 单独 catch，走新方法 `_handle_idle_interrupt`：双击窗口（1 秒）内退出，单击只提示"再按一次 Ctrl+C 退出"。`EOFError`（Ctrl+D）保持单击直接 bye 不变（显式 EOF 无误触风险）
- `src/agent_lg/cli/repl.py` —— 任务执行期 `(KeyboardInterrupt, asyncio.CancelledError)` 的 except 改成"打印'任务已取消'后清零 `_last_interrupt_at`"——任务取消是明确意图，不该把它算作"想退出 CLI 的第一击"。删掉旧的"再按一次 Ctrl+C 退出"提示
- `src/agent_lg/cli/repl.py` —— 旧 `_handle_interrupt` 改名为 `_handle_idle_interrupt`，专责空闲提示符防误触。banner 文字与模块 docstring 同步改写
- `tests/unit/cli/test_repl.py` —— 旧 `test_repl_first_ctrl_c_during_turn_shows_hint` / `test_repl_first_cancelled_error_during_turn_shows_hint` 重写：断言文本改为"任务已取消"且 `_last_interrupt_at == 0.0`；旧 `test_repl_double_ctrl_c_within_window_exits` / `_outside_window_does_not_exit` 改名加 `idle_` 前缀，走 `_handle_idle_interrupt`；新增 `test_repl_idle_first_ctrl_c_does_not_exit` 验证空闲单击不退出
- `tests/e2e/test_repl_sigint.py` —— 旧 `test_sigint_during_idle_prompt_exits_zero_or_sigint_code` 改写为 `test_sigint_during_idle_prompt_does_not_exit_on_single_press`：发一次 SIGINT 后断言 `proc.poll() is None`（进程还活着）+ stdout 含"再按一次"。收尾用 `wait` 而非 `communicate`（关 stdin 后 communicate 会 flush → ValueError）

### 动机
原来"任务期双击退出 / 空闲单击退出"的语义反着：**误触代价不对称**。空闲单击直接退出 → 一次手抖丢掉整个 REPL 会话和跨轮记忆，代价大；任务期单击只是取消任务、不会丢会话，代价小。新语义对齐 ipython / python REPL 的常用体验：单次 Ctrl+C 取消当前事，连按两次才能离开。

### 行为对比

| 场景 | 旧 | 新 |
|---|---|---|
| 跑工具时按 1 次 Ctrl+C | "任务已取消。再按一次 Ctrl+C 退出。" + 进入双击窗口 | "任务已取消。" + 回提示符（不进窗口） |
| 跑工具时连按 2 次（< 1s） | bye 退出 | （任务已取消后 1s 内）空闲提示符按 Ctrl+C 触发"再按一次"提示，再按才 bye |
| 空闲提示符按 1 次 Ctrl+C | bye 直接退出 | "再按一次 Ctrl+C 退出。"（不退） |
| 空闲提示符连按 2 次（< 1s） | （第一次已退）—— | bye 退出 |
| Ctrl+D（任意时刻） | bye | bye（不变） |

### 验证
- `uv run pytest -q` —— 52 passed, 2 skipped（unit 比上一版多 1 条新增测试）
- `uv run pytest --run-e2e -q` —— 54 passed

## [2026-05-28] Fix —— 用 prompt_toolkit 替换 input() 解决 Ctrl+C 卡线程根因

### 修改
- `src/agent_lg/cli/repl.py` —— `_read_line` 从 `await asyncio.to_thread(input, "> ")` 改为 `await self._session.prompt_async("> ")`；`Repl.__init__` 多一个 `self._session: PromptSession[str] = PromptSession()`（一个 REPL 实例一个 session，自动维护内存历史，按↑能调出本次会话之前的 prompt）。**`/clear` 不重置 session**——它只换 thread_id 与 renderer，不动输入历史
- `src/agent_lg/cli/repl.py` —— 同一处 `_read_line` catch `asyncio.CancelledError` 并 `raise KeyboardInterrupt from e`：prompt_toolkit 的 Application 内部用 asyncio task，SIGINT 取消时 CancelledError 会逃逸出 `prompt_async`，统一翻译成 KI 让上层 `run()` 的 `except (EOFError, KeyboardInterrupt)` 走同一条干净退出路
- `src/agent_lg/cli/repl.py` —— **删** `import readline`：行编辑现在由 prompt_toolkit 原生提供（按字符删、左右光标、↑↓ 历史），readline 是冗余
- `src/agent_lg/cli/main.py` —— **删** `try/except KeyboardInterrupt → raise SystemExit(130)` 兜底。prompt_toolkit 不卡线程，`asyncio.run` 不会再二次抛 KI，main 不需要兜底
- `tests/unit/cli/test_repl.py` —— `scripted_input` fixture 把 patch 目标从 `asyncio.to_thread` 切到 `PromptSession.prompt_async`（fake 函数签名带 `self`，因为 `prompt_async` 是实例方法）；13 条用此 fixture 的测试调用方完全不变。**删** `test_repl_module_imports_readline_for_input_line_editing`（契约不再适用）
- `tests/unit/cli/test_main.py` —— **删** `test_main_translates_keyboard_interrupt_to_exit_130`（main 不再有 KI 兜底）
- `pyproject.toml` —— 加依赖 `prompt-toolkit>=3.0`；加 pytest marker `e2e: end-to-end tests requiring subprocess / signals (default skipped, use --run-e2e to enable)`
- `tests/conftest.py` —— 加 `pytest_addoption("--run-e2e")` + `pytest_collection_modifyitems` 默认跳过 `@pytest.mark.e2e`

### 新增
- `tests/e2e/_repl_driver.py` —— 最小 driver 子进程，构造 `_NoOpApp` stub 喂 `Repl`，让 prompt_toolkit 在 stdin 等输入。**无 langgraph 推理路径**，启动 < 1s
- `tests/e2e/test_repl_sigint.py` —— `subprocess.Popen + start_new_session=True` 起独立 pgid，`select` 轮询 stdout 等到 banner 再发信号（避免 driver 还在 import 时就被打断），`os.kill(pid, SIGINT)` 发真信号。两条用例：
  - `test_double_sigint_exits_cleanly_without_threading_traceback`：双 SIGINT 干净退出，stderr **不含** `"Exception ignored in <module 'threading'>"`——这就是旧版 `input + asyncio.to_thread` 路径在第 2 次 Ctrl+C 时的特征 traceback，本测试是它的回归网
  - `test_sigint_during_idle_prompt_exits_zero_or_sigint_code`：单 SIGINT 空闲提示符 `returncode in (0, -SIGINT)`

### 真链路（旧）
```
asyncio.to_thread(input, "> ")
  └─ ThreadPoolExecutor 起工作线程跑 input()
       └─ input() 阻塞在 read(2) 系统调用，不可 cancel

[第 1 次 Ctrl+C]
  └─ asyncio.run 清理时无法 join 输入线程
  └─ runner 把 cancel 重新包成 KI 抛出
  └─ main.py 的 except KI 接住转 SystemExit(130) → 进程 abort
       （这是症状性修复——SystemExit 跳过优雅 shutdown 让人觉得"看上去正常退了"）

[第 2 次 Ctrl+C]
  └─ 进程已在 atexit / threading._shutdown 阶段
  └─ KI 命中 t.join() → "Exception ignored in <module 'threading'>"
```

### 新链路
```
PromptSession.prompt_async("> ")
  └─ 直接在事件循环里 add_reader(stdin)
  └─ 无工作线程，SIGINT 路径干净

[Ctrl+C]
  └─ prompt_toolkit Application task 被 cancel → CancelledError 出 prompt_async
  └─ _read_line catch 后 raise KeyboardInterrupt
  └─ run() 的 except (EOFError, KeyboardInterrupt) 接住 → "bye" + return → 干净退出
```

### 验证
- `uv run pytest -q` —— 51 passed, 2 skipped（日常 / CI 默认）
- `uv run pytest --run-e2e -q` —— 53 passed（含真 SIGINT e2e）
- 手测路径（用户跑）：
  - 空闲提示符按 Ctrl+C → 立刻 bye，`echo $?` 是 0 或 130
  - 跑工具时按一次 Ctrl+C → "任务已取消"黄字提示，REPL 不退出
  - 跑工具时连按两次 Ctrl+C（< 1 秒）→ 红字 bye 退出
  - 输入中文按 Backspace → 一次删一个完整字（验证 prompt_toolkit 接管那条线）
  - ↑ 能调出上一条 prompt

### 教训
- 上一次的 main.py KI 兜底是**症状性修复**：SystemExit 让 Python 跳过优雅 shutdown，所以"看上去第一次 Ctrl+C 正常退出"，但根因（input 工作线程不可中断）一直在，第二次 Ctrl+C 立刻暴露成 `Exception ignored in threading`。要遵循 superpowers 纪律 "trace effects to root causes, don't patch symptoms"
- 单测里 `monkeypatch raise KeyboardInterrupt` ≠ 真按 Ctrl+C。前者直接命中 `except KI`；后者走 `signal handler → loop.call_soon_threadsafe(task.cancel) → CancelledError`，再被 prompt_toolkit 内部包装。要真覆盖 Ctrl+C 路径，必须 subprocess + os.kill 发真信号

## [2026-05-28] Fix —— Ctrl+C 真实路径下 traceback 砸终端

### 修改
- `src/agent_lg/cli/repl.py` —— `run()` 里 `_run_turn` 的 except 改 `(KeyboardInterrupt, asyncio.CancelledError)`。**asyncio.run 下，SIGINT 让事件循环 cancel 主 task，到协程内部抛的是 `CancelledError` 而不是 `KeyboardInterrupt`**——旧版只接 KI 是死代码，真按 Ctrl+C 时 cancel 一路冒到 `asyncio.run`，runner 在收尾时再把它包成 KI 抛给 `main()`，`main()` 没 catch，traceback 砸终端
- `src/agent_lg/cli/main.py` —— 兜底 `try/except KeyboardInterrupt → SystemExit(130)`。即使 repl 内部消化了 cancel，asyncio runner 仍可能从 SIGINT 信号处理器里 raise KI（Python 3.11 `runners.py:123`）。130 是 Unix `128+SIGINT` 的惯例退出码
- `tests/unit/cli/test_repl.py` —— 加 `test_repl_first_cancelled_error_during_turn_shows_hint`，模拟真实路径（`_run_turn` 抛 `CancelledError`），断言 REPL 消化 + 给提示。**之前的 `test_repl_first_ctrl_c_during_turn_shows_hint` 是 monkeypatch 抛 KI，欺骗自己**——单测里直接 raise KI 跟 SIGINT 经 asyncio 走过来的 KI 是两条路
- `tests/unit/cli/test_main.py` —— 加 `test_main_translates_keyboard_interrupt_to_exit_130`，回归保护 main 兜底层

### 验证
- `uv run pytest tests/unit -q` —— 53 passed（51 + 2 新红→绿）
- 手工：REPL 里 prompt 输入后跑工具时按 Ctrl+C，应看到 `任务已取消。再按一次 Ctrl+C 退出。` 黄字提示，REPL 不退出；连按两次（< 1 秒）则 bye 退出码 130

### 教训
- 单测里 `monkeypatch raise KeyboardInterrupt` 不等于真按 Ctrl+C。前者直接命中 `except KI`，后者走 `signal handler → loop.call_soon_threadsafe(task.cancel) → CancelledError`。要真覆盖 Ctrl+C 路径，必须模拟 `CancelledError` 或起 subprocess 发真信号

## [2026-05-28] Fix —— REPL 中文输入退格残留空格

### 修改
- `src/agent_lg/cli/repl.py` —— 模块顶部加 `import readline`（标准库，noqa: F401）。`input()` 在没 import readline 的进程里行编辑能力极弱：退格按字节删，中文字（UTF-8 3 字节）被"半删"后残留空格，肉眼看到的 prompt 与实际送给 LLM 的 prompt 不一致（曾观察到 `"我是张三,请记住"` 删一字后变成 `"我是记住"` 送进去）。`import readline` 让 `input()` 接管 GNU readline / libedit，按字符删、方向键、↑↓ 历史全部正常
- `tests/unit/cli/test_repl.py` —— 加 `test_repl_module_imports_readline_for_input_line_editing` 契约测试。用 AST 扫源文件而非 `sys.modules`（后者被其他测试与传递依赖污染，反映不出"repl.py 自己有没有 import"）

### 验证
- `uv run pytest tests/unit -q` —— 51 passed（原 50 + 1 新回归）
- 手工：REPL 里输入中文按 Backspace 一次删一个完整字、左右方向键按字符走、↑ 调出上一条 prompt——全部正常

## [2026-05-27] Phase 1 step 3 —— CLI 入口

### 新增
- `src/agent_lg/cli/main.py` —— argparse 入口；不传 prompt 进 REPL，传任意 prompt（含 `""`）走单次模式；懒 import `oneshot` / `repl`，让 `--help` / `--version` 不触发 langgraph / langchain 链式 import
- `src/agent_lg/cli/oneshot.py` —— `run_oneshot(args)`：跑完即退；**不 catch 任何异常**，让 `agent-lg "..." || echo failed` 能凭退出码检测
- `src/agent_lg/cli/repl.py` —— `Repl` 类 + `run_repl(args)`；`InMemorySaver` + UUID `thread_id` 跨轮记忆；Ctrl+C 单击取消当前轮（丙方案：扫 last AIMessage 未配对 tool_calls 补 `[CANCELLED]` ToolMessage）；1 秒内连按两次 Ctrl+C 退出；空闲提示符按 Ctrl+C 直接 bye
- `src/agent_lg/cli/slash.py` —— 斜杠命令注册表 + `dispatch`；初版 `/exit /clear /help`；新命令零侵入（一个 `@_register` 装饰器即可）
- `src/agent_lg/cli/render.py` —— `Renderer` Protocol + `RendererFactory` + `PanelRenderer`；消费 `astream_events(version="v2")` 流，按 thinking / tool_call / tool_result / answer 四类出 panel
- `tests/unit/cli/**` —— main 4 条、render 6 条、oneshot 2 条、slash 5 条、repl 13 条 = 30 条新增

### 修改
- `src/agent_lg/graphs/react.py` —— `build_react_graph` 加可选 `checkpointer: BaseCheckpointSaver | None`；REPL 注入 `InMemorySaver`，单次模式不传（无状态一次性）
- `src/agent_lg/__init__.py` —— `from agent_lg.cli.main import main`，让 `[project.scripts] agent-lg = "agent_lg:main"` 真正接到 CLI
- `tests/unit/graphs/test_react.py` —— 加 1 条 checkpointer 跨轮记忆测试

### 关键设计
- **单次 vs REPL 共享 graph 工厂**：两条路径都走 `build_react_graph`，区别只在 REPL 套 `InMemorySaver` checkpointer。单次模式 = 无记忆 REPL 的一次循环
- **Renderer Protocol 与 graph 解耦**：`PanelRenderer` 只是默认实现，未来加 `JsonRenderer` / `LogRenderer` 实现同一 Protocol 即可
- **Ctrl+C 取消的丙方案**：中断后扫 last AIMessage 未配对 tool_calls，每个补一条 `[CANCELLED] User pressed Ctrl+C ...` ToolMessage 走 `app.update_state` 追加（Task 1 spike 已验证 `add_messages` reducer 走 append 语义）。LLM 下一轮看得见"上次任务被用户取消"，行为可解释、不崩 OpenAI 协议
- **slash 命令注册式**：`_COMMANDS` / `_HELP_TEXT` 模块级 dict + `@_register` 装饰器，加新命令只动 `slash.py` 一处，REPL 主循环不动
- **不 catch 任何异常的单次模式**：oneshot 严格让 `ConfigError` / 其他异常自然冒泡，脚本化 `agent-lg "..." || echo failed` 才能用退出码区分成功/失败

### 验证
- `uv run pytest tests/unit -v` —— 50 passed（< 1s）
- `uv run agent-lg --version` → `agent-lg 0.1.0`
- `uv run agent-lg --help` → argparse usage 正常
- 懒 import：`import agent_lg` 不拉 `langgraph` / `langchain`（`--help` / `--version` 路径快）
- 错误路径：`unset LLM_API_KEY` 跑 `agent-lg "hi"` 抛 `ConfigError`，退出码非零（不是 ValidationError、不是 SystemExit）
- 真机端到端（需 `.env` + 交互终端）由用户跑：spec § 9 的 4.5（REPL 多轮记忆 + `/clear`）、4.6（未知 slash）、4.7（Ctrl+C 单击取消）、4.8（Ctrl+C 双击退出）

## [2026-05-26] Phase 1 step 2 —— 最小 ReAct 图

### 新增
- `src/agent_lg/tools/filesystem.py` —— `read_file` 工具（LangChain `@tool` 装饰），含 cwd jail / 200KB 上限 / UTF-8 校验三层防呆，所有失败抛 `ToolError`
- `src/agent_lg/tools/__init__.py` —— `BUILTIN_TOOLS = [read_file]`
- `src/agent_lg/graphs/state.py` —— `ReactState` TypedDict（`messages: Annotated[list, add_messages]`）
- `src/agent_lg/graphs/react.py` —— `build_react_graph(llm, tools)` 工厂；`ToolNode` + `tools_condition` + 回边构成最小 ReAct 循环；`handle_tool_errors=True` 让任意工具异常都包成 `ToolMessage`
- `src/agent_lg/graphs/__init__.py` —— re-export `ReactState`、`build_react_graph`
- `examples/react_demo.py` —— `build_demo(llm=None, tools=None)` DI 入口；`tools=None` 默认 `BUILTIN_TOOLS`、`tools=[]` 显式空表（语义不同）
- `tests/unit/tools/test_filesystem.py` —— 6 条边界（成功 / 跳出 cwd / 不存在 / 目录 / 超大 / 非 UTF-8）
- `tests/unit/graphs/test_react.py` —— 3 条行为（无 tool_call 立停 / 单轮 tool 后给最终答 / 工具抛 RuntimeError 仍包成 ToolMessage 不中断图）
- `tests/unit/examples/test_react_demo.py` —— 1 条 DI 入口测试（fake LLM + 空工具表）

### 修改
- `src/agent_lg/errors/types.py` —— 新增 `ToolError(AgentError)`
- `src/agent_lg/errors/__init__.py` —— 导出 `ToolError`

### 关键设计
- 手写 ReAct 图，**不**用 prebuilt `create_react_agent`：保留 plan / research / subgraph 嵌入空间
- 工具走 LangChain `@tool` + LangGraph `ToolNode`，遵循 OpenAI function calling 协议；不自写 `ToolRegistry / ToolSpec`（HA 教学版的简化）
- state 只一个 `messages` 字段：tool_calls / ToolMessage 都嵌在 messages 序列里，不需要额外字段
- 工具错误不中断图：`ToolNode(handle_tool_errors=True)` 把任意异常包成 `ToolMessage` 喂回 LLM
- 不写 `max_steps`：靠 LangGraph 默认 25 步 `GraphRecursionError` 兜底
- DI 入口与 `hello_graph` 同模式：`build_demo(llm=None, tools=None)`；测试塞 fake，零联网

### 测试 fake 的小坑（已记录）
`langchain_core.language_models.fake_chat_models.FakeMessagesListChatModel` 默认 **不实现** `bind_tools`（基类抛 `NotImplementedError`）。`build_react_graph` 内部一定会调 `llm.bind_tools(tools)`，所以测试里需要一个微型子类把 `bind_tools` 覆写为 no-op（fake 本来就脚本化回放，绑不绑工具不影响输出）。`test_react.py` 与 `test_react_demo.py` 都用了这个模式。

### 验证
- `uv run pytest tests/unit -v` —— 19 passed（< 1s）
- import 烟测：`from agent_lg.graphs import build_react_graph; from agent_lg.tools import BUILTIN_TOOLS` ok
- 错误路径：`/tmp` 下 `unset LLM_API_KEY` 跑 `get_settings()` 抛 `ConfigError`（不是 `ValidationError`、不是 `SystemExit`）
- 真 LLM（LiteLLM + Claude 4.6 Sonnet）：`uv run python examples/react_demo.py` 实际调 `read_file("README.md")`，给出基于文件内容的中文一句话总结，明确点出"基于 LangGraph 构建的 AI Agent"

## [2026-05-26] Phase 1 step 1 —— LLM 适配层

### 新增
- `src/agent_lg/errors/` —— `AgentError` 基类 + `ConfigError`
- `src/agent_lg/config/` —— `Settings` (pydantic-settings) + `get_settings()` (lru_cache)，env 缺失/非法时抛 `ConfigError` 而非 `ValidationError`
- `src/agent_lg/llm/factory.py` —— `create_chat_model(settings, **overrides) -> BaseChatModel`，**整个项目唯一 `import ChatOpenAI` 的位置**
- `tests/conftest.py` + 9 个单元测试（config 4 个、llm 4 个、example 1 个），全过
- 依赖：`pydantic-settings`（核心）

### 修改
- `examples/hello_graph.py` —— `build_graph(llm=None)` DI 签名；节点改 `async def`，统一走 `await llm.ainvoke(...)`；删 `_make_llm` 与 `sys.exit(1)`，让 `ConfigError` 自然冒泡
- `pyproject.toml` —— 加 `[tool.pytest.ini_options]`：`asyncio_mode = "auto"`、`testpaths = ["tests"]`
- `mydocs/architecture.md` § 核心类型 —— LLM 改为"直接用 `BaseChatModel`，不再包 Protocol"

### 关键设计
- 不包 Protocol：`langchain-core 1.x` 的 `BaseChatModel` 已是事实上的稳定接口，自己再包一层只增加适配税
- DI 签名：`build_graph(llm: BaseChatModel | None = None)` —— 测试时塞 `FakeMessagesListChatModel` 即可，零 monkeypatch、零联网
- ConfigError 不在 example 入口 try-except，让它自然冒泡，traceback 由 rich/Python 默认 handler 处理
- `LLM_TEMPERATURE` 进 `Settings` 但**不进** `.env.example`（避免运维漂移）

### 验证
- `uv run pytest tests/unit -v` —— 9 passed
- `unset LLM_API_KEY; uv run python examples/hello_graph.py` —— 抛 `ConfigError`，traceback 链完整
- 手跑 `examples/hello_graph.py`（带真 key）—— 待用户验

## [2026-05-26] Phase 0 —— 脚手架

### 新增
- `pyproject.toml` —— uv 管理，Python ≥3.11
- 核心依赖：`langgraph`、`langchain-core`、`langchain-openai`、`pydantic`、`python-dotenv`、`rich`
- 开发依赖：`ruff`、`pytest`、`pytest-asyncio`
- `src/agent_lg/` —— 包骨架（占位 `main()`）
- `examples/hello_graph.py` —— 最小 LangGraph + LLM 冒烟测试
- `CLAUDE.md` —— 会话规则
- `docs/{roadmap,todo,changelog,project-structure}.md` —— 公开追踪的文档
- `mydocs/architecture.md` —— 本地不追踪的架构设计文档（`.gitignore` 已加 `mydocs/`）
- `.env.example` —— LLM 凭据模板
- `.gitignore` —— 增补 env 文件、运行时产物、缓存目录、`mydocs/`

### 涉及文件
```
agents-langgraph/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
├── .python-version
├── docs/                 # 追踪
│   ├── changelog.md
│   ├── project-structure.md
│   ├── roadmap.md
│   └── todo.md
├── mydocs/               # 本地不追踪
│   └── architecture.md
├── examples/
│   └── hello_graph.py
├── src/agent_lg/
│   └── __init__.py
└── tests/
```

### 验证
- `uv run python examples/hello_graph.py` 能返回模型回复（需要 `.env` 里设好 `LLM_API_KEY`）
