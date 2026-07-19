# 路线图

> 活文档。写"现在在哪、下一步往哪走",不写已完成的实施细节——那些在 `changelog.md`(按时间倒序,权威)。
> 完成一个方向后,这里只留一句话指针,细节归 changelog。

## 当前状态(2026-07-19)

Agent 核心主线(ReAct 循环 / reflection / subagent 委派 / 上下文压缩 / 消息流分层)已完成;
三种壳(CLI / Web)+ 工具生态(内置 / RAG / MCP / Skill)+ 工具执行人工审批 + 长期记忆(跨会话 MVP)已落地。
项目从"脚手架"进入"能力完备、按需深化"阶段——没有强制的下一 phase,按真实需求挑方向做。

**下一步候选(按当前判断的优先级,施工前先 brainstorm 出 spec)**:
1. **RAG hybrid 检索**(BM25 + 向量 RRF 融合)——真实问法 baseline 召回天花板低(纯 md OFF recall@5 仅 0.50、rerank 后 0.68),BM25 补术语鸿沟预期比问题重写更有效,`rrf_fuse` 纯函数已就位。路线待定(rank_bm25 vs qdrant 原生 sparse)。
2. **reflect 节点去留决策**——当前"暂时切断"(连线断、代码留)。`_repeated_tool_args`/`_consecutive_tool_failures` 两规则在交互式使用下会误触发(复现坐实)。三条路:彻底移除 / 保持切断 / 改按调用结果过滤 repeated 统计。
3. **excel 文件类型支持**——复用"parser 收路径"入口,加 excel parser。核心取舍见 `mydocs/notes/2026-07-18-rag-xlsx-parser.md`(保结构 vs 压平、多 sheet 切法、库选型),MVP 应大幅裁剪。
4. **记忆分层深化**(ContextBuilder / NoteTool / working·episodic,见下"未来方向")——跨会话 semantic-ish MVP 已落地;working/episodic 上下文预算分层仍未动。触发:长程任务真需要跨轮/跨 thread 记忆时。

## 已完成的能力(细节见 changelog,此处只留地图)

**Agent 核心**
- ReAct 循环:LLM + 工具表 + InMemorySaver + CLI 入口(Phase 1)
- Reflection 节点:final-time 复审(Phase 2A)。**注:2026-07-19 起连线暂时切断,待去留决策**
- Subagent / Task 委派:`spawn_subagent` worker(独立上下文/工具白名单/取消级联),内置 researcher(Phase 2B)
- 递归续杯 + `/recursion` slash(Phase 2A.2)

**上下文工程**(原 Phase 3 大部分已提前落地)
- prune-context:接近 recursion limit 时裁剪(Phase 2A)
- 消息流分层 + Part 化:transcript(事实流)+ derive_for_llm(协议投影)
- Compact 压缩:超阈值自动 + `/compact` 手动
- 上下文组装内聚:base_state_fields 单一权威 + archive Store 化 + 投影去污染(2026-07-16)

**壳层**
- CLI:oneshot + REPL(Ctrl+C 双击退出 / 任务期取消 / 折叠面板 / Resume 跨进程会话恢复)
- Web:`agent-lg web` FastAPI+SSE 类 gpt 对话(vite+vue),web↔CLI 共享 archive 会话(Web 壳 Phase 1)
- InputSource / Renderer Protocol + runtime 上提(前端无关内核,为多形态铺路)

**工具生态**
- ToolRegistry + ToolSource + wrap_tool 运行时纪律(token 检查 + timeout + 审批关口)
- 内置工具(代码 agent 核心):read_file/write_file/glob_search + edit_file/multi_edit(局部字面替换 + 原子批量) + grep_search(rg 优先 + Python 回退内容检索) + ls(单层列目录) + run_shell/web_search/task_write(2026-07-19 补齐编辑/检索/列举三缺口)
- 工具执行人工审批系统(2026-07-19):三档 allow/ask/deny + safety_check + CLI stdin 审批(MVP)
- MCP 集成:`McpManager` + stdio server,CLI/Web 双支持(anyio lifecycle task 根治同-task 契约)
- Skill 系统:`SKILL.md` 渐进披露 + 元工具 + `/skill` slash,兼容 `.claude/skills/`
- RAG:内核(embedding/store 双后端 Chroma+Qdrant/pipeline/service)+ parse/split 分层(md/txt/docx/pdf)+ 元数据过滤 + rerank + 查询重写(默认关)+ 评测子系统(A 层确定性 + B 层 ragas)+ 独立检索 web 视窗

**长期记忆(跨会话 MVP,2026-07-19)**
- 跨会话偏好/事实沉淀:remember 工具(路1 主动记)+ memory graph 后台提炼(路2 fire-and-forget)+ recall 召回选择器 Top-K + 两级 system 注入(CLAUDE.md+MEMORY.md 索引进 system;正文进 messages 尾)+ single-flight scheduler + cursor 水位。CLI repl+oneshot 已接通;web 接线延期。详见 changelog 2026-07-19。ContextBuilder / NoteTool / working·episodic 上下文预算分层仍**未动**

## 未来方向(触发式,非排期)

**记忆分层(Phase 3 未动部分)**。跨会话偏好/事实沉淀(semantic-ish MVP)已落地(见上方已完成能力)。仍未动的部分参考 hello-agents 第 9 章:
- ContextBuilder:按预算挑选 + 压缩,不再全量 messages
- NoteTool:agent 主动记结构化 note,回看 note 而非原始 messages
- Memory 分层:working(本轮)/ episodic(跨轮同 thread)——跨 thread semantic 已有基础但仍需 embedding + vector store 深化
- Subagent 摘要规范:worker 返主 agent 的摘要怎么写(Phase 2B 与记忆的联动点)

**Web 壳 Phase 2**(独立 spec→plan)。后台续跑(切走不中断):channel 多订阅 broadcaster + from_seq 回放、SessionRuntime(active/channels/tokens 三表)、routes 拆 fire-and-forget + 订阅回放 + abort、cancel 语义反转(断连不停只 abort 停)。不改帧协议/前端渲染/sse 翻译。触发:用户真需要"切走 tab 任务继续跑"。

**权限审批深化**(MVP 已落,均已铺路)。web 审批(复用 PendingApprovals 注册表,只换 transport)、subagent 权限纯收窄、规则配置分层持久化、PermissionMode(plan/acceptEdits/bypass)。

**前端形态扩展**。TUI(Textual,窗口 reflow / 分区布局 / 自定义键位,Rich 榨干后再上)。Web 超越终端(Mermaid / 可点击 trace / 多人共享,前置:持久化 checkpointer + session 维度 thread_id 管理)。

**其它工具/RAG 深化**(见 todo.md backlog):excel/老格式文件类型、duretrieval 外部集 sweep、rewrite 高级策略、agent 轨迹评测选型(deepeval + LangSmith)、Logger 选型。

## 待决设计问题

- **状态持久化时机**:`InMemorySaver` 何时换 SQLite/Postgres checkpointer?Web 化多 session 时绕不开;CLI 单进程现在不痛。
- **reflect 去留**:见上"下一步候选 2"。
- **记忆分层的边界**:working/episodic/semantic 三层各存什么、何时晋升/遗忘——做前 brainstorm。

## 不做的事(已论证砍掉)

- 多推理模式(react/plan/research 三独立图):task_write + reflection + subagent 三件套覆盖。真出现"必须独立编译一张图"再重启。
- Plan-Exec 固化范式:task_write 已是弱化实现,边做边规划比固化 plan 更适合任务不确定性。

> 详细架构推演见 `mydocs/architecture.md`(本地不追踪)。
