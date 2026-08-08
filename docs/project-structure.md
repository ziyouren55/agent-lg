# 项目结构

> 项目目录的权威说明。每次新增顶层目录或 `src/agent_lg/` 子包时同步更新。

## 顶层

| 路径                | 用途                                                                  |
|---------------------|-----------------------------------------------------------------------|
| `pyproject.toml`    | uv 管理的依赖、项目元信息、构建配置                                   |
| `uv.lock`           | 锁定的依赖版本 —— 提交到仓库                                          |
| `.python-version`   | uv 据此选择解释器                                                     |
| `.env.example`      | `.env` 模板（真实凭据永不提交）                                       |
| `CLAUDE.md`         | Claude Code 会话规则                                                  |
| `README.md`         | 面向人的项目介绍与快速开始                                            |
| `src/agent_lg/`     | 包源码 —— 详见下方"源码布局"                                         |
| `examples/`         | 可直接运行的 demo。每个文件应自成一体，`uv run python examples/<file>.py` 即可跑 |
| `tests/`            | `unit/`、`integration/`、`e2e/`（后续按需创建）                       |
| `docs/`             | **git 追踪**的文档：路线图、todo、变更记录、项目结构说明              |
| `mydocs/`           | **本地不追踪**的文档：架构推演、设计草稿、个人 notes（已加 .gitignore）|
| `evals/`            | RAG 评测资产与产物。`evals/datasets/`（**git 追踪**，各命名数据集子目录含 manifest.json / queries.jsonl / qrels.jsonl）；`evals/runs/`（**本地不追踪**，每次 cli 运行的 history.jsonl + detail JSON，已加 .gitignore）|

## 文档分库规则

写新文档前先想：这份文档**别人 clone 仓库时是否需要看到**？

- 需要看到（进度类、结构类、对外约定）→ `docs/`
  - 例：`roadmap.md`、`todo.md`、`changelog.md`、`project-structure.md`
- 只是自己迭代设计的草稿（设计思考、未定稿的架构推演）→ `mydocs/`
  - 例：`architecture.md`

## 源码布局（`src/agent_lg/`）

当前 14 个子包，按"通用核心 → 工具/集成 → 入口/壳层"分层。**核心层（`graphs/` / `prompts/` / `tools/` / `transcript/`）禁止引入领域专用字段或硬编码**——见 `docs/todo.md` 末尾的"基础型 Agent 红线"章节。

| 子包                  | 职责                                                                                                          |
|----------------------|---------------------------------------------------------------------------------------------------------------|
| `archive/`           | Transcript JSONL 旁路归档（每 thread 一文件 + sessions.json 索引）。`writer.py` 内部 `_last_id` 水位差量追加，**只读旁路视图**，失败仅 warn 不影响 agent 流 |
| `cli/`               | 命令行壳层。`main.py` argparse 入口；`oneshot.py` 单轮模式；`repl.py` 交互模式；`render.py` `Renderer` Protocol + dispatcher；`slash.py` 斜杠命令注册表（`/exit` / `/clear` / `/help` / `/debug` / `/compact` / `/rag-build`）；`slash_context.py` `SlashContext` Protocol（解耦 Repl 类型，tui 的 `AgentTuiApp` 实现同一契约）；`input_source.py` + `stdin_source.py` 输入抽象；`subagent_assembly.py` shim（真实现已迁 `runtime/subagent_assembly.py`） |
| `compaction/`        | 上下文压缩。`policy.py::should_compact` 触发判定 + `pick_split_point`；`runner.py::compact_transcript` 跑摘要 LLM；`prompt.py` 摘要模板；`estimate.py::estimate_chars` 字符预算 |
| `config/`            | `settings.py` —— pydantic-settings 单一入口，读 `.env`。涵盖 LLM / 工具 timeout / compact / archive / reflect 全部配置字段 |
| `context/`           | 上下文裁剪。`prune.py::prune_for_llm` 纯函数 + `state.prune_events`，触发于接近 recursion limit |
| `errors/`            | 类型化异常。`types.py` 定义 `AgentError` / `ToolError` / `ConfigError` 等                                       |
| `evals/`             | RAG 评测基线子系统（消费 `agent_lg.rag`，不反向依赖）。`models.py` 数据集内存模型（`Dataset`/`Query`/`Qrel`/`MatchMode`，qrels 式命中判定）；`dataset.py` `identifier` 标识规约 + `load_dataset`；`metrics.py` 四指标纯函数（`recall_at_k` / `precision_at_k` / `mrr` / `ndcg_at_k`）；`retrieval.py` A 层编排（`run_retrieval`，`search_fn` 注入，宏均聚合）；`report.py` history append-only 读写 + `write_detail` + `render_diff` 涨跌箭头；`ragas_eval.py` B 层（`build_samples` + `run_ragas`，`evaluate_fn` 注入）；`cli.py` `retrieval` / `ragas` 子命令（`python -m agent_lg.evals`）；`__init__.py` 公开 A 层 API（17 个名字），ragas 相关不在顶层导出 |
| `graphs/`            | LangGraph 图工厂 + 状态。`state.py::ReactState`（`transcript: list[Part]` + reflection / prune events）；`react.py::build_react_graph` ReAct 拓扑；`reflection/` 子包（`node.py` / `policy.py` / `schema.py`） |
| `llm/`               | LLM 客户端层。`providers.py` 注册表（每 key 对应 `{chat_class_path, needs_base_url, client_protocol}`）；`factory.py::create_chat_model` 按注册表分发；`client.py::LLMClient` 协议层抽象；`transport.py` HTTPX/AsyncOpenAI 共享 transport；`compat/anthropic.py` Anthropic-specific 协议适配 |
| `memory/`            | 长期记忆子系统（跨会话偏好/事实沉淀）。`paths.py` 路径解析(`.agent-lg/memory/`、CLAUDE.md、MEMORY.md 索引)；`models.py` pydantic 数据模型(MemoryEntry/MemoryType)；`store.py` MemoryStore(frontmatter+flock 读写+索引)；`recall.py` recall_memories 召回选择器(Top-K+freshness 告警)；`system_prompt.py` build_memory_system_suffix 两级注入(system + messages 尾)；`prompts.py` 四段式提炼判据 prompt + REMEMBER_TOOL_GUIDANCE；`graph.py` memory graph(extract+write,独立编译,不 import graphs/)；`cursor.py` CursorStore per-thread 提炼水位(原子写)；`scheduler.py` MemoryExtractionScheduler single-flight fire-and-forget；`assembly.py` 中央装配层(build_memory_components / run_turn_with_memory,接 CLI repl+oneshot;web 接线延期)。**分层红线**:`graphs/` 不 import `memory/`；`memory/` 不反向依赖 `graphs/`，通过 Callable provider 注入 |
| `prompts/`           | 系统 prompt 模板。`react.py` ReAct 主 prompt（当前偏 code agent，但文件可替换） |
| `rag/`               | RAG 内核（**不耦合工具层**）。分层：`models.py::RetrievedChunk`（结构化检索结果，`score` 字段统一为相似度方向——越大越近）；`embedding.py::Embedder`/`OpenAIEmbedder`（embedding 适配层）；`store.py::VectorStore`/`ChromaStore`/`QdrantStore`（纯向量库双后端，`RAG_STORE_BACKEND=chroma|qdrant` 切换；embedding 在外算好传入，只走 by-vector 方法；score 方向契约：Qdrant cosine 原样返、Chroma distance 转相似度；`MetadataFilter{source_prefix,section_prefix}` 过滤契约 + query 支持 `where` 下推（source/section 前缀，两后端各译 `$contains` / `MatchValue`，配 payload keyword index）；`pipeline.py::Retriever`（单阶段真管线，留重写/重排插点）；`service.py::build_store`/`build_retriever`（集中装配工厂，`store_backend` 字段分发 ChromaStore/QdrantStore，切 DB/embedding 唯一开关点）；`search.py::search` + `python -m agent_lg.rag.search`（检索入口 + 独立 CLI）；`settings.py::RagSettings`（embedding 凭证独立于 LLMSettings，新增 `store_backend`/`qdrant_path`/`qdrant_url`/`qdrant_collection` 字段）；`tokenizer.py::count_tokens`（rag 自包含 cl100k_base token 计量）；`metadata.py::path_prefixes/section_prefixes`（层级路径拆 tag，元数据过滤下推用）；`parse/`（解析层：Parser Protocol + Block/ParsedDocument 中间形态 + MarkdownParser/TextParser）；`split/`（切分层：Splitter Protocol + BlockAwareSplitter 结构感知按 token 切分）；`splitter.py::Chunk`（可索引片段契约 dataclass）；`indexer.py::build_index`（chunk_id 哈希 + `store.existing_ids()` 做增量 diff，复用 service 装配显式 embed）；`build.py` argparse 入口 `python -m agent_lg.rag.build`。**web 检索视窗**（消费 `search()`）另见 `web/rag_app.py::create_rag_app`（独立 FastAPI，不装 agent）+ `web/rag_routes.py`（`POST /api/rag/search`）+ 前端 `frontend/rag.html`（vite 多页面 entry，`agent-lg rag-web` 起） |
| `runtime/`           | 前端无关的运行时。`turn.py::run_turn` 单轮调度（CLI oneshot + REPL 共用）；`cancellation.py::CancellationToken` ContextVar 注入 + sentinel 兜底；`checkpoint.py` checkpoint 序列化 helper；`assembly.py::build_agent_runtime` 前端无关全装配 helper（MCP/memory/subagent/archive，repl 与 tui 共用）；`subagent_assembly.py::assemble_subagent_tool`（从 cli/ 迁入，cli/subagent_assembly.py 为向后兼容 shim） |
| `tools/`             | 工具层。`registry.py` `ToolSource` Protocol + `ToolRegistry` + `BuiltinSource` + `RagSource`；`wrap.py::wrap_tools` 入口 token 检查 + timeout + 审批关口；`assembly.py::assemble_tools` 共享装配；`doc_search.py` / `filesystem.py`（read_file/write_file/glob_search/ls）/ `edit.py`（edit_file/multi_edit，old/new 字面替换 + 原子批量，共享 `_apply_edit` 引擎）/ `grep.py`（grep_search，rg 优先 + Python 回退）/ `shell.py`（run_shell）/ `task_write.py` / `web_search.py` 内置工具 |
| `transcript/`        | 消息流分层（事实层）。`parts.py` 6 种 Part 类型（`UserText` / `AssistantText` / `ToolCall` / `ToolResult` / `StepStart` / `StepFinish` / `Compaction`）；`transcript.py::derive_for_llm`（含 `ensure_protocol_legal` 孤儿 tool_calls 修补）+ `derive_for_reflect` + `parts_to_messages`；`emit.py::messages_to_parts` 反向（cancel 兜底）；`_internal.py` 私有 helper |
| `tui/`               | Textual 全屏入口壳层（第三入口平级 cli/web）。`app.py` AgentTuiApp 本体 + `run_tui` 启动；`runtime.py` build_tui_runtime 全装配（MCP/memory/subagent/archive，经 `runtime/assembly.py::build_agent_runtime`）；`event_sink.py` TuiEventSink astream_events→widget 渲染契约 + `_extract_text_delta`；`widgets.py` UserMessage / ToolCallLine 会话区 widget；`slash_bridge.py` `_TuiSlashConsole` 适配器（slash handler 的 rich 输出→Textual widget）；`completion.py` `TuiAutoComplete`（`textual-autocomplete` 子类，重写 `get_search_string` 修正 `/`+`@` 匹配）+ `make_tui_candidates` 候选源（slash 命令 + `@` 文件路径） |
| `utils/`             | 通用工具。`event_log.py` 调试用事件日志 helper                                                                |

### 子包间依赖方向

```
cli/ → runtime/ → graphs/ → {transcript/, llm/, tools/, compaction/, context/}
web/                             ↑
tui/                         prompts/, errors/, config/
                                 ↓
                             archive/ （旁路，只 listen，不影响主流）
                             rag/ （独立内核，tools/ 通过 RagSource 按需挂载）
                             memory/ （长期记忆，通过 Callable provider 注入 graphs/；assembly 层接 cli/）
                             evals/ （消费 rag/，不被核心层依赖）
```

**入口壳层**：`cli/`（pt REPL）/ `web/`（FastAPI）/ `tui/`（Textual 全屏）三个平级，各自管自己的启动和事件循环，最小装配到 runtime.run_turn / runtime.run_agent_stream，复用同一份 graphs/ 核心。

**红线**：`graphs/` 不能 import 具体工具（工具通过 `tools` 参数注入）；`tools/` 不能 import `graphs/` 或 `cli/`；`rag/` 内核不依赖 `tools/`，被 `tools/registry.py::RagSource` 反向消费。

## 约定

- 一个模块一个概念，不要堆 `helpers.py` 杂物
- API 稳定之前，`__init__.py` 不做 re-export，让 import 显式
- `examples/` 的文件给人从上到下读，可读性优先于抽象
- `tests/` 镜像 `src/agent_lg/` 结构：`tests/unit/llm/test_client.py` 对应 `src/agent_lg/llm/client.py`
