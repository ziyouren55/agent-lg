# 变更记录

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
