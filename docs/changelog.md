# 变更记录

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
