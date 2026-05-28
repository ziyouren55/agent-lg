# agent-lg

一个**以代码能力为主、也能担任通用任务**的 Agent，基于 **LangGraph** 构建。设计哲学受 Claude Code 启发，但在上下文工程、工具编排、多模式推理等方向上有自己的取舍。

> 当前状态：脚手架阶段。核心架构正在设计中——见 `docs/`。

## 快速开始

```bash
# 1. 安装依赖（uv 管理）
uv sync

# 2. 复制环境模板，填上 LLM 凭据
cp .env.example .env
# 编辑 .env：LLM_API_KEY、LLM_BASE_URL、LLM_MODEL_ID

# 3. 验证环境
uv run python examples/hello_graph.py
```

如果 `hello_graph.py` 打印出模型回复，说明环境就绪。

## 平台支持

- **macOS / Linux**：一等公民，全部功能（含 REPL 跨轮 Ctrl+C 取消）经过测试
- **Windows**：oneshot 模式（`agent-lg "prompt..."`）可用；REPL 模式未经测试
  - 推荐：通过 WSL 使用，效果等同 Linux
  - 直接 Windows 启动 REPL 仍可工作，但任务期反复 Ctrl+C 可能出 traceback
- **WSL**：等同 Linux，无任何限制

## 目录结构

```
agents-langgraph/
├── src/agent_lg/        # 包源码（当前仅占位）
├── examples/            # 可直接运行的示例 —— 从这里入手
│   └── hello_graph.py   # 最小 LangGraph + LLM 冒烟测试
├── docs/                # 设计文档（git 追踪：roadmap / todo / changelog / project-structure）
├── mydocs/              # 本地不追踪的设计草稿（架构推演、个人 notes）
├── tests/               # pytest 测试（后续添加）
├── CLAUDE.md            # Claude Code 会话规则
├── pyproject.toml       # uv 管理的依赖
└── .env.example         # LLM 凭据模板
```

## 技术栈

| 维度          | 选型                                  |
|---------------|---------------------------------------|
| 语言          | Python 3.11+                          |
| 包管理        | uv                                    |
| 图运行时      | LangGraph                             |
| LLM 客户端    | langchain-openai（OpenAI 兼容协议）   |
| 数据校验      | pydantic v2                           |
| CLI 输出      | rich                                  |
| Lint / 格式化 | ruff                                  |
| 测试          | pytest, pytest-asyncio                |

## 参考项目

兄弟目录下两个项目可作参考（都不是基类，本项目独立设计）：

- `../agent-test` —— TS 写的深度研究 Agent。可借鉴：ToolRegistry + MCP、EventBus、AbortSignal 传递、错误分类、多模式推理（react / plan / research）。
- `../hello-agents` —— 配套书的示例。第 6 章有 LangGraph 对话系统；第 9 章（ContextBuilder + NoteTool + TerminalTool）是离"代码型长程 Agent"最近的章节。
