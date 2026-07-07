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

## MCP 集成

agent-lg 通过 [Model Context Protocol](https://modelcontextprotocol.io) 加载外部工具。用户从 Claude Code / Cursor / Cline 复制配置几乎零改动能用。

### 快速开始

在项目根建 `.agent-lg/mcp.json`（对齐 Claude Code 的 `.mcp.json` 格式，字段完全兼容）：

```json
{
  "mcpServers": {
    "filesystem": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/you/projects"]
    },
    "github": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"}
    }
  }
}
```

启动 REPL：`uv run agent-lg`，banner 会逐 server tick 显示连接状态。

### 配置层级

3 层，优先级 **CLI > project > user**，同名 server 后加载的顶替：

- **User**：`~/.agent-lg/mcp.json`（跨项目共享，如 `github` token 类）
- **Project**：`<repo>/.agent-lg/mcp.json`（本项目专属，如 `filesystem` 的目录参数）
- **CLI**：`agent-lg --mcp-config <path>` 参数（一次性 override）

### 环境变量

`${VAR}` 和 `${VAR:-default}` 语法。未定义变量 → 启动时抛 `ConfigError`（不静默展成空串，避免凭证静默错用）。

### 常用命令

REPL 内：

| 命令 | 说明 |
|---|---|
| `/mcp` | 列所有 server 状态 |
| `/mcp reload [name]` | 重启全部 / 单个 server |
| `/mcp enable <name>` | 撤销运行时禁用（不主动 connect） |
| `/mcp disable <name>` | 运行时禁用（即刻 disconnect） |
| `/mcp logs <name>` | 显示 `logs/mcp/<name>.log` 最后 200 行 |

命令行 flag：

| Flag | 说明 |
|---|---|
| `--no-mcp` | 跳过 MCP 加载（快速启动 / 纯本地任务用） |
| `--mcp-config <path>` | 额外配置文件（覆盖 project / user 配置） |
| `--mcp-debug` | banner 失败消息带日志文件提示，触发详细日志 |

### 相关 env 变量（`.env`）

```dotenv
MCP_ENABLED=true                # 全局开关,等价 --no-mcp 反义
MCP_TIMEOUT_DEFAULT_SEC=60      # tool 调用默认 timeout(秒),per-server 可覆盖
MCP_DEBUG=false                 # verbose 日志
```

### 工具命名

MCP tool 在 LLM 视角走 `mcp__<server>__<original>` 前缀（对齐 Claude Code）。示例：`mcp__filesystem__read_file`。

### 已知限制

- 只支持 Tools（Resources / Prompts / Sampling / Elicitation 第一版不做）
- 只支持 text 内容（image / resource 类型 degrade 成占位文字）
- OAuth 完整流程未支持（用 env `${VAR}` 传 static token 兜底）

设计细节见 `mydocs/specs/2026-07-06-mcp-integration-design.md`。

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
