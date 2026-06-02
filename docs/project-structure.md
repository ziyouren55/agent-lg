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

## 文档分库规则

写新文档前先想：这份文档**别人 clone 仓库时是否需要看到**？

- 需要看到（进度类、结构类、对外约定）→ `docs/`
  - 例：`roadmap.md`、`todo.md`、`changelog.md`、`project-structure.md`
- 只是自己迭代设计的草稿（设计思考、未定稿的架构推演）→ `mydocs/`
  - 例：`architecture.md`

## 源码布局（`src/agent_lg/`）

当前仅有 `__init__.py`（占位）。规划中的子包（**有真实内容时再创建**）：

| 子包       | 职责 |
|-----------|------|
| `llm/`     | LLM 客户端工厂、prompt 模板。`providers.py` 是 provider 注册表（每个 key 对应一组 `{ChatXxx 类, 是否需要 base_url, client_protocol}` 元数据），`factory.py` 按注册表分发 + 提供 `resolve_client_protocol` helper |
| `state/`   | TypedDict 状态 schema + reducer |
| `graphs/`  | 各推理模式的图工厂 |
| `nodes/`   | 节点函数（按职责分组，不按图分组） |
| `tools/`   | ToolRegistry、ToolSpec、内置工具、MCP bridge |
| `context/` | ContextBuilder —— 显式管理上下文与 token 预算 |
| `memory/`  | working / episodic / semantic 记忆 |
| `errors/`  | 类型化异常 + 分类器 |
| `events/`  | 事件类型（可能是 LangGraph stream events 的包装） |
| `config/`  | 配置加载 |
| `utils/`   | logger、路径处理、async helper |

## 约定

- 一个模块一个概念，不要堆 `helpers.py` 杂物
- API 稳定之前，`__init__.py` 不做 re-export，让 import 显式
- `examples/` 的文件给人从上到下读，可读性优先于抽象
- `tests/` 镜像 `src/agent_lg/` 结构：`tests/unit/llm/test_client.py` 对应 `src/agent_lg/llm/client.py`
