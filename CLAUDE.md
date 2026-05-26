# agent-lg —— Claude Code 会话规则

## 每次新会话先读这些

开始任何任务前，先读以下文件了解项目当前状态。**`docs/` 是公开追踪的文档，`mydocs/` 是本地不追踪的设计思考——两者都要读**：

1. `docs/roadmap.md` —— 整体路线图与当前阶段
2. `mydocs/architecture.md` —— 架构设计与模块边界（**本地，不追踪**）
3. `docs/todo.md` —— 当前待办
4. `docs/changelog.md` —— 已完成的工作（完成里程碑后追加记录）
5. `docs/project-structure.md` —— 项目结构与各模块职责

## 文档分库说明

| 目录       | 是否 git 追踪 | 放什么                                                       |
|------------|---------------|--------------------------------------------------------------|
| `docs/`    | ✅ 追踪       | 进度类、结构类：roadmap、todo、changelog、project-structure |
| `mydocs/`  | ❌ 本地不追踪 | 设计思考、架构推演、个人 notes：architecture 等             |

写新文档前先想：这个东西**别人 clone 仓库时是否需要看到**？需要 → `docs/`；只是我自己迭代设计的草稿 → `mydocs/`。

## 项目概述

一个以代码能力为主、也能担任通用任务的 Agent，基于 **LangGraph** 构建。在精神上对标 Claude Code，但在设计上有自己的取舍。当前处于脚手架阶段，核心架构正在设计中。

## 技术栈

| 维度          | 选型                                  |
|---------------|---------------------------------------|
| 语言          | Python 3.11+                          |
| 包管理        | uv（`uv add` / `uv sync` / `uv run`） |
| 图运行时      | LangGraph                             |
| LLM 客户端    | langchain-openai（OpenAI 兼容协议）   |
| 数据校验      | pydantic v2                           |
| 测试          | pytest + pytest-asyncio               |
| Lint / 格式化 | ruff                                  |

## 编码规范

- 所有公开函数加类型注解，避免 `Any`，结构化数据优先用 pydantic 模型
- LLM 调用与工具执行用 async I/O，**不要同步与异步混用**
- 不要 `print()` 打日志——用项目 logger（后续放在 `src/agent_lg/utils/`）
- 错误处理：异常类型集中定义在 `src/agent_lg/errors/`，不要裸 `raise Exception(...)`
- 工具必须经由统一的 `ToolRegistry`（规划中）注册，不要在图节点里直接 import 具体工具
- LLM 调用走单一工厂（`src/agent_lg/llm/`），不要在节点代码里 `from langchain_openai import ChatOpenAI`
- 取消机制：所有长耗时节点和工具必须接受并检查取消信号（具体方案待定——倾向于 LangGraph 的 interrupt 机制 + 注入 token）

## LangGraph 约定

- 状态用 `TypedDict` + `Annotated[..., reducer]`，reducer 显式声明
- 图编译写在工厂函数里，**不要在模块 import 时编译**——测试时通过工厂注入 fake LLM
- 开发用 `InMemorySaver`，后续切持久化 checkpointer
- **绝不在节点里调 `app.invoke`**——会引发再入 bug。需要嵌套图就用 subgraph（`graph.compile().as_node()`）

## 测试

- 单元测试：mock LLM 客户端，跑真实图连线
- 集成测试：真实图 + 真实工具 + mock 外部网络
- E2E 测试（后续）：真实 LLM，用 `E2E=true` 环境变量门控，默认跳过
- 日常 `uv run pytest` 跑单元 + 集成；`E2E=true uv run pytest tests/e2e` 跑 E2E

## 变更记录纪律

每完成一个里程碑：
1. 在 `docs/changelog.md` 追加一条（日期 + 变更内容 + 涉及文件）
2. 在 `docs/todo.md` 勾掉对应任务，并补充下一步

## 邻居项目（只读参考）

- `../agent-test` —— TS 深度研究 Agent。值得借鉴的模式：ToolRegistry、EventBus、AbortSignal、多模式推理、错误分类。**不要复制代码，只吸收思路**。
- `../hello-agents` —— 配套书示例。第 6 章 LangGraph 基础 demo；第 9 章（ContextBuilder + NoteTool + TerminalTool）是最贴近"代码型长程 Agent"的实现。

## 工作原则

- **想清楚再写**：明确说出假设和取舍，不确定就问，别瞎猜
- **简单优先**：解决问题的最少代码量，不预留没人提需求的灵活性
- **手术式修改**：只动任务要求的地方，不顺手 refactor
- **先定义"完成"**：动手前说清楚怎么验证
