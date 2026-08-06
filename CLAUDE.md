# agent-lg —— Claude Code 会话规则

## 每次新会话先读这些

开始任何任务前，先读以下文件了解项目当前状态。**`docs/` 是公开追踪的文档，`mydocs/` 是本地不追踪的设计思考——两者都要读**：

1. `docs/roadmap.md` —— 整体路线图与当前阶段
2. `mydocs/architecture.md` —— 架构设计与模块边界（**本地，不追踪**）
3. `docs/todo.md` —— 当前待办
4. `docs/changelog.md` —— 已完成的工作（完成里程碑后追加记录）
5. `docs/project-structure.md` —— 项目结构与各模块职责

## 文档分库说明

| 目录        | 是否 git 追踪 | 放什么                                                      |
| ----------- | ------------- | ----------------------------------------------------------- |
| `docs/`   | ✅ 追踪       | 进度类、结构类：roadmap、todo、changelog、project-structure |
| `mydocs/` | ❌ 本地不追踪 | 设计思考、架构推演、个人 notes：architecture 等             |

写新文档前先想：这个东西**别人 clone 仓库时是否需要看到**？需要 → `docs/`；只是我自己迭代设计的草稿 → `mydocs/`。

## 项目概述

一个以代码能力为主、也能担任通用任务的 Agent，基于 **LangGraph** 构建。在精神上对标 Claude Code，但在设计上有自己的取舍。当前处于脚手架阶段，核心架构正在设计中。

## 技术栈

| 维度          | 选型                                        |
| ------------- | ------------------------------------------- |
| 语言          | Python 3.11+                                |
| 包管理        | uv（`uv add` / `uv sync` / `uv run`） |
| 图运行时      | LangGraph                                   |
| LLM 客户端    | langchain-openai（OpenAI 兼容协议）         |
| 数据校验      | pydantic v2                                 |
| 测试          | pytest + pytest-asyncio                     |
| Lint / 格式化 | ruff                                        |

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
- E2E 测试：真实 LLM，用 `E2E=true` 环境变量门控，默认跳过
- 日常 `uv run pytest` 跑单元 + 集成；`E2E=true uv run pytest tests/e2e` 跑 E2E

### 三条红线（防"全绿骗过 review"的虚假测试，2026-07-15 立）

历史上多次踩坑"非单元测试全绿但测不出真实 bug"，根因统一是**被 mock/绕过的那一层恰好是被测契约**。因此定三条硬红线（审计依据 `mydocs/problems/2026-07-14-fake-test-audit.md`）：

1. **禁止 mock 掉被测层本身**：测试声称验证的契约，不能落在被它 mock/monkeypatch/空壳掉的那层里（那样 bug 恰好藏在被换掉的层里，永远测不出）。`mock LLM` 是项目允许的边界；但若被 mock 的正是被测契约（如 monkeypatch `run_agent_stream` 来"验证"它内部行为），就是虚假测试。
2. **E2E 不许空壳 + syscall 抄近路**：E2E 的触发通路必须匹配真实用户/真实运行时行为。例：终端 Ctrl+C 空闲期走 pt raw-mode 的 `\x03` 字节（用真 pty 写），不能用 `os.kill(pid, SIGINT)` 直发信号抄近路（那是任务期通路，绕过空闲期 binding 层）。App/依赖也不能全用空壳替身。
3. **缺环境不许静默 skip**：靠 `skipif(缺 npx/dist/key)` 静默跳过 = "写了不跑"，比断言弱更隐蔽。缺依赖时改 `xfail(strict=True)` 或专门 CI job 保证至少一处真跑，别让整条测试在常规 CI 里从不执行。

### 测试禁止污染全局环境（2026-08-06 立）

改环境变量只用 `monkeypatch.setenv/delenv`（用完自动回滚），**禁止 `os.environ[...] = ...` / `os.environ.setdefault(...)` 直写**——它们不回滚，会跨测试泄漏。历史踩坑：`tests/unit/mcp/test_manager.py` 模块级 `os.environ.setdefault("LLM_API_PROVIDER", "anthropic")` 泄漏进程环境，与后续测试的 `LLM_MODEL_PROVIDER=openai` 撞 `Settings` 一致性 validator，表现为顺序敏感、时灵时不灵的 `ConfigError`（40+ 测试假失败，与被测代码无关）。构造测试用 `Settings` 时优先传 `_env_file=None` + 显式字段参数（`populate_by_name`），别让仓库 `.env` 的真实值漏进来使测试结果依赖本机 `.env` 内容。


## 变更记录纪律

每完成一个里程碑：

1. 在 `docs/changelog.md` 追加一条（日期 + 变更内容 + 涉及文件）
2. 在 `docs/todo.md` 勾掉对应任务，并补充下一步

## 邻居项目（只读参考）

- `../agent-test` —— TS 深度研究 Agent。值得借鉴的模式：ToolRegistry、EventBus、AbortSignal、多模式推理、错误分类。**不要复制代码，只吸收思路**。
- `../hello-agents` —— 配套书示例。第 6 章 LangGraph 基础 demo；第 9 章（ContextBuilder + NoteTool + TerminalTool）是最贴近"代码型长程 Agent"的实现。
- `../opencode` —— 优秀的开源code agent。**不要复制代码，只吸收思路**。

## 工作原则

- **想清楚再写**：明确说出假设和取舍，不确定就问，别瞎猜
- **简单优先**：解决问题的最少代码量，不预留没人提需求的灵活性
- **手术式修改**：只动任务要求的地方，不顺手 refactor
- **先定义"完成"**：动手前说清楚怎么验证
- 在构建一个新的模块的时候，应该同时思考后续的工作，思考目前的实践是否易于拓展，是否能够在后期重构的时候方便替换和测试
- 设计的时候尽可能的分层分模块，让项目的结构清晰，不要胡成一团，尽量**不要为了快速实现的方便而节省架构上的设计**，故意做一个非常小的实现，导致后期又要推到重来或者撞到问题
- 在完成一个主要的分支开发之后可能会存在的一些bug情况，也是要注意减少打补丁，尽可能地从根源解决问题，尽可能地在本模块或者在本层内完成这个问题的解决，而不要牵扯到其他层，除非说这是一个大的架构转向