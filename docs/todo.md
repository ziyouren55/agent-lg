# TODO

> 进行中的任务。完成的条目移到 `changelog.md`。

## 当前

- [ ] 写 Phase 1 架构（用户）—— 在 `mydocs/architecture.md` 里把状态形态、节点边界、取消机制等具体决策填实
- [ ] 决定：`agent-lg` 这个 script 入口先留着还是 Phase 1 有内容了再加？

## 下一步（Phase 1 准备）

- [ ] 在 `src/agent_lg/state/` 里草拟 `AgentState` TypedDict
- [x] 在 `src/agent_lg/llm/` 里草拟 `LLMClient` 工厂 —— 已实现 `create_chat_model`，直接返回 `BaseChatModel`，不包 Protocol
- [ ] 选定前 3 个内置工具，写它们的 spec（暂不实现）

## Backlog

- [ ] 取消机制最终方案（见 `mydocs/architecture.md` § 横切关注点）
- [ ] Logger 选型（stdlib `logging` / structlog / rich.console）
- [ ] 配置加载策略 —— env 与 pyproject 的合并方式
