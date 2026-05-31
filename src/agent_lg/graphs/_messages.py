"""调 LLM 前的 messages 形态归一。

为什么要有这层：Anthropic 协议对 conversation 形态有严格约束，违反任意一条
都会立刻 400：

  契约 1: 每个 AIMessage(tool_calls=[id1, id2, ...]) 后面必须紧跟齐对应
          tool_call_id 的 ToolMessage。任何 id 缺对应 ToolMessage 都报
          "tool_use ids were found without tool_result blocks"。
  契约 2: conversation 必须以 user-side message 结尾（HumanMessage /
          ToolMessage），否则报 "model does not support assistant message
          prefill"（OpenAI 协议宽松不要求，OpenAI→Anthropic 网关时冒上来）。

但 LangGraph 的 state["messages"] 同时承担三个角色：协议层 / 节点 IPC /
用户日志，三者不变量打架——任何中断（GraphRecursionError、未来的 Ctrl-C、
工具异常未捕获）都会留下"残缺尾巴"违反契约 1；reflect 节点合法 return
末尾 AIMessage 违反契约 2。

修法（hotfix B 阶段）：所有调 LLM 的节点入口先过 `normalize_for_anthropic`，
集中处理两个契约的修复。这是临时止血——根治方案见 task #24（消息流分层
+ Part 化，参考 opencode SessionLegacy / ModelMessage 双体系）。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

_CONTINUATION_PROMPT = "请基于上述对话继续。"
_ORPHAN_TOOL_RESULT = "[工具调用未执行：本轮被中止]"


def normalize_for_anthropic(messages: list[BaseMessage]) -> list[BaseMessage]:
    """归一 messages 到 Anthropic 协议合法形态。返回新列表，不就地修改入参。

    步骤（顺序敏感）：
    1. repair_orphan_tool_calls：补齐契约 1（孤儿 tool_calls 合成 fake
       ToolMessage 占位）
    2. ensure_user_terminal：补齐契约 2（末尾不是 Human/Tool 时追加占位
       HumanMessage）

    步骤 1 必须在步骤 2 之前——补完孤儿后末尾若是 ToolMessage（合法），
    就不需要再追加 HumanMessage 占位。

    幂等性：合法形态原样返回（is 不一定相等，但内容等价）。
    """
    if not messages:
        return messages
    repaired = repair_orphan_tool_calls(messages)
    return ensure_user_terminal(repaired)


def repair_orphan_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
    """扫描 messages，给每个孤儿 tool_call 合成 fake ToolMessage 占位。

    "孤儿"定义：AIMessage(tool_calls=[id1, id2, ...]) 紧接着的"工具响应窗口"
    里，没有 tool_call_id == idN 的 ToolMessage。

    "工具响应窗口"指紧跟在 AIMessage 后面、由 ToolMessage 组成的连续段；
    遇到非 ToolMessage（下一条 AIMessage / HumanMessage / SystemMessage）
    就关闭窗口，剩下没匹配上的 id 全是孤儿。

    合成的 fake ToolMessage：status="error"，content 写明"工具未执行"，
    name 用 tool_call 的 name（让 LLM 看清是哪个工具断了）。

    返回新列表；原列表不动。合法 messages 走过来直接 return 原对象（不做
    无效拷贝），保证幂等场景下 `is` 不变。
    """
    if not _has_orphan_tool_calls(messages):
        return messages
    result: list[BaseMessage] = []
    i = 0
    n = len(messages)
    while i < n:
        m = messages[i]
        result.append(m)
        i += 1
        if not (isinstance(m, AIMessage) and m.tool_calls):
            continue
        # 收集后续工具响应窗口
        expected_ids = {tc["id"]: tc.get("name", "") for tc in m.tool_calls}
        seen_ids: set[str] = set()
        while i < n and isinstance(messages[i], ToolMessage):
            tm = messages[i]
            seen_ids.add(tm.tool_call_id)
            result.append(tm)
            i += 1
        # 给缺失的 id 合成占位 ToolMessage，按 tool_calls 原始顺序补
        for tc_id, tc_name in expected_ids.items():
            if tc_id in seen_ids:
                continue
            result.append(ToolMessage(
                content=_ORPHAN_TOOL_RESULT,
                tool_call_id=tc_id,
                name=tc_name or "unknown",
                status="error",
            ))
    return result


def _has_orphan_tool_calls(messages: list[BaseMessage]) -> bool:
    """快速预扫：是否存在任何孤儿 tool_call。"""
    n = len(messages)
    i = 0
    while i < n:
        m = messages[i]
        i += 1
        if not (isinstance(m, AIMessage) and m.tool_calls):
            continue
        expected_ids = {tc["id"] for tc in m.tool_calls}
        while i < n and isinstance(messages[i], ToolMessage):
            expected_ids.discard(messages[i].tool_call_id)
            i += 1
        if expected_ids:
            return True
    return False


def ensure_user_terminal(messages: list[BaseMessage]) -> list[BaseMessage]:
    """末尾不是 HumanMessage / ToolMessage 时追加一条中性 HumanMessage。

    返回新列表，不就地修改入参。空列表原样返回（让上层报错，不在这里兜）。
    """
    if not messages:
        return messages
    last = messages[-1]
    if isinstance(last, (HumanMessage, ToolMessage)):
        return messages
    return [*messages, HumanMessage(content=_CONTINUATION_PROMPT)]
