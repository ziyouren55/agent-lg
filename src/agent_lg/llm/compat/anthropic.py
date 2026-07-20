"""Anthropic 后端语义契约修整。

从 transcript/derive.py 搬过来。负责把可能违反 Anthropic 契约的 messages
归一到合法形态：

  0. _normalize_system_to_human：把 messages 里的 SystemMessage 归一成
     HumanMessage（保留 content 原样）。Anthropic 不允许多个不连续 system
     message，对话压缩产生的 is_summary AssistantText 会被 transcript.to_messages
     转成中间 SystemMessage，此步骤把它们转 Human 消除 400。
  1. _drop_orphan_tool_results：删掉没有对应 tool_use 的 ToolMessage
     （压缩切 head 后 tail 开头的孤儿 ToolResult）
  2. _repair_orphan_tool_calls：补齐孤儿 tool_calls（合成 fake error
     ToolMessage）
  3. _ensure_user_terminal：末尾不是 Human/Tool 时追加占位 HumanMessage

调用方：llm/compat/__init__.py 的 prepare_messages 分发到这里。业务代码
（graphs/、transcript/、compaction/）不直接 import 本文件——经
prepare_messages 统一入口。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


_CONTINUATION_PROMPT = "请基于上述对话继续。"
_ORPHAN_TOOL_RESULT = "[工具调用未执行：本轮被中止]"


def ensure_protocol_legal(messages: list[BaseMessage]) -> list[BaseMessage]:
    """归一 messages 到 Anthropic 协议合法形态。返回新列表，不就地修改入参。

    步骤（顺序敏感）：
      0. _normalize_system_to_human：把 SystemMessage 归一成 HumanMessage
      1. _drop_orphan_tool_results：删掉没有对应 tool_use 的 ToolMessage
      2. _repair_orphan_tool_calls：补齐孤儿 tool_calls（合成 fake ToolMessage）
      3. _ensure_user_terminal：末尾不是 Human/Tool 时追加占位 HumanMessage

    步骤 0 必须最先——后续步骤判断末尾是否 Human/Tool 依赖 SystemMessage 已被
    转为 HumanMessage；若 SystemMessage 在末尾，转 Human 后 _ensure_user_terminal
    就不会再追加占位。
    步骤 1 必须在步骤 2 之前——压缩切掉 head 后 tail 开头可能出现孤儿 ToolResult。
    步骤 2 必须在步骤 3 之前——补完孤儿后末尾若是 ToolMessage 就不需要再追加。

    幂等性：合法形态原样返回（is 不一定相等，但内容等价）。
    """
    if not messages:
        return messages
    normalized = _normalize_system_to_human(messages)
    dropped = _drop_orphan_tool_results(normalized)
    repaired = _repair_orphan_tool_calls(dropped)
    return _ensure_user_terminal(repaired)


def _normalize_system_to_human(messages: list[BaseMessage]) -> list[BaseMessage]:
    """把 messages 里的 SystemMessage 归一成 HumanMessage，保留 content 原样。

    Anthropic 不允许多个不连续 SystemMessage。对话压缩产生的摘要会被
    transcript.to_messages 转成中间 SystemMessage（包裹 _SUMMARY_WRAPPER），
    此步骤把这些 SystemMessage 全部改为 HumanMessage，内容自包含（_SUMMARY_WRAPPER
    文案明示"这是背景摘要非当前消息"），作为 HumanMessage 语义成立。

    幂等：无 SystemMessage 时原样返回同一对象。
    """
    if not any(isinstance(m, SystemMessage) for m in messages):
        return messages
    return [
        HumanMessage(content=m.content) if isinstance(m, SystemMessage) else m
        for m in messages
    ]


def _drop_orphan_tool_results(messages: list[BaseMessage]) -> list[BaseMessage]:
    """删掉没有对应 tool_use 的 ToolMessage。

    压缩把 head 切掉后，tail 开头的 ToolMessage 可能找不到它的 AIMessage(tool_calls)，
    Anthropic 会报 400。直接丢弃这些孤儿 ToolMessage。
    """
    seen_tool_call_ids: set[str] = set()
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                seen_tool_call_ids.add(tc["id"])

    if not any(
        isinstance(m, ToolMessage) and m.tool_call_id not in seen_tool_call_ids
        for m in messages
    ):
        return messages

    return [
        m for m in messages
        if not (isinstance(m, ToolMessage) and m.tool_call_id not in seen_tool_call_ids)
    ]


def _repair_orphan_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
    """给每个孤儿 tool_call 合成 fake ToolMessage 占位。

    "孤儿"定义：AIMessage(tool_calls=[id1, id2, ...]) 紧接着的"工具响应窗口"
    里没有 tool_call_id == idN 的 ToolMessage。窗口由紧跟的连续 ToolMessage
    组成，遇到非 ToolMessage 就关闭。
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
        expected_ids: dict[str, str] = {tc["id"]: tc.get("name", "") for tc in m.tool_calls}
        seen_ids: set[str] = set()
        while i < n and isinstance(messages[i], ToolMessage):
            tm = messages[i]
            seen_ids.add(tm.tool_call_id)
            result.append(tm)
            i += 1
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


def _ensure_user_terminal(messages: list[BaseMessage]) -> list[BaseMessage]:
    """末尾不是 HumanMessage / ToolMessage 时追加一条中性 HumanMessage。"""
    if not messages:
        return messages
    last = messages[-1]
    if isinstance(last, (HumanMessage, ToolMessage)):
        return messages
    return [*messages, HumanMessage(content=_CONTINUATION_PROMPT)]
