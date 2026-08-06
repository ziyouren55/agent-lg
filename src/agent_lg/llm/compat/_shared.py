"""compat 各 provider 共享的协议合法化纯步骤。

四步在 anthropic / openai 两家契约上当前逐字相同（都对孤儿 tool 报 400、
压缩摘要 SystemMessage 都转 human）。抽出消重；各 provider 的 ensure_protocol_legal
只负责编排顺序 + 各自独有差异。
"""
from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

CONTINUATION_PROMPT = "请基于上述对话继续。"
ORPHAN_TOOL_RESULT = "[工具调用未执行：本轮被中止]"


def normalize_system_to_human(messages: list[BaseMessage]) -> list[BaseMessage]:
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


def drop_orphan_tool_results(messages: list[BaseMessage]) -> list[BaseMessage]:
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


def repair_orphan_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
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
                content=ORPHAN_TOOL_RESULT,
                tool_call_id=tc_id,
                name=tc_name or "unknown",
                status="error",
            ))
    return result


def _has_orphan_tool_calls(messages: list[BaseMessage]) -> bool:
    """检查是否存在孤儿 tool_calls（私有辅助函数）。"""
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
    """末尾不是 HumanMessage / ToolMessage 时追加一条中性 HumanMessage。"""
    if not messages:
        return messages
    last = messages[-1]
    if isinstance(last, (HumanMessage, ToolMessage)):
        return messages
    return [*messages, HumanMessage(content=CONTINUATION_PROMPT)]
