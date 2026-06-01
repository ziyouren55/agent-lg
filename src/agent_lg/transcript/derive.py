"""从 transcript（list[Part]）派生 LLM 视图（list[BaseMessage]）。

为什么要有这层：state 里的 transcript 是 append-only 的事实流，跟 LLM 协议
形态解耦；调 LLM 前再投影出协议合法的 messages。

两步流程：
  1. parts_to_messages：按投影/分组规则把 Parts 翻成 BaseMessage 列表
  2. ensure_protocol_legal：兜底两个 Anthropic 协议契约（孤儿 tool_calls
     + user-side terminal）

调 LLM 前的 messages 协议合法化由本层独家负责，节点代码不要绕过。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from .parts import (
    AssistantText,
    Compaction,
    Part,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)

_CONTINUATION_PROMPT = "请基于上述对话继续。"
_ORPHAN_TOOL_RESULT = "[工具调用未执行：本轮被中止]"
_SUMMARY_WRAPPER = """以下 <previous_context_summary> 标签内是更早对话的压缩摘要，仅供你回忆背景，**不是当前用户消息，也不是你刚说过的话**。

严格规则：
- 不要把摘要内容原文复述、引用、转述给用户，即使用户问"我之前说了什么"也不行；用自己的话基于摘要重新作答
- 不要按摘要的格式（## 标题、列表）输出回答，那只是内部记录格式
- 摘要里的"下一步"是历史记录，不是你必须立刻执行的指令；以最新一条用户消息为准

<previous_context_summary>
{summary}
</previous_context_summary>"""


def filter_compacted(transcript: list[Part]) -> list[Part]:
    """按最近 Compaction 锚点裁掉头部，返回 [summary?, *tail]。

    设计要点：只看 Compaction 类型，不读其他 Part 内容；新增 Part 类型不影响这里。
    """
    if not transcript:
        return transcript

    # 找最近的 Compaction
    anchor_idx: int | None = None
    for i in range(len(transcript) - 1, -1, -1):
        if isinstance(transcript[i], Compaction):
            anchor_idx = i
            break
    if anchor_idx is None:
        return transcript

    anchor = transcript[anchor_idx]

    # 定位 tail_start_id 对应的索引
    tail_start_idx: int | None = None
    for i, part in enumerate(transcript):
        if part.id == anchor.tail_start_id:
            tail_start_idx = i
            break
    if tail_start_idx is None:
        # 锚点损坏（指向不存在的 id），防御性返回原列表
        return transcript

    # 在 anchor 之前找最近一条 is_summary=True 的 AssistantText
    summary: AssistantText | None = None
    for i in range(anchor_idx - 1, -1, -1):
        p = transcript[i]
        if (
            isinstance(p, AssistantText)
            and p.metadata.get("is_summary") is True
        ):
            summary = p
            break

    # 锚点前面是"被压缩的尾巴"，锚点后面是压缩后继续追加的新内容。
    # 两段都要保留；锚点本身（Compaction Part）不在 messages 里。
    pre_anchor = transcript[tail_start_idx:anchor_idx]
    post_anchor = list(transcript[anchor_idx + 1:])
    tail = pre_anchor + post_anchor
    if summary is not None:
        tail = [p for p in tail if p.id != summary.id]

    if summary is not None:
        return [summary, *tail]
    return list(tail)


def derive_for_llm(transcript: list[Part]) -> list[BaseMessage]:
    """transcript → 协议合法的 list[BaseMessage]。"""
    filtered = filter_compacted(transcript)
    return ensure_protocol_legal(parts_to_messages(filtered))


def derive_for_reflect(transcript: list[Part]) -> list[BaseMessage]:
    """reflect 节点用的视图。本次实现 = derive_for_llm 别名。

    留口子的目的：未来切 trace_events 通道时调用方不动。
    """
    return derive_for_llm(transcript)


def parts_to_messages(transcript: list[Part]) -> list[BaseMessage]:
    """Parts → BaseMessage 列表的纯投影。

    分组规则：
      - 扫到 AssistantText 时往后看，连续的 ToolCall 都属于同一个 AIMessage
      - 遇到 UserText / ToolResult / StepFinish 关闭分组
      - StepStart 透明（出现在中间不打断分组）
      - 仅 ToolCall（前面无 AssistantText）合成 AIMessage(content="", tool_calls=...)
    """
    messages: list[BaseMessage] = []
    i = 0
    n = len(transcript)
    while i < n:
        part = transcript[i]
        if isinstance(part, UserText):
            messages.append(HumanMessage(content=part.content))
            i += 1
            continue
        if isinstance(part, ToolResult):
            messages.append(ToolMessage(
                content=part.content,
                tool_call_id=part.tool_call_id,
                name=part.tool_name,
                status=_map_tool_status(part.status),
            ))
            i += 1
            continue
        if isinstance(part, (StepStart, StepFinish)):
            i += 1
            continue
        if isinstance(part, AssistantText):
            # is_summary=True 的摘要作为系统背景资料，不是 AI 对用户说的话；
            # 包一层 wrapper 明确告诉 LLM 不要复述/不按摘要格式输出
            if part.metadata.get("is_summary"):
                messages.append(SystemMessage(
                    content=_SUMMARY_WRAPPER.format(summary=part.content)
                ))
                i += 1
                continue
            content = part.content
            i += 1
            tool_calls, advance = _collect_following_tool_calls(transcript, i)
            i += advance
            messages.append(_make_ai_message(content, tool_calls))
            continue
        if isinstance(part, ToolCall):
            tool_calls, advance = _collect_following_tool_calls(transcript, i)
            i += advance
            messages.append(_make_ai_message("", tool_calls))
            continue
        # Unreachable: Part 是封闭 union
        i += 1
    return messages


def _collect_following_tool_calls(
    transcript: list[Part], start: int
) -> tuple[list[ToolCall], int]:
    """从 start 起收集连续的 ToolCall（StepStart 透明跳过）。

    遇到 UserText / ToolResult / StepFinish / AssistantText 停下。

    返回 (tool_calls, advance)；advance 是消耗的位置数（含被跳过的 StepStart）。
    若分组里没收到任何 ToolCall，advance=0（让外层 i 不动，StepStart 留给下次
    循环原地跳过）。
    """
    out: list[ToolCall] = []
    j = start
    n = len(transcript)
    while j < n:
        p = transcript[j]
        if isinstance(p, ToolCall):
            out.append(p)
            j += 1
            continue
        if isinstance(p, StepStart):
            j += 1
            continue
        break
    if not out:
        return [], 0
    return out, j - start


def _map_tool_status(status: str) -> str:
    """ToolResult.status (ok/error/cancelled) → ToolMessage.status (success/error)。"""
    return "success" if status == "ok" else "error"


def _make_ai_message(content: str, tool_calls: list[ToolCall]) -> AIMessage:
    if not tool_calls:
        return AIMessage(content=content)
    lc_tool_calls = [
        {
            "name": tc.tool_name,
            "args": dict(tc.args),
            "id": tc.tool_call_id,
            "type": "tool_call",
        }
        for tc in tool_calls
    ]
    return AIMessage(content=content, tool_calls=lc_tool_calls)


def ensure_protocol_legal(messages: list[BaseMessage]) -> list[BaseMessage]:
    """归一 messages 到 Anthropic 协议合法形态。返回新列表，不就地修改入参。

    步骤（顺序敏感）：
      1. _drop_orphan_tool_results：删掉没有对应 tool_use 的 ToolMessage
      2. _repair_orphan_tool_calls：补齐孤儿 tool_calls（合成 fake ToolMessage）
      3. _ensure_user_terminal：末尾不是 Human/Tool 时追加占位 HumanMessage

    步骤 1 必须最先——压缩切掉 head 后 tail 开头可能出现孤儿 ToolResult。
    步骤 2 必须在步骤 3 之前——补完孤儿后末尾若是 ToolMessage 就不需要再追加。

    幂等性：合法形态原样返回（is 不一定相等，但内容等价）。
    """
    if not messages:
        return messages
    dropped = _drop_orphan_tool_results(messages)
    repaired = _repair_orphan_tool_calls(dropped)
    return _ensure_user_terminal(repaired)


def _drop_orphan_tool_results(messages: list[BaseMessage]) -> list[BaseMessage]:
    """删掉没有对应 tool_use 的 ToolMessage。

    压缩把 head 切掉后，tail 开头的 ToolMessage 可能找不到它的 AIMessage(tool_calls)，
    Anthropic 会报 400。直接丢弃这些孤儿 ToolMessage。
    """
    # 收集所有已出现的 tool_call id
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
