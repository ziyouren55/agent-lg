"""把 LLM 回包（AIMessage）拆成 Part 列表，供节点写 transcript 用。

节点读 state["messages"] 调 LLM 拿到 AIMessage 后，调 parts_from_ai_message
把它翻成等价的 Part 序列（AssistantText? + ToolCall*），再连同 StepStart /
StepFinish 一起 append 到 transcript。

跟 derive.parts_to_messages 是反向操作，但不强制要求双向严格幂等——这里只
负责单条 AIMessage 的拆解，分组逻辑（"连续 ToolCall 合并到同一个 AIMessage"）
留给 derive 那一侧。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from .parts import AssistantText, Part, ToolCall


def parts_from_ai_message(msg: AIMessage) -> list[Part]:
    """把 AIMessage 拆成 [AssistantText?, ToolCall*]。

    - msg.content 是非空字符串 → 头部一个 AssistantText
    - msg.tool_calls 非空 → 每个 tool_call 一个 ToolCall Part
    - 都没有 → 空列表（理论上不该发生，但不要 raise——上层决定怎么处理）

    msg.content 不是 str（比如 Anthropic 的 list-of-blocks 形态）时按空串处理；
    后续如果要支持 thinking blocks 再扩展。
    """
    parts: list[Part] = []
    content = msg.content if isinstance(msg.content, str) else ""
    if content:
        parts.append(AssistantText(content=content))
    for tc in msg.tool_calls or []:
        parts.append(
            ToolCall(
                tool_call_id=tc["id"],
                tool_name=tc["name"],
                args=tc["args"],
            )
        )
    return parts
