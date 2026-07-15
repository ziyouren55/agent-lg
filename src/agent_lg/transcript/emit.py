"""把 LLM 回包（AIMessage）拆成 Part 列表，供节点写 transcript 用。

节点读 state["messages"] 调 LLM 拿到 AIMessage 后，调 parts_from_ai_message
把它翻成等价的 Part 序列（AssistantText? + ToolCall*），再连同 StepStart /
TurnEnd 一起 append 到 transcript。

跟 derive.parts_to_messages 是反向操作，但不强制要求双向严格幂等——这里只
负责单条 AIMessage 的拆解，分组逻辑（"连续 ToolCall 合并到同一个 AIMessage"）
留给 derive 那一侧。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from .parts import AssistantText, FilePart, Part, ToolCall, ToolResult


def parts_from_ai_message(msg: AIMessage) -> list[Part]:
    """把 AIMessage 拆成 [AssistantText?, ToolCall*]。

    - 抽出文本内容(经 .text 属性) → 非空则头部一个 AssistantText
    - msg.tool_calls 非空 → 每个 tool_call 一个 ToolCall Part
    - 都没有 → 空列表(理论上不该发生,但不要 raise——上层决定怎么处理)

    msg.content 跨 provider 形态不一(OpenAI: str / Anthropic: list-of-blocks
    含 thinking + text / Gemini: list-of-text-dict / 多模态: 含 image_url),
    走 LangChain 官方 .text 属性统一适配:str 透传, list 抽 text block 拼接,
    跳过 thinking / image_url / tool_use 等非文本 block。这样换 provider
    不用改 emit 层,只要 LangChain 那边支持的形态我们都吃。
    """
    parts: list[Part] = []
    content = msg.text if hasattr(msg, "text") else (
        msg.content if isinstance(msg.content, str) else ""
    )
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


def part_from_tool_message(msg: ToolMessage) -> ToolResult:
    """ToolMessage → ToolResult Part。

    LangChain ToolMessage.status: Literal["success", "error"] (2 值)
    Part ToolResult.status: Literal["ok", "error", "cancelled"] (3 值)
    映射：success→ok, error→error。

    msg.status 缺失时按 "success" 处理（ToolMessage 默认）；其他未知值
    保守降级为 "error"，避免静默把异常报告成成功。
    msg.content 偶尔是 list/dict（多模态），统一 str() 兜底。

    msg.artifact(content_and_artifact 工具产出)里的 FilePart 收进 attachments;
    非 list 或元素非 FilePart 时防御式空列表(不崩)。见 spec §2.4。
    """
    status_map = {"success": "ok", "error": "error"}
    raw_status = getattr(msg, "status", "success") or "success"
    artifact = getattr(msg, "artifact", None)
    attachments = (
        [a for a in artifact if isinstance(a, FilePart)]
        if isinstance(artifact, list)
        else []
    )
    return ToolResult(
        tool_call_id=msg.tool_call_id,
        tool_name=msg.name or "unknown",
        content=str(msg.content) if msg.content is not None else "",
        status=status_map.get(raw_status, "error"),
        attachments=attachments,
    )
