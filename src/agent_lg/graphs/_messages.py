"""调 LLM 前的 messages 形态归一。

为什么要有这层：Anthropic 协议要求 conversation 必须以 user message 结尾，
否则报 "model does not support assistant message prefill"。OpenAI 协议宽松
不要求，但通过 OpenAI→Anthropic 网关时这条约束会冒上来。

LangGraph 内置 `tools_condition` 隐式保证了 call_llm 永远看到 user/tool
结尾（AIMessage 有 tool_calls→tools 节点追加 ToolMessage；无 tool_calls→END）。
但 Phase 2A 加了 reflect 节点，reflect 在 final answer 之后被触发再回 call_llm
时，messages 末尾是 AIMessage——破坏了那条隐式契约。

修法：所有调 LLM 的节点入口先过 `ensure_user_terminal`。末尾已是 Human/Tool
则不动；否则追加一条中性的 HumanMessage 占位。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

_CONTINUATION_PROMPT = "请基于上述对话继续。"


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
