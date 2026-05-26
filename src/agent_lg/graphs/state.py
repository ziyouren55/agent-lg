"""ReAct 图的状态 schema。

只一个字段：messages。OpenAI function calling 协议把 tool_calls
和 ToolMessage 都嵌进 messages 序列，所以一个字段足够。
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ReactState(TypedDict):
    """最小 ReAct 图的工作状态。

    messages 上挂 add_messages reducer：节点返回 {"messages": [m]}
    时按 ID 去重 / 保序追加，而不是替换整个列表（替换会让 ToolNode
    冲掉前面的 Human/AI 历史，ReAct 立刻坏掉）。
    """

    messages: Annotated[list[BaseMessage], add_messages]
