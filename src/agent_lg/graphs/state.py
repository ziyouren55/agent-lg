"""ReAct 图的状态 schema。

字段：
- messages: OpenAI function calling 协议的对话序列
- transcript: 协议无关的事实流（Part 序列），由未来步骤逐步取代 messages 作为
  渲染 / 派生 / replay 的数据源；当前与 messages 并存，节点暂未读写
- reflection_count: 同一轮 turn 内 reflect 节点已触发次数（防死循环）
- reflection_events: 跨节点累加的 reflect 事件历史（给渲染 / 日志 / replay 用）
- prune_events: 跨节点累加的 prune 统计事件（给 /debug 渲染 + 日志用）

详见 mydocs/specs/2026-05-30-reflection-design.md 与
mydocs/specs/2026-05-31-prune-context-design.md。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from agent_lg.context.prune import PruneStats
from agent_lg.graphs.reflection.schema import ReflectionEvent
from agent_lg.transcript import Part, UserText


class ReactState(TypedDict):
    """ReAct 图的工作状态。

    messages 上挂 add_messages reducer：节点返回 {"messages": [m]} 时按 ID
    去重 / 保序追加。transcript / reflection_events / prune_events 走
    operator.add append-only 累加。reflection_count 默认覆盖语义。
    """

    messages: Annotated[list[BaseMessage], add_messages]
    transcript: Annotated[list[Part], operator.add]
    reflection_count: int
    reflection_events: Annotated[list[ReflectionEvent], operator.add]
    prune_events: Annotated[list[PruneStats], operator.add]


def initial_react_state(user_input: str) -> ReactState:
    """造一个 ReactState 初始字典。

    所有调一轮 ReAct graph 的入口（CLI / runtime / 未来 Subagent）都该用这个，
    不要自己拼字段——schema 演进时谁自己拼谁要跟着改。
    """
    return {
        "messages": [HumanMessage(content=user_input)],
        "transcript": [UserText(content=user_input)],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
