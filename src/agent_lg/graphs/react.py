"""最小 ReAct 图工厂。

图结构：
    START -> call_llm
    call_llm --(tools_condition)--> tools | END
    tools -> call_llm

LLM 自决循环何时停（不输出 tool_calls 即停）。
LangGraph 默认 25 步 GraphRecursionError 兜底，不写 max_steps。
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent_lg.graphs.state import ReactState


def build_react_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """构建并编译最小 ReAct 图。

    Args:
        llm: 已就绪的 chat model。调用方负责构造（DI）。
        tools: 工具列表。空表合法 —— LLM 永远拿不到 tool schema，
               tools_condition 永远走 END，第一轮直接 finish。
        checkpointer: 可选状态持久化。REPL 模式传 InMemorySaver()，
            单次模式传 None（无状态一次性）。

    Returns:
        编译好的 graph，调 .ainvoke({"messages": [HumanMessage(...)]}) 启动。
    """
    chat = llm.bind_tools(tools)

    async def call_llm(state: ReactState) -> dict:
        reply = await chat.ainvoke(state["messages"])
        return {"messages": [reply]}

    g = StateGraph(ReactState)
    g.add_node("call_llm", call_llm)
    # handle_tool_errors=True：工具抛任意异常都包成 ToolMessage 喂回 LLM，
    # 不让图本身崩。LLM 看到错误后自己决定是放弃还是改参重试。
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    g.add_edge(START, "call_llm")
    g.add_conditional_edges(
        "call_llm", tools_condition, {"tools": "tools", END: END}
    )
    g.add_edge("tools", "call_llm")
    return g.compile(checkpointer=checkpointer)
