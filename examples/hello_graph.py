"""最小的 LangGraph + LLM 冒烟测试。

运行：
    uv run python examples/hello_graph.py

需要 `.env` 配置：
    LLM_API_KEY=...
    LLM_BASE_URL=https://api.openai.com/v1   # 或任何 OpenAI 兼容端点
    LLM_MODEL_ID=gpt-4o-mini

做的事：一个两节点的图。节点 1 用固定 prompt 调 LLM，节点 2 把回复打印出来。
能看到模型回复就说明环境已就绪。
"""

from __future__ import annotations

import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from rich.console import Console
from rich.panel import Panel

console = Console()


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _make_llm() -> ChatOpenAI:
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        console.print(
            "[red]LLM_API_KEY not set. Copy .env.example to .env and fill it in.[/red]"
        )
        sys.exit(1)

    return ChatOpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        model=os.getenv("LLM_MODEL_ID", "gpt-4o-mini"),
        temperature=0.2,
    )


def call_llm(state: State) -> State:
    llm = _make_llm()
    reply = llm.invoke(state["messages"])
    return {"messages": [reply]}


def show_reply(state: State) -> State:
    last = state["messages"][-1]
    content = last.content if isinstance(last, AIMessage) else str(last)
    console.print(Panel.fit(str(content), title="LLM reply", border_style="green"))
    return {}


def build_graph():
    g = StateGraph(State)
    g.add_node("call_llm", call_llm)
    g.add_node("show_reply", show_reply)
    g.add_edge(START, "call_llm")
    g.add_edge("call_llm", "show_reply")
    g.add_edge("show_reply", END)
    return g.compile()


def main() -> None:
    load_dotenv()
    app = build_graph()

    prompt = (
        "In one short sentence: what is LangGraph? "
        "Answer plainly, no marketing language."
    )
    console.print(Panel.fit(prompt, title="prompt", border_style="cyan"))

    app.invoke({"messages": [HumanMessage(content=prompt)]})


if __name__ == "__main__":
    main()
