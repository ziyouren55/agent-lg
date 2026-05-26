"""最小的 LangGraph + LLM 冒烟测试。

运行：
    uv run python examples/hello_graph.py

需要 `.env` 配置：
    LLM_API_KEY=...
    LLM_BASE_URL=https://api.openai.com/v1   # 或任何 OpenAI 兼容端点
    LLM_MODEL_ID=gpt-4o-mini

做的事：一个两节点的图。节点 1 用固定 prompt 调 LLM，节点 2 把回复打印出来。
能看到模型回复就说明环境已就绪。

DI 友好：build_graph(llm=...) 接受可注入 LLM，测试时塞 fake，零环境变量 mock。
"""

from __future__ import annotations

import asyncio
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from rich.console import Console
from rich.panel import Panel

from agent_lg.llm import create_chat_model

console = Console()


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_graph(llm: BaseChatModel | None = None):
    """构建并编译图。

    Args:
        llm: 可注入的 chat model。生产用 None 自动建真模型；
             测试传入 FakeMessagesListChatModel 等可零环境变量跑通。
    """
    chat = llm or create_chat_model()

    async def call_llm(state: State) -> State:
        reply = await chat.ainvoke(state["messages"])
        return {"messages": [reply]}

    async def show_reply(state: State) -> State:
        last = state["messages"][-1]
        content = last.content if isinstance(last, AIMessage) else str(last)
        console.print(Panel.fit(str(content), title="LLM reply", border_style="green"))
        return {}

    g = StateGraph(State)
    g.add_node("call_llm", call_llm)
    g.add_node("show_reply", show_reply)
    g.add_edge(START, "call_llm")
    g.add_edge("call_llm", "show_reply")
    g.add_edge("show_reply", END)
    return g.compile()


async def main() -> None:
    load_dotenv()
    app = build_graph()

    prompt = (
        "In one short sentence: what is LangGraph? "
        "Answer plainly, no marketing language."
    )
    console.print(Panel.fit(prompt, title="prompt", border_style="cyan"))

    await app.ainvoke({"messages": [HumanMessage(content=prompt)]})


if __name__ == "__main__":
    asyncio.run(main())
