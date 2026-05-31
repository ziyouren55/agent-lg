"""最小 ReAct demo：让 LLM 用 read_file 读 README.md 后给出一句话总结。

运行：
    uv run python examples/react_demo.py

需要 `.env`：
    LLM_API_KEY=...
    LLM_BASE_URL=...
    LLM_MODEL_ID=...

DI 友好：build_demo(llm=..., tools=...) 接受可注入 LLM 和工具表，
测试时塞 fake，零环境变量 mock，零联网。
"""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.panel import Panel

from agent_lg.graphs import build_react_graph
from agent_lg.graphs.state import initial_react_state
from agent_lg.llm import create_chat_model
from agent_lg.tools import BUILTIN_TOOLS
from agent_lg.transcript import AssistantText

console = Console()


def build_demo(
    llm: BaseChatModel | None = None,
    tools: list[BaseTool] | None = None,
) -> CompiledStateGraph:
    """组装 demo 图。

    Args:
        llm: 注入的 chat model；None 时调 create_chat_model() 走 .env。
        tools: 注入的工具表；None 表示用 BUILTIN_TOOLS 默认；
               []  表示明确传空表（合法，LLM 永远不调工具）。
    """
    return build_react_graph(
        llm=llm or create_chat_model(),
        tools=tools if tools is not None else BUILTIN_TOOLS,
    )


async def main() -> None:
    load_dotenv()
    app = build_demo()

    prompt = (
        "请用 read_file 工具读取 README.md 的前几行，"
        "然后用一句话告诉我这个项目是做什么的。"
    )
    console.print(Panel.fit(prompt, title="prompt", border_style="cyan"))

    result = await app.ainvoke(initial_react_state(prompt))
    transcript = result["transcript"]
    final = next(
        (p for p in reversed(transcript) if isinstance(p, AssistantText)),
        None,
    )
    final_text = final.content if final is not None else ""
    console.print(
        Panel.fit(str(final_text), title="LLM reply", border_style="green")
    )


if __name__ == "__main__":
    asyncio.run(main())
