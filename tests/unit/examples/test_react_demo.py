"""验证 examples/react_demo.py 的 build_demo 接受可注入 LLM 和 tools。

与 hello_graph 同模式：DI 入口能被零环境变量、零联网驱动。
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage

from examples.react_demo import build_demo


class _FakeChatWithTools(FakeMessagesListChatModel):
    """tools=[] 时其实 build_demo 不会调 bind_tools 失败的分支，但 ReAct
    工厂内部还是会调。所以测试照样需要可绑工具的 fake。"""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_FakeChatWithTools":
        return self


async def test_react_demo_accepts_fake_llm_and_tools() -> None:
    fake = _FakeChatWithTools(responses=[AIMessage(content="ack")])
    # 注意：tools=[] 表示明确传空表，跟 None（用 BUILTIN_TOOLS 默认）不同
    app = build_demo(llm=fake, tools=[])

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content="ping")],
            "reflection_count": 0,
            "reflection_events": [],
        }
    )

    msgs = result["messages"]
    assert any(isinstance(m, AIMessage) and m.content == "ack" for m in msgs)
