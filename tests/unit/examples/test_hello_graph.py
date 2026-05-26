"""验证 examples/hello_graph.py 的 build_graph 接受可注入 LLM。

这是给后续所有节点测试打的样：测试时塞 fake，零环境变量 mock，零联网。
"""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from examples.hello_graph import build_graph


async def test_build_graph_accepts_fake_llm() -> None:
    fake = FakeMessagesListChatModel(
        responses=[AIMessage(content="hello from fake")]
    )
    app = build_graph(llm=fake)

    result = await app.ainvoke(
        {"messages": [HumanMessage(content="ping")]}
    )

    # 状态中应该有：用户输入 + LLM 回复
    messages = result["messages"]
    assert len(messages) >= 2
    assert any(
        isinstance(m, AIMessage) and m.content == "hello from fake"
        for m in messages
    )
