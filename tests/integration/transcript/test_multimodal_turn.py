"""多模态附件集成测 —— Task 6。

真图 + fake LLM + 真 blob 投影；不 mock derive_for_llm / to_messages（投影是被测契约）。

验证：FilePart 经由 run_turn(attachments=[fp]) 走完真图后，
on_chat_model_start 事件里 LLM 真实收到的 HumanMessage.content 是 block-list，
且含正确 base64 编码的图片数据。
"""

from __future__ import annotations

import base64
from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.media import store_blob
from agent_lg.media.blob import FileBlobStore
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript import FilePart


class _FakeLLM(FakeMessagesListChatModel):
    """no-op bind_tools 让 build_react_graph 能吃 fake。"""

    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _make_settings(**overrides: Any):
    from agent_lg.config.settings import Settings

    base = dict(
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="anthropic",   # resolve_client_protocol → "anthropic"
        LLM_MODEL_PROVIDER="anthropic",
        ARCHIVE_ENABLED=True,
    )
    base.update(overrides)
    return Settings(**base)


def _plain_ai(text: str) -> AIMessage:
    return AIMessage(content=text)


@pytest.mark.asyncio
async def test_multimodal_turn_image_reaches_llm(tmp_path) -> None:
    """FilePart 经 run_turn(attachments=[fp]) 后 LLM 真实收到 image block。

    断言：on_chat_model_start 里的 HumanMessage.content 是 list，
    且含 {"type": "image", ...} block，base64 decode 后等于原始 bytes。
    """
    # ── 准备：把图片 bytes 存 blob，造 FilePart ──────────────────────────
    img_bytes = b"img-bytes"
    settings = _make_settings(archive_dir=str(tmp_path))
    archive_dir = tmp_path   # store_blob 要的 archive_dir 就是 tmp_path

    ref = store_blob(archive_dir, img_bytes, "image/png")
    fp = FilePart(mime="image/png", ref=ref, filename="test.png")

    # ── fake LLM：一步 final answer ──────────────────────────────────────
    llm = _FakeLLM(responses=[_plain_ai("图里没什么特别的。")])

    # build_react_graph 用 anthropic provider，derive_for_llm 才会展开 FilePart
    import unittest.mock as mock
    with mock.patch("agent_lg.graphs.react.get_settings", return_value=settings):
        app = build_react_graph(
            llm=llm,
            tools=[],
            checkpointer=InMemorySaver(serde=make_repl_serde()),
            blob_store=FileBlobStore(tmp_path),
        )

    # ── 跑 run_turn，收集所有事件 ─────────────────────────────────────────
    events: list[dict[str, Any]] = []
    async for ev in run_turn(
        app,
        "看图",
        thread_id="test-multimodal-turn",
        attachments=[fp],
    ):
        events.append(ev)

    assert events, "应有事件流出"

    # ── 找 on_chat_model_start 事件 ──────────────────────────────────────
    starts = [e for e in events if e.get("event") == "on_chat_model_start"]
    assert starts, (
        "应有 on_chat_model_start 事件。"
        f"收到的事件类型: {[e.get('event') for e in events]}"
    )

    # ── 取 messages，容错嵌套结构 ─────────────────────────────────────────
    msgs = starts[0]["data"]["input"]["messages"]
    # LangGraph astream_events v2 里 messages 通常是 [[...]] 嵌套
    flat = msgs[0] if msgs and isinstance(msgs[0], list) else msgs

    human_msgs = [m for m in flat if m.__class__.__name__ == "HumanMessage"]
    assert human_msgs, (
        f"flat messages 里应有 HumanMessage，实际: {[type(m).__name__ for m in flat]}"
    )
    human = human_msgs[-1]

    # ── 核心断言：content 是 block-list，且含 image block ─────────────────
    assert isinstance(human.content, list), (
        f"HumanMessage.content 应为 list（多模态 block），实际: {type(human.content)}"
    )

    # LangChain 在序列化 on_chat_model_start 时把内部 {type:"image", source_type:
    # "base64", ...} 转成 {type:"image_url", image_url:{url:"data:<mime>;base64,..."}}
    # 形式；或保持 {type:"image", ...} 原样（取决于 LangChain 版本 / fake model 路径）。
    # 两种格式都接受。
    img_blocks = [
        b for b in human.content
        if isinstance(b, dict) and b.get("type") in ("image", "image_url")
    ]
    assert img_blocks, (
        f"HumanMessage.content 应含 image block（type='image' 或 'image_url'），"
        f"实际 content: {human.content}"
    )

    img_block = img_blocks[0]
    # 从两种格式里统一拿 base64 payload
    if img_block.get("type") == "image_url":
        url: str = img_block["image_url"]["url"]
        # "data:image/png;base64,<payload>"
        b64_payload = url.split(",", 1)[1]
    else:
        # {type:"image", source_type:"base64", data:"<payload>"}
        b64_payload = img_block["data"]

    decoded = base64.b64decode(b64_payload)
    assert decoded == img_bytes, (
        f"image block data decode 后应为原始 bytes，"
        f"期望 {img_bytes!r}，实际 {decoded!r}"
    )
