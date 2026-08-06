"""derive 层的单元测试：parts_to_messages / ensure_protocol_legal / derive_for_llm。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Compaction,
    FilePart,
    TurnEnd,
    StepStart,
    ToolCall,
    ToolResult,
    Transcript,
    UserText,
)


def _tc_msg(name: str, tc_id: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": tc_id, "type": "tool_call"}


# =====================================================================
# A. parts_to_messages — 投影 + 分组规则
# =====================================================================


class TestPartsToMessages:
    def test_empty_transcript(self) -> None:
        assert Transcript.from_parts([]).to_messages() == []

    def test_single_user_text(self) -> None:
        out = Transcript.from_parts([UserText(content="hello")]).to_messages()
        assert len(out) == 1
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "hello"

    def test_user_then_assistant_text(self) -> None:
        out = Transcript.from_parts([
            UserText(content="q"),
            AssistantText(content="a"),
        ]).to_messages()
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "q"
        assert isinstance(out[1], AIMessage)
        assert out[1].content == "a"
        assert out[1].tool_calls == []

    def test_assistant_text_with_one_tool_call_merges(self) -> None:
        out = Transcript.from_parts([
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={"path": "x"}),
        ]).to_messages()
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == "thinking"
        assert len(ai.tool_calls) == 1
        assert ai.tool_calls[0]["id"] == "1"
        assert ai.tool_calls[0]["name"] == "read_file"
        assert ai.tool_calls[0]["args"] == {"path": "x"}
        assert ai.tool_calls[0]["type"] == "tool_call"

    def test_assistant_text_with_multiple_tool_calls_merges(self) -> None:
        out = Transcript.from_parts([
            AssistantText(content="parallel"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
            ToolCall(tool_call_id="3", tool_name="run_shell", args={}),
        ]).to_messages()
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == "parallel"
        assert [tc["id"] for tc in ai.tool_calls] == ["1", "2", "3"]

    def test_tool_call_without_preceding_assistant_text(self) -> None:
        out = Transcript.from_parts([
            ToolCall(tool_call_id="x", tool_name="grep", args={}),
        ]).to_messages()
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == ""
        assert len(ai.tool_calls) == 1
        assert ai.tool_calls[0]["id"] == "x"

    def test_tool_result_projects_to_tool_message(self) -> None:
        out = Transcript.from_parts([
            ToolResult(tool_call_id="1", tool_name="read_file", content="hello", status="ok"),
        ]).to_messages()
        assert len(out) == 1
        tm = out[0]
        assert isinstance(tm, ToolMessage)
        assert tm.tool_call_id == "1"
        assert tm.name == "read_file"
        assert tm.content == "hello"
        assert tm.status == "success"

    def test_tool_result_error_status(self) -> None:
        out = Transcript.from_parts([
            ToolResult(tool_call_id="1", tool_name="read_file", content="oops", status="error"),
        ]).to_messages()
        assert isinstance(out[0], ToolMessage)
        assert out[0].status == "error"

    def test_tool_result_cancelled_maps_to_error(self) -> None:
        out = Transcript.from_parts([
            ToolResult(tool_call_id="1", tool_name="read_file", content="x", status="cancelled"),
        ]).to_messages()
        assert isinstance(out[0], ToolMessage)
        assert out[0].status == "error"

    def test_step_start_finish_not_emitted(self) -> None:
        out = Transcript.from_parts([
            StepStart(),
            TurnEnd(),
        ]).to_messages()
        assert out == []

    def test_step_start_transparent_inside_group(self) -> None:
        """UserText + StepStart + AssistantText + ToolCall → [Human, AI(content+tool_calls)]"""
        out = Transcript.from_parts([
            UserText(content="q"),
            StepStart(),
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
        ]).to_messages()
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        ai = out[1]
        assert isinstance(ai, AIMessage)
        assert ai.content == "thinking"
        assert len(ai.tool_calls) == 1
        assert ai.tool_calls[0]["id"] == "1"

    def test_step_start_between_assistant_and_tool_call(self) -> None:
        """AssistantText + StepStart + ToolCall → 仍合并成一个 AIMessage（StepStart 透明）"""
        out = Transcript.from_parts([
            AssistantText(content="thinking"),
            StepStart(),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
        ]).to_messages()
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == "thinking"
        assert len(ai.tool_calls) == 1

    def test_turn_end_closes_group(self) -> None:
        """AssistantText + ToolCall + TurnEnd + ToolCall → 两个 AIMessage"""
        out = Transcript.from_parts([
            AssistantText(content="step1"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            TurnEnd(),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
        ]).to_messages()
        assert len(out) == 2
        ai1 = out[0]
        ai2 = out[1]
        assert isinstance(ai1, AIMessage)
        assert ai1.content == "step1"
        assert [tc["id"] for tc in ai1.tool_calls] == ["1"]
        assert isinstance(ai2, AIMessage)
        assert ai2.content == ""
        assert [tc["id"] for tc in ai2.tool_calls] == ["2"]

    def test_tool_result_closes_group(self) -> None:
        """AssistantText + ToolCall + ToolResult + ToolCall → 第二个 ToolCall 起新组"""
        out = Transcript.from_parts([
            AssistantText(content="step1"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            ToolResult(tool_call_id="1", tool_name="read_file", content="ok", status="ok"),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
        ]).to_messages()
        assert len(out) == 3
        ai1, tm, ai2 = out
        assert isinstance(ai1, AIMessage)
        assert [tc["id"] for tc in ai1.tool_calls] == ["1"]
        assert isinstance(tm, ToolMessage)
        assert tm.tool_call_id == "1"
        assert isinstance(ai2, AIMessage)
        assert ai2.content == ""
        assert [tc["id"] for tc in ai2.tool_calls] == ["2"]

    def test_user_text_closes_group(self) -> None:
        out = Transcript.from_parts([
            AssistantText(content="step1"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            UserText(content="next"),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
        ]).to_messages()
        assert len(out) == 3
        ai1, hm, ai2 = out
        assert isinstance(ai1, AIMessage)
        assert [tc["id"] for tc in ai1.tool_calls] == ["1"]
        assert isinstance(hm, HumanMessage)
        assert hm.content == "next"
        assert isinstance(ai2, AIMessage)
        assert [tc["id"] for tc in ai2.tool_calls] == ["2"]


# =====================================================================
# C. derive_for_llm — 端到端 + 幂等
# =====================================================================


class TestDeriveForLLM:
    def test_full_conversation_shape(self) -> None:
        transcript = [
            UserText(content="hello"),
            StepStart(),
            AssistantText(content="let me check"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={"path": "a"}),
            ToolResult(tool_call_id="1", tool_name="read_file", content="data", status="ok"),
            TurnEnd(),
            AssistantText(content="done"),
        ]
        out = Transcript.from_parts(transcript).derive_for_llm()
        # 纯投影：Human → AI(content+tool_calls=[1]) → Tool(1) → AI("done")
        # derive 不做协议合法化，末尾不追加占位 HumanMessage
        assert len(out) == 4
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "hello"
        assert isinstance(out[1], AIMessage)
        assert out[1].content == "let me check"
        assert [tc["id"] for tc in out[1].tool_calls] == ["1"]
        assert isinstance(out[2], ToolMessage)
        assert out[2].tool_call_id == "1"
        assert out[2].content == "data"
        assert isinstance(out[3], AIMessage)
        assert out[3].content == "done"

    def test_empty_transcript(self) -> None:
        assert Transcript.from_parts([]).derive_for_llm() == []

    def test_idempotent_equal_outputs(self) -> None:
        transcript = [
            UserText(content="q"),
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            ToolResult(tool_call_id="1", tool_name="read_file", content="x", status="ok"),
        ]
        a = Transcript.from_parts(transcript).derive_for_llm()
        b = Transcript.from_parts(transcript).derive_for_llm()
        c = Transcript.from_parts(transcript).derive_for_llm()
        # 同一组输入，多次调用结果稳定（不要求 is 相等）
        assert _messages_equal(a, b)
        assert _messages_equal(b, c)

    def test_derive_repairs_orphan_from_aborted_step(self) -> None:
        """transcript 里 ToolCall 没有匹配的 ToolResult（被中止）→ derive 纯投影不补占位。

        协议合法化（孤儿修补）已移至 llm/compat/anthropic.py，derive 只做投影。
        """
        transcript = [
            UserText(content="q"),
            AssistantText(content="trying"),
            ToolCall(tool_call_id="orphan", tool_name="read_file", args={}),
            TurnEnd(reason="interrupted"),
        ]
        out = Transcript.from_parts(transcript).derive_for_llm()
        # 纯投影：Human → AI(content + tool_calls=[orphan])
        # derive 不合成 fake ToolMessage，那是 prepare_messages 的职责
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        assert isinstance(out[1], AIMessage)
        assert [tc["id"] for tc in out[1].tool_calls] == ["orphan"]


# =====================================================================
# D. derive_for_reflect — 占位别名 = derive_for_llm
# =====================================================================


def test_derive_for_reflect_equals_derive_for_llm() -> None:
    transcript = [
        UserText(content="hello"),
        StepStart(),
        AssistantText(content="let me check"),
        ToolCall(tool_call_id="1", tool_name="read_file", args={}),
        ToolResult(tool_call_id="1", tool_name="read_file", content="data", status="ok"),
        TurnEnd(),
    ]
    a = Transcript.from_parts(transcript).derive_for_llm()
    b = Transcript.from_parts(transcript).derive_for_reflect()
    assert _messages_equal(a, b)


# ---- helpers ----


def _messages_equal(a: list[BaseMessage], b: list[BaseMessage]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if type(x) is not type(y):
            return False
        if x.content != y.content:
            return False
        if isinstance(x, AIMessage) and isinstance(y, AIMessage):
            if x.tool_calls != y.tool_calls:
                return False
        if isinstance(x, ToolMessage) and isinstance(y, ToolMessage):
            if x.tool_call_id != y.tool_call_id:
                return False
            if x.name != y.name:
                return False
            if x.status != y.status:
                return False
    return True


def test_derive_for_llm_uses_filter_compacted() -> None:
    """derive_for_llm 头部串了 filter_compacted：压缩后的 transcript 投影只看尾巴。"""
    old_user = UserText(content="头部 q0")
    tail_user = UserText(content="尾部 q1")
    summary = AssistantText(content="## 目标\nx", metadata={"is_summary": True})
    anchor = Compaction(tail_start_id=tail_user.id)
    transcript = [old_user, tail_user, summary, anchor]

    msgs = Transcript.from_parts(transcript).derive_for_llm()
    rendered = "\n".join(str(getattr(m, "content", "")) for m in msgs)
    assert "头部 q0" not in rendered
    assert "尾部 q1" in rendered


def test_summary_assistant_text_projects_to_system_message() -> None:
    """is_summary=True 的 AssistantText 应投影成 SystemMessage，不是 AIMessage。"""
    summary = AssistantText(content="## 目标\nfoo", metadata={"is_summary": True})
    user = UserText(content="继续")
    msgs = Transcript.from_parts([summary, user]).to_messages()

    assert len(msgs) == 2
    assert isinstance(msgs[0], SystemMessage)
    assert "## 目标" in msgs[0].content
    assert isinstance(msgs[1], HumanMessage)


def test_normal_assistant_text_still_projects_to_ai_message() -> None:
    """没有 is_summary 标记的 AssistantText 仍然投影成 AIMessage。"""
    at = AssistantText(content="normal reply")
    msgs = Transcript.from_parts([at]).to_messages()

    assert len(msgs) == 1
    assert isinstance(msgs[0], AIMessage)
    assert msgs[0].content == "normal reply"


def test_cancelled_part_translates_to_interrupted_ai_message() -> None:
    """Cancelled(reason="user_interrupt") 翻成残缺 AIMessage(INTERRUPTED_MARKER)。

    位置紧贴在被中断 user 之后、新 user 之前,把上一轮在 wire 协议里钉死,
    跟 Claude Code wire-format 对齐。
    """
    transcript = [
        UserText(content="帮我看看baidu网址"),
        Cancelled(reason="user_interrupt"),
        TurnEnd(reason="cancelled"),
        UserText(content="帮我看看bing网址"),
    ]
    msgs = Transcript.from_parts(transcript).derive_for_llm()

    assert len(msgs) == 3, [type(m).__name__ for m in msgs]
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "帮我看看baidu网址"
    assert isinstance(msgs[1], AIMessage)
    assert msgs[1].content == "[Request interrupted by user]"
    assert isinstance(msgs[2], HumanMessage)
    assert msgs[2].content == "帮我看看bing网址"


def test_cancelled_with_unknown_reason_still_translates() -> None:
    """未来扩展的 reason 值(timeout 等),翻译时也走同一份 marker,不抛异常。"""
    msgs = Transcript.from_parts([Cancelled(reason="some_future_reason")]).derive_for_llm()
    assert len(msgs) == 1
    assert isinstance(msgs[0], AIMessage)
    assert msgs[0].content == "[Request interrupted by user]"


# =====================================================================
# E. openai 媒体段后 flush
# =====================================================================


class _InMemoryBlobStore:
    """用于测试的内存 BlobStore。满足 BlobStore Protocol (store/load/path)。"""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._mime: dict[str, str] = {}

    def store(self, data: bytes, mime: str) -> str:
        digest = hashlib.sha256(data).hexdigest()
        ref = f"blob:{digest}"
        self._data[ref] = data
        self._mime[ref] = mime
        return ref

    def load(self, ref: str) -> bytes:
        if ref not in self._data:
            from agent_lg.errors import MediaError
            raise MediaError(f"blob not found: {ref!r}")
        return self._data[ref]

    def path(self, ref: str) -> Path:
        raise NotImplementedError("_InMemoryBlobStore.path not needed in unit tests")


@pytest.fixture
def fake_blob_store() -> _InMemoryBlobStore:
    return _InMemoryBlobStore()


def _make_image_file_part(blob_store: _InMemoryBlobStore) -> FilePart:
    """把 1 字节 PNG 存入 blob_store，返回指向它的 FilePart。"""
    ref = blob_store.store(b"\x89PNG", "image/png")
    return FilePart(mime="image/png", ref=ref, filename="test.png")


def test_openai_media_flushed_after_contiguous_tool_segment(
    fake_blob_store: _InMemoryBlobStore,
) -> None:
    """openai：一个 assistant 两个 tool_call，第一个带图。

    图片必须抽到段后 HumanMessage，不能夹在两条 ToolMessage 之间（OpenAI 400）。
    断言消息序列：AI(tool_calls) → Tool → Tool → Human(media)。
    """
    img = _make_image_file_part(fake_blob_store)
    parts = [
        AssistantText(content="calling"),
        ToolCall(tool_call_id="1", tool_name="screenshot", args={}),
        ToolCall(tool_call_id="2", tool_name="read", args={}),
        ToolResult(tool_call_id="1", tool_name="screenshot",
                   content="截图已存", status="ok", attachments=[img]),
        ToolResult(tool_call_id="2", tool_name="read", content="文本", status="ok"),
    ]
    msgs = Transcript.from_parts(parts).to_messages("openai", fake_blob_store)
    kinds = [type(m).__name__ for m in msgs]
    # 两条 ToolMessage 必须连续，media HumanMessage 在段后
    assert kinds == ["AIMessage", "ToolMessage", "ToolMessage", "HumanMessage"], kinds
    # 图片不在任何 ToolMessage 里
    for m in msgs:
        if isinstance(m, ToolMessage):
            assert isinstance(m.content, str), f"ToolMessage.content should be str, got {type(m.content)}"
    assert isinstance(msgs[-1], HumanMessage)
    assert isinstance(msgs[-1].content, list)  # 含 media block


def test_openai_single_media_tool_result_flushes_one_human(
    fake_blob_store: _InMemoryBlobStore,
) -> None:
    """openai：单个带图 ToolResult → 段后一条 media HumanMessage。"""
    img = _make_image_file_part(fake_blob_store)
    parts = [
        ToolCall(tool_call_id="1", tool_name="screenshot", args={}),
        ToolResult(tool_call_id="1", tool_name="screenshot",
                   content="截图", status="ok", attachments=[img]),
    ]
    msgs = Transcript.from_parts(parts).to_messages("openai", fake_blob_store)
    assert isinstance(msgs[-2], ToolMessage)
    assert isinstance(msgs[-2].content, str)
    assert isinstance(msgs[-1], HumanMessage)


def test_openai_no_media_projection_unchanged(
    fake_blob_store: _InMemoryBlobStore,
) -> None:
    """openai + 无附件 ToolResult → 不生成额外 HumanMessage（零行为变化）。"""
    parts = [
        ToolCall(tool_call_id="1", tool_name="read", args={}),
        ToolResult(tool_call_id="1", tool_name="read", content="文本", status="ok"),
    ]
    msgs = Transcript.from_parts(parts).to_messages("openai", fake_blob_store)
    assert not any(isinstance(m, HumanMessage) for m in msgs)
