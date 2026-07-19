"""Unit tests for memory graph (B2).

TDD Steps 1-3:
  Step 1 — extract node: success path + parse-failure fallback
  Step 2 — write node: disk persistence with correct metadata
  Step 3 — full graph integration: mock LLM + real store → files on disk

Red line 1 compliance:
  - FakeClient mocks the LLM boundary (the allowed seam).
  - The extract node, write node, and build_memory_graph are NOT mocked —
    they are the tested contract.
  - MemoryStore(tmp_path) is real — it is the tested collaborator.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent_lg.llm.client import StructuredResult
from agent_lg.memory.models import ExtractedMemory, ExtractResult, Memory
from agent_lg.memory.store import MemoryStore


# ---------------------------------------------------------------------------
# FakeClient — mocks ONLY the LLM boundary
# ---------------------------------------------------------------------------

@dataclass
class FakeClient:
    """Minimal LLMClient stub.

    call_structured returns a pre-configured StructuredResult so tests never
    hit a real LLM.  The rest of the LLMClient Protocol is left unimplemented
    (tests don't need it).
    """
    _result: StructuredResult[Any]

    async def call_structured(
        self,
        *,
        schema: type,
        system: str,
        messages: list,
    ) -> StructuredResult[Any]:
        return self._result

    # satisfy Protocol duck-type — never called by memory graph
    async def call(self, **_: Any) -> AIMessage:  # type: ignore[override]
        raise NotImplementedError

    async def summarize(self, **_: Any) -> Any:  # type: ignore[override]
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_extracted_memory(
    name: str = "user-prefs",
    memory_type: str = "user",
    description: str = "User likes concise answers",
    body: str = "The user prefers short, direct responses.",
    update_target: str = "",
) -> ExtractedMemory:
    return ExtractedMemory(
        name=name,
        type=memory_type,  # type: ignore[arg-type]
        description=description,
        body=body,
        update_target=update_target,
    )


def _good_extract_result() -> ExtractResult:
    return ExtractResult(memories=[_make_extracted_memory()])


# ---------------------------------------------------------------------------
# Step 1 — extract node tests
# ---------------------------------------------------------------------------

class TestExtractNode:
    """Tests that the extract node calls the LLM and populates state['extracted']."""

    @pytest.mark.asyncio
    async def test_extract_success_populates_state(self, tmp_path: Path) -> None:
        """Happy path: LLM returns valid ExtractResult → state['extracted'] matches."""
        from agent_lg.memory.graph import build_memory_graph

        expected = _good_extract_result()
        client = FakeClient(_result=StructuredResult(parsed=expected, raw=None))
        store = MemoryStore(tmp_path / "memory")

        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        messages = [HumanMessage(content="I prefer concise answers.")]
        state = await graph.ainvoke(
            {"new_messages": messages, "manifest": "", "thread_id": "sess-1"}
        )

        extracted: ExtractResult = state["extracted"]
        assert extracted is not None
        assert len(extracted.memories) == 1
        assert extracted.memories[0].name == "user-prefs"

    @pytest.mark.asyncio
    async def test_extract_parse_failure_returns_empty(self, tmp_path: Path) -> None:
        """Parse failure (parsed=None) → empty ExtractResult, no crash."""
        from agent_lg.memory.graph import build_memory_graph

        parsing_err = ValueError("LLM returned invalid JSON")
        client = FakeClient(
            _result=StructuredResult(
                parsed=None,
                raw=AIMessage(content="bad output"),
                parsing_error=parsing_err,
            )
        )
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        messages = [HumanMessage(content="something")]
        state = await graph.ainvoke(
            {"new_messages": messages, "manifest": "", "thread_id": "sess-fail"}
        )

        extracted: ExtractResult = state["extracted"]
        assert extracted is not None
        assert extracted.memories == []

    @pytest.mark.asyncio
    async def test_extract_no_crash_when_parsed_none_no_error(self, tmp_path: Path) -> None:
        """parsed=None with no parsing_error (e.g. empty model response) → empty result."""
        from agent_lg.memory.graph import build_memory_graph

        client = FakeClient(
            _result=StructuredResult(parsed=None, raw=None, parsing_error=None)
        )
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        state = await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "sess-empty"}
        )
        assert state["extracted"].memories == []

    @pytest.mark.asyncio
    async def test_extract_passes_manifest_and_messages_to_llm(
        self, tmp_path: Path
    ) -> None:
        """The extract node must forward new_messages + manifest context to LLM."""

        class CapturingClient:
            received_messages: list = []
            received_system: str = ""

            async def call_structured(
                self, *, schema: type, system: str, messages: list
            ) -> StructuredResult[Any]:
                self.received_messages = list(messages)
                self.received_system = system
                return StructuredResult(parsed=ExtractResult(), raw=None)

            async def call(self, **_: Any) -> AIMessage:
                raise NotImplementedError

            async def summarize(self, **_: Any) -> Any:
                raise NotImplementedError

        from agent_lg.memory.graph import build_memory_graph

        capturing = CapturingClient()
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=capturing, store=store, today="2026-07-19")

        msg = HumanMessage(content="hello")
        manifest = "- [user-prefs](user-prefs.md) — user preferences"
        await graph.ainvoke(
            {"new_messages": [msg], "manifest": manifest, "thread_id": "t1"}
        )

        # The extract node must have called the LLM with messages
        assert len(capturing.received_messages) > 0
        # The manifest context must appear somewhere (messages or system)
        combined = capturing.received_system + " ".join(
            str(getattr(m, "content", "")) for m in capturing.received_messages
        )
        assert manifest in combined


# ---------------------------------------------------------------------------
# Step 2 — write node tests
# ---------------------------------------------------------------------------

class TestWriteNode:
    """Tests that the write node persists memories to disk with correct metadata."""

    @pytest.mark.asyncio
    async def test_write_creates_topic_file(self, tmp_path: Path) -> None:
        """write node produces a .md file named after the memory topic."""
        from agent_lg.memory.graph import build_memory_graph

        extract_result = _good_extract_result()
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "sess-write"}
        )

        topic_path = tmp_path / "memory" / "user-prefs.md"
        assert topic_path.exists(), f"expected {topic_path} to be created"

    @pytest.mark.asyncio
    async def test_write_embeds_origin_session_id(self, tmp_path: Path) -> None:
        """Written file frontmatter must carry origin_session_id = thread_id."""
        from agent_lg.memory.graph import build_memory_graph

        extract_result = _good_extract_result()
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        thread_id = "my-session-abc"
        await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": thread_id}
        )

        mem = store.read_memory("user-prefs.md")
        assert mem is not None
        assert mem.origin_session_id == thread_id

    @pytest.mark.asyncio
    async def test_write_embeds_created_at_today(self, tmp_path: Path) -> None:
        """Written file frontmatter must carry created_at = today injected into graph."""
        from agent_lg.memory.graph import build_memory_graph

        extract_result = _good_extract_result()
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        today = "2026-07-19"
        graph = build_memory_graph(client=client, store=store, today=today)

        await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "t"}
        )

        mem = store.read_memory("user-prefs.md")
        assert mem is not None
        assert mem.created_at == today

    @pytest.mark.asyncio
    async def test_write_preserves_body(self, tmp_path: Path) -> None:
        """Written file body must match what ExtractedMemory.body specified."""
        from agent_lg.memory.graph import build_memory_graph

        body_text = "The user prefers short, direct responses."
        extract_result = ExtractResult(
            memories=[_make_extracted_memory(body=body_text)]
        )
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "t"}
        )

        mem = store.read_memory("user-prefs.md")
        assert mem is not None
        assert mem.body == body_text

    @pytest.mark.asyncio
    async def test_write_uses_update_target_as_name_when_set(
        self, tmp_path: Path
    ) -> None:
        """update_target non-empty → the file is written under update_target (covers existing)."""
        from agent_lg.memory.graph import build_memory_graph

        em = _make_extracted_memory(
            name="new-topic",
            update_target="existing-prefs",
        )
        extract_result = ExtractResult(memories=[em])
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "t"}
        )

        # should land under update_target name, NOT original name
        assert (tmp_path / "memory" / "existing-prefs.md").exists()
        assert not (tmp_path / "memory" / "new-topic.md").exists()

    @pytest.mark.asyncio
    async def test_write_returns_written_filenames(self, tmp_path: Path) -> None:
        """state['written'] must list the file names that were written."""
        from agent_lg.memory.graph import build_memory_graph

        extract_result = _good_extract_result()
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        state = await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "t"}
        )

        assert "user-prefs.md" in state["written"]

    @pytest.mark.asyncio
    async def test_write_no_memories_writes_nothing(self, tmp_path: Path) -> None:
        """Empty ExtractResult → no files written, written=[]."""
        from agent_lg.memory.graph import build_memory_graph

        client = FakeClient(
            _result=StructuredResult(parsed=ExtractResult(), raw=None)
        )
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        state = await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "t"}
        )

        assert state["written"] == []
        md_files = list((tmp_path / "memory").glob("*.md")) if (tmp_path / "memory").exists() else []
        # only MEMORY.md or none — no topic files
        topic_files = [f for f in md_files if f.name != "MEMORY.md"]
        assert topic_files == []

    @pytest.mark.asyncio
    async def test_write_node_does_not_call_llm(self, tmp_path: Path) -> None:
        """The write node must be pure Python — LLM must NOT be called a second time."""

        call_count = 0

        class CountingClient:
            async def call_structured(
                self, *, schema: type, system: str, messages: list
            ) -> StructuredResult[Any]:
                nonlocal call_count
                call_count += 1
                return StructuredResult(parsed=_good_extract_result(), raw=None)

            async def call(self, **_: Any) -> AIMessage:
                raise NotImplementedError

            async def summarize(self, **_: Any) -> Any:
                raise NotImplementedError

        from agent_lg.memory.graph import build_memory_graph

        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(
            client=CountingClient(), store=store, today="2026-07-19"
        )
        await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "t"}
        )

        # extract node calls LLM once; write node must NOT add a second call
        assert call_count == 1


# ---------------------------------------------------------------------------
# Step 3 — full graph integration
# ---------------------------------------------------------------------------

class TestMemoryGraphIntegration:
    """End-to-end: real build_memory_graph + mock LLM + real MemoryStore."""

    @pytest.mark.asyncio
    async def test_full_graph_writes_file_and_index(self, tmp_path: Path) -> None:
        """Full pipeline: ainvoke → MEMORY.md + topic file both appear on disk."""
        from agent_lg.memory.graph import build_memory_graph

        em = ExtractedMemory(
            name="project-context",
            type="project",
            description="Main project is agents-langgraph",
            body="The project is a LangGraph-based agent called agent-lg.",
        )
        extract_result = ExtractResult(memories=[em])
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        messages = [
            HumanMessage(content="The main project is agents-langgraph."),
        ]
        state = await graph.ainvoke(
            {
                "new_messages": messages,
                "manifest": "",
                "thread_id": "integration-session",
            }
        )

        # disk checks
        topic_path = tmp_path / "memory" / "project-context.md"
        index_path = tmp_path / "memory" / "MEMORY.md"
        assert topic_path.exists()
        assert index_path.exists()

        # content checks via store
        mem = store.read_memory("project-context.md")
        assert mem is not None
        assert mem.name == "project-context"
        assert mem.type == "project"
        assert mem.origin_session_id == "integration-session"
        assert mem.created_at == "2026-07-19"
        assert "agent-lg" in mem.body

        # state checks
        assert state["extracted"].memories[0].name == "project-context"
        assert "project-context.md" in state["written"]

    @pytest.mark.asyncio
    async def test_full_graph_multiple_memories(self, tmp_path: Path) -> None:
        """Multiple memories in one ExtractResult → all land on disk."""
        from agent_lg.memory.graph import build_memory_graph

        mems = [
            ExtractedMemory(
                name="user-role",
                type="user",
                description="User is a backend engineer",
                body="Backend Python engineer.",
            ),
            ExtractedMemory(
                name="project-deadline",
                type="project",
                description="Project deadline is 2026-08-01",
                body="Deadline: 2026-08-01.",
            ),
        ]
        extract_result = ExtractResult(memories=mems)
        client = FakeClient(_result=StructuredResult(parsed=extract_result, raw=None))
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        state = await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "s2"}
        )

        assert (tmp_path / "memory" / "user-role.md").exists()
        assert (tmp_path / "memory" / "project-deadline.md").exists()
        assert len(state["written"]) == 2

    @pytest.mark.asyncio
    async def test_full_graph_parse_failure_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        """If LLM parse fails, the graph still completes without writing any files."""
        from agent_lg.memory.graph import build_memory_graph

        client = FakeClient(
            _result=StructuredResult(
                parsed=None,
                raw=AIMessage(content="oops"),
                parsing_error=ValueError("bad"),
            )
        )
        store = MemoryStore(tmp_path / "memory")
        graph = build_memory_graph(client=client, store=store, today="2026-07-19")

        state = await graph.ainvoke(
            {"new_messages": [], "manifest": "", "thread_id": "fail-session"}
        )

        assert state["extracted"].memories == []
        assert state["written"] == []
        memory_dir = tmp_path / "memory"
        if memory_dir.exists():
            topic_files = [
                f for f in memory_dir.glob("*.md") if f.name != "MEMORY.md"
            ]
            assert topic_files == []
