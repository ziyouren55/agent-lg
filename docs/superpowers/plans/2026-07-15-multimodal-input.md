# Multimodal Input Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a user attach images/PDFs to a message so the LLM sees them (images via vision, PDF via native document understanding on the anthropic protocol), using a provider-neutral `FilePart` + side-car blob storage + protocol-branching projection.

**Architecture:** Media bytes are stored content-addressed in a side-car `<archive_dir>/blobs/<sha256>.<ext>` directory; the transcript stores only a neutral `FilePart{mime, ref, filename}` (no bytes) so archive JSONL stays thin/greppable. At LLM-projection time (`Transcript.to_messages`), `FilePart` is read back from the blob and turned into a **LangChain-neutral multimodal content block** (`{type, source_type:"base64", mime_type, data}`); the ChatAnthropic / ChatOpenAI integration layer translates that to native wire. PDF is a provider-gated capability: allowed on anthropic, explicitly rejected (clean error) on openai/litellm this round.

**Tech Stack:** Python 3.11+, pydantic v2, LangGraph, langchain-anthropic, tiktoken. Zero new third-party deps this round (`hashlib`/`base64`/`pathlib` only). Package manager `uv` (`uv run pytest`, `uv run ruff check`).

## Global Constraints

- **Provider-neutral Part layer, single-point protocol branching.** `FilePart` contains NO provider fields; all protocol differences live only in `to_messages()`. (spec §1 core principle 1)
- **Bytes decoupled from transcript.** Transcript stores only `ref`; bytes live in the blob layer. JSONL must stay thin, greppable, and load without reading bytes. (spec §1 principle 2)
- **Images are first-class on all protocols; PDF is provider-gated.** Anthropic: native `document`. OpenAI/litellm: `raise MediaUnsupportedError` (do NOT hit the integration layer's raw exception). (spec §1 principle 3, §2.4, Q5)
- **Never feed base64 to tiktoken.** `_serialize_for_tokenize` and `estimate_chars` SKIP FilePart text; visual tokens use a separate conservative constant budget, never the tokenizer. (spec §2.5)
- **No bare `raise Exception`.** New exceptions `MediaError` / `MediaUnsupportedError` go in `errors/` under `AgentError`. (CLAUDE.md 编码规范, spec §4)
- **No `print()` for logging.** Use `logging.getLogger(__name__)`. (CLAUDE.md)
- **All public functions typed; avoid `Any`; structured data uses pydantic.** (CLAUDE.md)
- **Backward-compatible extension.** New params (`attachments`, `to_messages(protocol, archive_dir)`) are optional with defaults; pure-text / no-FilePart paths are byte-for-byte identical. (spec §2.7, §8 risk 1b)
- **Tests must not mock the layer under test.** Projection (`to_messages`) is the contract — integration/unit tests run it for real, never monkeypatch it; assert block *structure/semantics*, not counts. (spec §5, `mydocs/problems/2026-07-14-fake-test-audit.md` 红线)
- Size caps at the entry layer: image ≤10MB, PDF ≤32MB (align Anthropic). (spec §4)
- Anthropic image mimes: `image/jpeg`, `image/png`, `image/gif`, `image/webp`. PDF mime: `application/pdf`. (spec §背景)

---

### Task 1: Media exceptions

**Files:**
- Modify: `src/agent_lg/errors/types.py` (append after `ResumeError`, currently ends line 46)
- Modify: `src/agent_lg/errors/__init__.py` (add to import + `__all__`)
- Test: `tests/unit/errors/test_media_errors.py` (create)

**Interfaces:**
- Consumes: `agent_lg.errors.types.AgentError` (existing base class).
- Produces: `MediaError(AgentError)`, `MediaUnsupportedError(MediaError)`, both importable from `agent_lg.errors`.

- [ ] **Step 1: Write the failing test**

Create `tests/unit/errors/test_media_errors.py`:

```python
from agent_lg.errors import AgentError, MediaError, MediaUnsupportedError


def test_media_error_is_agent_error():
    assert issubclass(MediaError, AgentError)
    err = MediaError("blob gone")
    assert isinstance(err, AgentError)
    assert str(err) == "blob gone"


def test_media_unsupported_is_media_error():
    assert issubclass(MediaUnsupportedError, MediaError)
    assert issubclass(MediaUnsupportedError, AgentError)
    err = MediaUnsupportedError("PDF on openai unsupported")
    assert isinstance(err, MediaError)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/errors/test_media_errors.py -v`
Expected: FAIL with `ImportError: cannot import name 'MediaError'`.

- [ ] **Step 3: Add the exception classes**

In `src/agent_lg/errors/types.py`, append at the end of the file:

```python


class MediaError(AgentError):
    """媒体(图片/PDF)子系统错误的统一边界。

    例如 blob ref 悬空(load_blob 找不到字节)、mime 无法推 ext 等。
    投影层捕获后可降级成文本占位,不让整轮崩。
    """


class MediaUnsupportedError(MediaError):
    """当前 provider 协议不支持该媒体类型(如 PDF 在 openai 协议下)。

    投影层提前拦截,给干净降级信息,而非撞集成层 raw UnsupportedFunctionalityError。
    """
```

In `src/agent_lg/errors/__init__.py`, add `MediaError` and `MediaUnsupportedError` to both the `from agent_lg.errors.types import (...)` block and `__all__` (keep alphabetical ordering consistent with the existing list — insert `MediaError`, `MediaUnsupportedError` after `McpError`):

```python
from agent_lg.errors.types import (
    AgentError,
    CompactionError,
    ConfigError,
    McpError,
    MediaError,
    MediaUnsupportedError,
    ResumeError,
    SessionLockError,
    ToolError,
)

__all__ = [
    "AgentError",
    "CompactionError",
    "ConfigError",
    "McpError",
    "MediaError",
    "MediaUnsupportedError",
    "ResumeError",
    "SessionLockError",
    "ToolError",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/errors/test_media_errors.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/errors/types.py src/agent_lg/errors/__init__.py tests/unit/errors/test_media_errors.py
git commit -m "feat(errors): add MediaError / MediaUnsupportedError"
```

---

### Task 2: Blob layer (content-addressed side-car storage)

**Files:**
- Create: `src/agent_lg/media/__init__.py`
- Create: `src/agent_lg/media/blob.py`
- Test: `tests/unit/media/test_blob.py` (create)

**Interfaces:**
- Consumes: `agent_lg.errors.MediaError` (Task 1).
- Produces:
  - `store_blob(archive_dir: Path, data: bytes, mime: str) -> str` — writes `<archive_dir>/blobs/<sha256>.<ext>`, returns ref `"blob:<sha256>"`. Idempotent (skips write if file exists).
  - `load_blob(archive_dir: Path, ref: str) -> bytes` — reads back; raises `MediaError` if the blob file is missing or `ref` malformed.
  - `blob_path(archive_dir: Path, ref: str) -> Path` — resolves ref to the on-disk path (ext recovered by globbing `<sha256>.*`).
  - `MIME_TO_EXT: dict[str, str]` — mime → extension map.

- [ ] **Step 1: Write the failing test**

Create `tests/unit/media/test_blob.py`:

```python
import pytest

from agent_lg.errors import MediaError
from agent_lg.media.blob import blob_path, load_blob, store_blob


def test_store_then_load_round_trip(tmp_path):
    data = b"\x89PNG\r\n\x1a\n fake png bytes"
    ref = store_blob(tmp_path, data, "image/png")
    assert ref.startswith("blob:")
    assert load_blob(tmp_path, ref) == data


def test_content_address_dedupes_identical_bytes(tmp_path):
    data = b"same bytes"
    ref1 = store_blob(tmp_path, data, "image/png")
    ref2 = store_blob(tmp_path, data, "image/png")
    assert ref1 == ref2  # same content -> same hash -> same ref
    # only one file on disk
    blobs = list((tmp_path / "blobs").iterdir())
    assert len(blobs) == 1


def test_ext_derived_from_mime(tmp_path):
    ref = store_blob(tmp_path, b"pdf", "application/pdf")
    assert blob_path(tmp_path, ref).suffix == ".pdf"
    ref_jpg = store_blob(tmp_path, b"jpg", "image/jpeg")
    assert blob_path(tmp_path, ref_jpg).suffix == ".jpg"


def test_unknown_mime_uses_bin_ext(tmp_path):
    ref = store_blob(tmp_path, b"x", "application/octet-stream")
    assert blob_path(tmp_path, ref).suffix == ".bin"


def test_load_missing_blob_raises_media_error(tmp_path):
    with pytest.raises(MediaError):
        load_blob(tmp_path, "blob:deadbeef")


def test_load_malformed_ref_raises_media_error(tmp_path):
    with pytest.raises(MediaError):
        load_blob(tmp_path, "not-a-blob-ref")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/media/test_blob.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.media'`.

- [ ] **Step 3: Implement the blob module**

Create `src/agent_lg/media/__init__.py`:

```python
"""媒体(图片/PDF)旁挂字节存储。纯字节层,零业务逻辑。

transcript 只存 ref("blob:<sha256>"),字节在 <archive_dir>/blobs/ 目录,
content-address 去重。设计见 mydocs/specs/2026-07-15-multimodal-input-design.md §2.2。
"""

from agent_lg.media.blob import blob_path, load_blob, store_blob

__all__ = ["blob_path", "load_blob", "store_blob"]
```

Create `src/agent_lg/media/blob.py`:

```python
"""content-address blob 存储:字节写 <archive_dir>/blobs/<sha256>.<ext>。

同内容同 hash → 天然去重,重复 store 幂等。ref 形态 "blob:<sha256>"。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from agent_lg.errors import MediaError

# mime → 文件扩展名。未知 mime 落 .bin(仍可 load,只是不带语义后缀)。
MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
    "application/pdf": "pdf",
}
_REF_PREFIX = "blob:"


def _ext_for_mime(mime: str) -> str:
    return MIME_TO_EXT.get(mime, "bin")


def _hash_from_ref(ref: str) -> str:
    """ref "blob:<sha256>" → "<sha256>"。形态非法抛 MediaError。"""
    if not ref.startswith(_REF_PREFIX):
        raise MediaError(f"malformed blob ref: {ref!r}")
    digest = ref[len(_REF_PREFIX):]
    if not digest:
        raise MediaError(f"empty blob hash in ref: {ref!r}")
    return digest


def store_blob(archive_dir: Path, data: bytes, mime: str) -> str:
    """字节写 <archive_dir>/blobs/<sha256>.<ext>,返回 ref "blob:<sha256>"。

    content-address:同内容 → 同 hash → 同 ref;已存在则跳过写(幂等去重)。
    """
    digest = hashlib.sha256(data).hexdigest()
    blobs_dir = archive_dir / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    path = blobs_dir / f"{digest}.{_ext_for_mime(mime)}"
    if not path.exists():
        path.write_bytes(data)
    return f"{_REF_PREFIX}{digest}"


def blob_path(archive_dir: Path, ref: str) -> Path:
    """ref → 磁盘路径。ext 靠 glob <sha256>.* 恢复(store 时按 mime 定的)。

    找不到任何匹配文件抛 MediaError。
    """
    digest = _hash_from_ref(ref)
    blobs_dir = archive_dir / "blobs"
    matches = sorted(blobs_dir.glob(f"{digest}.*"))
    if not matches:
        raise MediaError(f"blob not found for ref {ref!r} under {blobs_dir}")
    return matches[0]


def load_blob(archive_dir: Path, ref: str) -> bytes:
    """ref → 读回字节。ref 非法或文件缺失抛 MediaError。"""
    return blob_path(archive_dir, ref).read_bytes()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/media/test_blob.py -v`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/media/ tests/unit/media/test_blob.py
git commit -m "feat(media): content-addressed blob store/load side-car layer"
```

---

### Task 3: FilePart + both Part unions

**Files:**
- Modify: `src/agent_lg/transcript/parts.py` (add class after `Cancelled` at line 84; extend `Part` union at line 87)
- Modify: `src/agent_lg/transcript/__init__.py` (export `FilePart`)
- Modify: `src/agent_lg/archive/reader.py` (add `FilePart` to `_PartUnion` at lines 33-43 AND to the import at lines 15-26)
- Test: `tests/unit/transcript/test_file_part.py` (create)

**Interfaces:**
- Consumes: `agent_lg.transcript.parts._PartBase` (existing frozen base).
- Produces: `FilePart` with fields `type: Literal["file"]="file"`, `mime: str`, `ref: str`, `filename: str | None = None`; added to `Part` union and archive `_PartUnion` (both discriminated on `type`).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/transcript/test_file_part.py`:

```python
import pydantic
import pytest

from agent_lg.transcript import FilePart, Part


def test_file_part_defaults_and_fields():
    p = FilePart(mime="image/png", ref="blob:abc")
    assert p.type == "file"
    assert p.mime == "image/png"
    assert p.ref == "blob:abc"
    assert p.filename is None


def test_file_part_is_frozen():
    p = FilePart(mime="image/png", ref="blob:abc")
    with pytest.raises(pydantic.ValidationError):
        p.mime = "image/jpeg"


def test_file_part_json_round_trip():
    p = FilePart(mime="application/pdf", ref="blob:xyz", filename="doc.pdf")
    dumped = p.model_dump_json()
    loaded = FilePart.model_validate_json(dumped)
    assert loaded == p


def test_file_part_deserializes_through_part_union():
    # archive reader path: raw dict with type discriminator resolves to FilePart
    from pydantic import TypeAdapter
    adapter = TypeAdapter(Part)
    obj = adapter.validate_python(
        {"type": "file", "mime": "image/png", "ref": "blob:abc",
         "id": "x", "timestamp": "2026-07-15T00:00:00Z"}
    )
    assert isinstance(obj, FilePart)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/transcript/test_file_part.py -v`
Expected: FAIL with `ImportError: cannot import name 'FilePart'`.

- [ ] **Step 3: Add FilePart to parts.py**

In `src/agent_lg/transcript/parts.py`, insert after the `Cancelled` class (after line 84, before the `Part = ...` union line):

```python


class FilePart(_PartBase):
    """用户输入里的媒体附件(图片/PDF)。中立表示,不绑 provider。

    字节不在这里 —— ref 指向 blob 层(<archive>/blobs/<hash>.<ext>)。
    图片和 PDF 同型,靠 mime 区分(照 opencode FilePart 思路)。
    设计见 mydocs/specs/2026-07-15-multimodal-input-design.md §2.1。
    """
    type: Literal["file"] = "file"
    mime: str                    # "image/png" | "image/jpeg" | "application/pdf" | ...
    ref: str                     # blob 引用: "blob:<sha256>"
    filename: str | None = None  # 原始文件名(展示 + PDF 部分 provider 需要)
```

Then change the `Part` union line (was line 87) to add `FilePart`:

```python
Part = UserText | AssistantText | ToolCall | ToolResult | StepStart | TurnEnd | Compaction | Cancelled | FilePart
```

- [ ] **Step 4: Export FilePart from the transcript package**

Read `src/agent_lg/transcript/__init__.py` first. Add `FilePart` to its `from .parts import (...)` block and its `__all__` list (place it alongside the other Part exports, e.g. after `Cancelled`).

- [ ] **Step 5: Add FilePart to the archive reader union**

In `src/agent_lg/archive/reader.py`, add `FilePart` to the transcript import (lines 15-26) and to `_PartUnion` (lines 33-43):

```python
from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Compaction,
    FilePart,
    Part,
    StepStart,
    ToolCall,
    ToolResult,
    Transcript,
    TurnEnd,
    UserText,
)
```

```python
_PartUnion = Annotated[
    UserText
    | AssistantText
    | ToolCall
    | ToolResult
    | StepStart
    | TurnEnd
    | Compaction
    | Cancelled
    | FilePart,
    Field(discriminator="type"),
]
```

- [ ] **Step 6: Run test to verify it passes**

Run: `uv run pytest tests/unit/transcript/test_file_part.py -v`
Expected: PASS (4 passed).

- [ ] **Step 7: Run the archive reader tests to confirm no regression**

Run: `uv run pytest tests/unit/archive/ tests/unit/transcript/ -q`
Expected: PASS (all existing archive + transcript tests still green; the new union member is additive).

- [ ] **Step 8: Commit**

```bash
git add src/agent_lg/transcript/parts.py src/agent_lg/transcript/__init__.py src/agent_lg/archive/reader.py tests/unit/transcript/test_file_part.py
git commit -m "feat(transcript): add neutral FilePart to Part + archive reader unions"
```

---

### Task 4: Projection — `to_messages()` FilePart → neutral multimodal block

**Files:**
- Modify: `src/agent_lg/transcript/_internal.py` (add `_file_part_to_block` helper + export)
- Modify: `src/agent_lg/transcript/transcript.py` (`to_messages` gains optional `protocol`/`archive_dir`, groups UserText+FilePart into one HumanMessage with block list; `derive_for_llm` threads params through)
- Test: `tests/unit/transcript/test_to_messages_multimodal.py` (create)

**Interfaces:**
- Consumes: `FilePart` (Task 3), `load_blob` (Task 2), `MediaError`/`MediaUnsupportedError` (Task 1).
- Produces:
  - `_file_part_to_block(part: FilePart, protocol: str, archive_dir: Path) -> dict` in `_internal.py` (raises `MediaError`/`MediaUnsupportedError`).
  - `_file_part_block_or_placeholder(part, protocol, archive_dir) -> dict` in `_internal.py` — wraps the above, catching `MediaError` (incl. `MediaUnsupportedError`) and returning a text placeholder block so one bad attachment never crashes the turn (spec §4).
  - `Transcript.to_messages(protocol: str | None = None, archive_dir: "Path | None" = None) -> list[BaseMessage]` — when both are provided, FilePart is expanded to a media block and adjacent UserText+FilePart merge into ONE `HumanMessage(content=[blocks])`. When `protocol`/`archive_dir` is `None`, FilePart is skipped (text-only paths unchanged, byte-for-byte).
  - `Transcript.derive_for_llm(protocol: str | None = None, archive_dir: "Path | None" = None)` — forwards to `filter_compacted().to_messages(protocol, archive_dir)`.

> **Design note (spec §2.4 option A vs B → A, refined):** `protocol`/`archive_dir` are **optional with `None` defaults**, not required. Text-only call sites (reflection node, compaction runner, tools node) pass nothing and behave identically. Only the LLM-input path in `call_llm` (Task 6) passes real values. This limits the ripple to exactly the media-carrying site — matches the Global Constraint on backward compatibility.

> **Neutral-format dependency:** Step 0 (§7 of the spec) must have confirmed the LangChain neutral format (`source_type`/`mime_type`/`data`, PDF `type:"file"`) works with the installed `langchain-anthropic`. If Step 0 showed the local version rejects it, this task's `_file_part_to_block` must emit hand-written native wire instead (spec §8 risk 1) — the controller resolves this before dispatching Task 4.

- [ ] **Step 1: Write the failing test**

Create `tests/unit/transcript/test_to_messages_multimodal.py`:

```python
import base64

import pytest
from langchain_core.messages import HumanMessage

from agent_lg.errors import MediaUnsupportedError
from agent_lg.media.blob import store_blob
from agent_lg.transcript import FilePart, Transcript, UserText


def _seed_image(tmp_path) -> FilePart:
    ref = store_blob(tmp_path, b"raw-image-bytes", "image/png")
    return FilePart(mime="image/png", ref=ref, filename="arch.png")


def test_text_only_unchanged_when_no_protocol(tmp_path):
    # No protocol/archive_dir -> FilePart skipped, text-only behaviour identical.
    t = Transcript.from_parts([UserText(content="hi"), _seed_image(tmp_path)])
    msgs = t.to_messages()
    assert len(msgs) == 1
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "hi"  # still a plain str, no blocks


def test_usertext_plus_filepart_merge_into_one_human_message(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([UserText(content="看看这张图"), fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    assert len(msgs) == 1
    hm = msgs[0]
    assert isinstance(hm, HumanMessage)
    assert isinstance(hm.content, list)
    # text block + image block, in order
    assert hm.content[0] == {"type": "text", "text": "看看这张图"}
    img = hm.content[1]
    assert img["type"] == "image"
    assert img["source_type"] == "base64"
    assert img["mime_type"] == "image/png"
    assert base64.b64decode(img["data"]) == b"raw-image-bytes"


def test_anthropic_pdf_produces_file_block(tmp_path):
    ref = store_blob(tmp_path, b"%PDF-1.4 fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="doc.pdf")
    t = Transcript.from_parts([UserText(content="读这个"), fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    blocks = msgs[0].content
    pdf_block = blocks[1]
    assert pdf_block["type"] == "file"
    assert pdf_block["source_type"] == "base64"
    assert pdf_block["mime_type"] == "application/pdf"


def test_openai_pdf_degrades_to_text_placeholder(tmp_path):
    # spec §4: projection layer catches MediaUnsupportedError and degrades to a
    # text placeholder instead of crashing the whole turn.
    ref = store_blob(tmp_path, b"%PDF-1.4 fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="doc.pdf")
    t = Transcript.from_parts([UserText(content="读这个"), fp])
    msgs = t.to_messages(protocol="openai", archive_dir=tmp_path)
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "doc.pdf" in block["text"]  # placeholder names the file


def test_dangling_blob_degrades_to_text_placeholder(tmp_path):
    # spec §4: blob ref 悬空(load_blob 抛 MediaError)-> 文本占位,不让整轮崩。
    fp = FilePart(mime="image/png", ref="blob:deadbeef", filename="gone.png")
    t = Transcript.from_parts([UserText(content="看图"), fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "gone.png" in block["text"]


def test_helper_raises_media_unsupported_directly(tmp_path):
    # The helper itself still raises; to_messages is what degrades. Unit-test the
    # raising contract directly so both layers are covered.
    from agent_lg.transcript._internal import _file_part_to_block
    ref = store_blob(tmp_path, b"%PDF fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="d.pdf")
    with pytest.raises(MediaUnsupportedError):
        _file_part_to_block(fp, "openai", tmp_path)


def test_openai_image_produces_neutral_image_block(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([UserText(content="pic"), fp])
    msgs = t.to_messages(protocol="openai", archive_dir=tmp_path)
    img = msgs[0].content[1]
    # neutral block; ChatOpenAI integration layer adds the data: URI prefix downstream
    assert img["type"] == "image"
    assert img["source_type"] == "base64"
    assert img["mime_type"] == "image/png"


def test_filepart_alone_without_usertext_still_projects(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    assert len(msgs) == 1
    assert msgs[0].content[0]["type"] == "image"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/transcript/test_to_messages_multimodal.py -v`
Expected: FAIL — `to_messages()` does not accept `protocol=`; text-only test may pass but multimodal tests fail with `TypeError: to_messages() got an unexpected keyword argument 'protocol'`.

- [ ] **Step 3: Add the block-builder helper to `_internal.py`**

In `src/agent_lg/transcript/_internal.py`, add the import at the top (after the existing `from langchain_core.messages import AIMessage`):

```python
import base64
from pathlib import Path

from agent_lg.errors import MediaUnsupportedError
from agent_lg.media.blob import load_blob
```

Add `FilePart` to the `from .parts import (...)` line:

```python
from .parts import Cancelled, FilePart, Part, StepStart, ToolCall
```

Add the helper function (place it after `_cancelled_to_ai_message`):

```python
def _file_part_to_block(part: FilePart, protocol: str, archive_dir: Path) -> dict:
    """FilePart → LangChain 中立多模态 block(不手写各家 wire)。

    图片:所有协议放行,产 {type:"image", source_type:"base64", mime_type, data}。
    PDF:仅 anthropic 放行(产 {type:"file",...},集成层翻成 native document);
        openai/litellm 抛 MediaUnsupportedError(提前拦,不撞集成层 raw 异常)。
    data 是纯 base64(无 data: URI 前缀);加前缀的差异由集成层按协议处理。

    设计见 mydocs/specs/2026-07-15-multimodal-input-design.md §2.4。
    """
    data_b64 = base64.b64encode(load_blob(archive_dir, part.ref)).decode()
    if part.mime.startswith("image/"):
        return {
            "type": "image",
            "source_type": "base64",
            "mime_type": part.mime,
            "data": data_b64,
        }
    if part.mime == "application/pdf":
        if protocol != "anthropic":
            raise MediaUnsupportedError(
                f"PDF 在 {protocol} 协议下暂不支持,见 spec §2.4"
            )
        return {
            "type": "file",
            "source_type": "base64",
            "mime_type": part.mime,
            "data": data_b64,
        }
    raise MediaUnsupportedError(f"unsupported mime {part.mime}")


def _file_part_block_or_placeholder(
    part: FilePart, protocol: str, archive_dir: Path
) -> dict:
    """投影单个 FilePart;blob 悬空 / provider 不支持时降级成文本占位 block。

    spec §4:不让单个坏附件崩掉整轮。MediaError(含 MediaUnsupportedError 子类)
    一律捕获,产 {type:"text", text:"[附件缺失/不支持: <filename>]"} 并 log warning。
    """
    try:
        return _file_part_to_block(part, protocol, archive_dir)
    except MediaError as exc:  # MediaUnsupportedError 是 MediaError 子类
        name = part.filename or part.ref
        _logger.warning("FilePart 降级成文本占位 (%s): %s", name, exc)
        return {"type": "text", "text": f"[附件缺失或不支持: {name}]"}
```

The helper needs a module logger and the `MediaError` import — add near the top of `_internal.py`:

```python
import logging

from agent_lg.errors import MediaError, MediaUnsupportedError

_logger = logging.getLogger(__name__)
```

Add both `_file_part_to_block` and `_file_part_block_or_placeholder` to `__all__` in `_internal.py`.

- [ ] **Step 4: Update `to_messages` and `derive_for_llm` in `transcript.py`**

In `src/agent_lg/transcript/transcript.py`:

Add to the imports: `from pathlib import Path` at top and `FilePart` in the `from .parts import (...)` block, and `_file_part_block_or_placeholder` in the `from ._internal import (...)` block.

Change the `to_messages` signature and add FilePart handling. The key change: when a `UserText` is encountered and `protocol`/`archive_dir` are set, look ahead for immediately-following `FilePart`s and build a single block-list `HumanMessage`. A standalone `FilePart` (no preceding UserText) also becomes a block-list `HumanMessage`. When params are `None`, `FilePart` is skipped entirely.

Replace the `def to_messages(self) -> list[BaseMessage]:` method with:

```python
    def to_messages(
        self,
        protocol: str | None = None,
        archive_dir: "Path | None" = None,
    ) -> list[BaseMessage]:
        """裸投影,不做 compaction 过滤。tools 节点 derived_messages 用这个。

        protocol/archive_dir 同时给出时,FilePart 投成 LangChain 中立多模态 block,
        且连续的 UserText + FilePart 合成一个 HumanMessage(content=blocks 列表)。
        两者为 None(文字路径 / tools 节点)时 FilePart 被跳过,文字投影逐字不变。

        分组规则(文字部分不变):
          - AssistantText 往后收连续 ToolCall 合成一个 AIMessage
          - UserText:若 media 模式且后随 FilePart,则本条 + 连续 FilePart 合成
            一个 block-list HumanMessage;否则纯 str HumanMessage
          - 独立 FilePart(前无 UserText):media 模式下自成 block-list HumanMessage;
            非 media 模式跳过
          - ToolResult / TurnEnd / StepStart / Cancelled 同原逻辑
        """
        media_mode = protocol is not None and archive_dir is not None
        transcript = self.parts
        messages: list[BaseMessage] = []
        i = 0
        n = len(transcript)
        while i < n:
            part = transcript[i]
            if isinstance(part, UserText):
                i += 1
                if media_mode:
                    blocks: list[dict] = [{"type": "text", "text": part.content}]
                    while i < n and isinstance(transcript[i], FilePart):
                        blocks.append(
                            _file_part_block_or_placeholder(transcript[i], protocol, archive_dir)
                        )
                        i += 1
                    if len(blocks) > 1:
                        messages.append(HumanMessage(content=blocks))
                    else:
                        messages.append(HumanMessage(content=part.content))
                else:
                    messages.append(HumanMessage(content=part.content))
                continue
            if isinstance(part, FilePart):
                if media_mode:
                    blocks = [_file_part_block_or_placeholder(part, protocol, archive_dir)]
                    i += 1
                    while i < n and isinstance(transcript[i], FilePart):
                        blocks.append(
                            _file_part_block_or_placeholder(transcript[i], protocol, archive_dir)
                        )
                        i += 1
                    messages.append(HumanMessage(content=blocks))
                else:
                    i += 1
                continue
            if isinstance(part, ToolResult):
                messages.append(ToolMessage(
                    content=part.content,
                    tool_call_id=part.tool_call_id,
                    name=part.tool_name,
                    status=_map_tool_status(part.status),
                ))
                i += 1
                continue
            if isinstance(part, (StepStart, TurnEnd)):
                i += 1
                continue
            if isinstance(part, AssistantText):
                if part.metadata.get("is_summary"):
                    messages.append(SystemMessage(
                        content=_SUMMARY_WRAPPER.format(summary=part.content)
                    ))
                    i += 1
                    continue
                content = part.content
                i += 1
                tool_calls, advance = _collect_following_tool_calls(transcript, i)
                i += advance
                messages.append(_make_ai_message(content, tool_calls))
                continue
            if isinstance(part, ToolCall):
                tool_calls, advance = _collect_following_tool_calls(transcript, i)
                i += advance
                messages.append(_make_ai_message("", tool_calls))
                continue
            if isinstance(part, Cancelled):
                messages.append(_cancelled_to_ai_message(part))
                i += 1
                continue
            i += 1
        return messages
```

Change `derive_for_llm` to thread the params:

```python
    def derive_for_llm(
        self,
        protocol: str | None = None,
        archive_dir: "Path | None" = None,
    ) -> list[BaseMessage]:
        """LLM 视图:filter_compacted 后投影。

        protocol/archive_dir 透传给 to_messages,让 FilePart 投成多模态 block。
        不做协议合法化。调用方应在结果上显式调 prepare_messages。
        """
        return self.filter_compacted().to_messages(protocol, archive_dir)
```

Leave `derive_for_reflect` as `return self.derive_for_llm()` — reflect is text-only (spec non-goal), so no params needed.

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/unit/transcript/test_to_messages_multimodal.py -v`
Expected: PASS (8 passed).

- [ ] **Step 6: Run the full transcript suite for regression**

Run: `uv run pytest tests/unit/transcript/ -q`
Expected: PASS (existing `to_messages`/`derive_for_llm` tests still green — the `None` defaults preserve old behaviour).

- [ ] **Step 7: Commit**

```bash
git add src/agent_lg/transcript/_internal.py src/agent_lg/transcript/transcript.py tests/unit/transcript/test_to_messages_multimodal.py
git commit -m "feat(transcript): project FilePart to neutral multimodal block, PDF provider-gated"
```

---

### Task 5: Token estimation — FilePart branch + visual budget

**Files:**
- Modify: `src/agent_lg/compaction/estimate.py` (import `FilePart`; add branch in `estimate_chars` line 51-61 and `_serialize_for_tokenize` line 142-153; add visual-token constant + inclusion in `estimate_tokens`)
- Test: `tests/unit/compaction/test_estimate_multimodal.py` (create)

**Interfaces:**
- Consumes: `FilePart` (Task 3).
- Produces:
  - `estimate_chars` counts FilePart as 0 (no TypeError).
  - `_serialize_for_tokenize` skips FilePart (never feeds base64 to tiktoken).
  - `estimate_tokens` adds a conservative per-FilePart visual budget (`_VISUAL_TOKENS_IMAGE = 1600`, `_VISUAL_TOKENS_PDF = 2000`) to the result on BOTH the tokenizer and chars paths.

- [ ] **Step 1: Write the failing test**

Create `tests/unit/compaction/test_estimate_multimodal.py`:

```python
from agent_lg.compaction.estimate import (
    _serialize_for_tokenize,
    estimate_chars,
    estimate_tokens,
)
from agent_lg.transcript import FilePart, UserText


def test_estimate_chars_counts_filepart_as_zero():
    # FilePart must not raise TypeError and contributes no chars.
    parts = [UserText(content="hi"), FilePart(mime="image/png", ref="blob:a")]
    assert estimate_chars(parts) == len("hi")


def test_serialize_skips_filepart_never_feeds_base64():
    parts = [UserText(content="hi"), FilePart(mime="image/png", ref="blob:a")]
    text = _serialize_for_tokenize(parts)
    assert "blob:" not in text  # ref never enters tokenizer text
    assert text == "hi"


def test_estimate_tokens_adds_visual_budget_for_image():
    text_only = estimate_tokens([UserText(content="hi")]).tokens
    with_image = estimate_tokens(
        [UserText(content="hi"), FilePart(mime="image/png", ref="blob:a")]
    ).tokens
    # image adds a conservative fixed budget (>= 1000, well above tiktoken noise)
    assert with_image - text_only >= 1000


def test_estimate_tokens_adds_larger_budget_for_pdf():
    with_pdf = estimate_tokens(
        [FilePart(mime="application/pdf", ref="blob:p")]
    ).tokens
    with_image = estimate_tokens(
        [FilePart(mime="image/png", ref="blob:a")]
    ).tokens
    assert with_pdf >= with_image  # PDF budget >= image budget
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/compaction/test_estimate_multimodal.py -v`
Expected: FAIL — `estimate_chars` raises `TypeError: estimate_chars: unhandled Part type FilePart`.

- [ ] **Step 3: Add FilePart handling to estimate.py**

In `src/agent_lg/compaction/estimate.py`:

Add `FilePart` to the `from agent_lg.transcript.parts import (...)` block (lines 14-24).

Add the visual-token constants after the `_ENC` block (after line 41):

```python
# 视觉 token 保守常量:tiktoken 估不了视觉 token(模型架构+分辨率决定),
# 且绝不能把 base64 喂 cl100k_base(会算出几万假 token)。宁高勿低防溢出。
# 精确视觉 token(Anthropic 宽×高/750、PDF 页数)记 Future(spec §2.5)。
_VISUAL_TOKENS_IMAGE = 1600
_VISUAL_TOKENS_PDF = 2000


def _visual_token_budget(transcript: list[Part]) -> int:
    """累加 transcript 里 FilePart 的保守视觉 token 预算(不经分词器)。"""
    total = 0
    for p in transcript:
        if isinstance(p, FilePart):
            if p.mime == "application/pdf":
                total += _VISUAL_TOKENS_PDF
            else:
                total += _VISUAL_TOKENS_IMAGE
    return total
```

In `estimate_chars`, add a FilePart branch to the `elif` chain (before the `else: raise TypeError`):

```python
        elif isinstance(part, FilePart):
            pass  # 媒体字节不算 chars(chars 语义对媒体不适用)
        elif isinstance(part, (StepStart, TurnEnd, Compaction, Cancelled)):
            pass
```

In `_serialize_for_tokenize`, add a FilePart branch (before the `else: raise TypeError`):

```python
        elif isinstance(p, FilePart):
            pass  # 绝不喂 base64 给 tokenizer(spec §2.5)
        elif isinstance(p, (StepStart, TurnEnd, Compaction, Cancelled)):
            pass  # structural markers, no text content
```

In `estimate_tokens`, add the visual budget to BOTH return paths. In the `chars` path (line 106-112):

```python
    if _ENC is None:
        chars_total = estimate_chars(transcript)
        if tools_schema_text:
            chars_total += len(tools_schema_text)
        if system_prompt_text:
            chars_total += len(system_prompt_text)
        return TokenEstimate(
            tokens=chars_total // 4 + _visual_token_budget(transcript),
            precision="chars",
        )
```

In the tokenizer path (line 122-126):

```python
    raw = len(_ENC.encode(text)) if text else 0
    return TokenEstimate(
        tokens=int(raw * calibration) + _visual_token_budget(transcript),
        precision="tokenizer",
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/compaction/test_estimate_multimodal.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Run the compaction estimate suite for regression**

Run: `uv run pytest tests/unit/compaction/ -q`
Expected: PASS (existing estimate tests unchanged — text-only transcripts get `_visual_token_budget == 0`).

- [ ] **Step 6: Commit**

```bash
git add src/agent_lg/compaction/estimate.py tests/unit/compaction/test_estimate_multimodal.py
git commit -m "feat(compaction): FilePart token budget, skip base64 in tokenizer"
```

---

### Task 6: Thread `attachments` through entry + inject protocol/archive_dir at call_llm

**Files:**
- Modify: `src/agent_lg/graphs/state.py` (`initial_react_state` gains `attachments` param, line 52-66)
- Modify: `src/agent_lg/runtime/turn.py` (`run_turn` gains `attachments` param, line 422-432; seed transcript + archive entry parts include attachments, lines 474-484)
- Modify: `src/agent_lg/graphs/react.py` (`call_llm` at line 270: pass `protocol`/`archive_dir` into `derive_for_llm`; capture them in the `make_call_llm_node` factory from `settings`)
- Test: `tests/integration/transcript/test_multimodal_turn.py` (create)

**Interfaces:**
- Consumes: `FilePart` (Task 3), `derive_for_llm(protocol, archive_dir)` (Task 4), `resolve_client_protocol` (`agent_lg.llm.factory`), `resolve_archive_dir` (`agent_lg.archive.paths`).
- Produces:
  - `initial_react_state(user_input: str, attachments: list[FilePart] | None = None) -> ReactState` — seeds transcript `[UserText(user_input), *attachments]`.
  - `run_turn(..., attachments: list[FilePart] | None = None)` — threads attachments into the seed transcript (both CLI and web branches) and into `_entry_archive_parts`.

> **Note on which node injects media:** The LLM-input path is `call_llm` at `react.py:270` (`derive_for_llm`). The tools node at `react.py:326` (`to_messages()`) is a *dispatch read path* — it only needs the last AIMessage's tool_calls, NOT media blocks — so leave it as `to_messages()` with no args. Do not touch the tools node.

- [ ] **Step 1: Write the failing integration test**

Create `tests/integration/transcript/test_multimodal_turn.py`:

```python
"""真 build_react_graph + fake LLM + 真 blob:带 FilePart 的 turn 投影出多模态 block。

不 monkeypatch to_messages(投影是被测契约,审计红线)。断言 call_llm 收到的
HumanMessage.content 是 blocks 列表且含真 base64。
"""
from __future__ import annotations

import base64
from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage

from agent_lg.media.blob import store_blob
from agent_lg.transcript import FilePart


class _CapturingFakeLLM(FakeMessagesListChatModel):
    """记录每次 call 收到的 messages,验证投影出的多模态 content。"""

    captured: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_CapturingFakeLLM":
        return self


@pytest.mark.asyncio
async def test_turn_with_image_projects_blocks_into_human_message(tmp_path, monkeypatch):
    # This test drives run_turn with an image attachment through the real graph
    # and asserts the fake LLM received a block-list HumanMessage with real base64.
    # See implementer note: wire the graph with settings.archive_dir=tmp_path,
    # LLM_API_PROVIDER=anthropic, fake LLM; call run_turn(..., attachments=[fp]);
    # assert the captured messages contain a HumanMessage whose content is a list
    # with an {"type":"image", "data": <base64 of b"img-bytes">} block.
    ref = store_blob(tmp_path, b"img-bytes", "image/png")
    fp = FilePart(mime="image/png", ref=ref, filename="x.png")
    # ... construct settings(archive_dir=tmp_path, LLM_API_PROVIDER="anthropic"),
    #     build graph with a capturing fake LLM, run one turn with attachments=[fp],
    #     then:
    # captured = <the HumanMessage the LLM received>
    # assert isinstance(captured.content, list)
    # img = next(b for b in captured.content if b.get("type") == "image")
    # assert base64.b64decode(img["data"]) == b"img-bytes"
    assert fp.ref == ref  # placeholder until wired; replace with the assertions above
```

> **Implementer:** the placeholder body above documents the intent. Replace it with the real wiring, following the existing pattern in `tests/integration/agents/test_subagent_failure_matrix.py` (`_FakeLLM`, `build_react_graph`, `run_turn`, `_run_main_turn_capturing_events`). To capture the messages the LLM received, subclass the fake LLM and override its generate to record `messages`, OR assert on the `on_chat_model_start` event's `data["input"]["messages"]` from the `run_turn` event stream. Assert the HumanMessage content is a block list containing the image block with `base64.b64decode(block["data"]) == b"img-bytes"`. Do NOT monkeypatch `to_messages` / `derive_for_llm`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/integration/transcript/test_multimodal_turn.py -v`
Expected: FAIL — `run_turn()` does not accept `attachments=` (once the placeholder is replaced with real wiring).

- [ ] **Step 3: Add `attachments` to `initial_react_state`**

In `src/agent_lg/graphs/state.py`, change the import to add `FilePart` and update the function:

```python
from agent_lg.transcript import FilePart, Part, UserText
```

```python
def initial_react_state(
    user_input: str,
    attachments: list[FilePart] | None = None,
) -> ReactState:
    """造一个 ReactState 初始字典。

    attachments: 可选媒体附件(图片/PDF FilePart)。None 时逐字等价原行为
    (纯文字路径零影响)。initial transcript = [UserText(user_input), *attachments]。

    所有调一轮 ReAct graph 的入口(CLI / runtime / Subagent)都该用这个。
    """
    transcript: list[Part] = [UserText(content=user_input)]
    if attachments:
        transcript.extend(attachments)
    return {
        "transcript": transcript,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
        "compact_events": [],
        "last_input_tokens": 0,
        "compact_failure_streak": 0,
    }
```

- [ ] **Step 4: Add `attachments` to `run_turn`**

In `src/agent_lg/runtime/turn.py`, add `attachments: list[FilePart] | None = None` to the `run_turn` signature (after `archive_thread_id`) and ensure `FilePart` is imported. Then update the seed-transcript block (lines 474-484):

```python
    if history_parts is not None:
        # web:历史(已 sanitize)+ 本轮 UserText + attachments。
        new_user = UserText(content=user_input)
        base = initial_react_state(user_input, attachments)
        new_parts: list[Part] = [new_user, *(attachments or [])]
        inputs = {**base, "transcript": [*history_parts, *new_parts]}
        _entry_archive_parts: list[Part] = list(new_parts)  # archive 入口写本轮新 Part
    else:
        # CLI:只本轮 UserText + attachments,靠 checkpoint 跨轮累积。
        inputs = initial_react_state(user_input, attachments)
        _entry_archive_parts = list(inputs["transcript"])   # 本轮 UserText + attachments
```

Add the `attachments` param to the docstring's Args section (one line: `attachments: 可选媒体附件 FilePart 列表;None 时纯文字路径不变。`).

- [ ] **Step 5: Inject protocol/archive_dir at `call_llm`**

In `src/agent_lg/graphs/react.py`, find the `make_call_llm_node` factory (the function containing `call_llm` at line 256). It already receives graph-construction context. Add at the top of that factory (before `async def call_llm`):

```python
    from agent_lg.archive.paths import resolve_archive_dir
    from agent_lg.llm.factory import resolve_client_protocol

    _llm_protocol = resolve_client_protocol(settings)
    _llm_archive_dir = resolve_archive_dir(settings)
```

> **Implementer:** confirm `settings` is in scope in `make_call_llm_node`. Read `src/agent_lg/graphs/react.py` around the factory signature. If `settings` is not a parameter, it is available via `build_react_graph`'s closure — thread it in as needed (the factory is internal to react.py). Keep imports at module top if the file's convention prefers that (check the top of react.py).

Change the `derive_for_llm()` call at line 270:

```python
        pruned = Transcript.from_parts(pruned_parts).derive_for_llm(
            _llm_protocol, _llm_archive_dir
        )
```

- [ ] **Step 6: Run the integration test to verify it passes**

Run: `uv run pytest tests/integration/transcript/test_multimodal_turn.py -v`
Expected: PASS.

- [ ] **Step 7: Run the graph + runtime suites for regression**

Run: `uv run pytest tests/unit/graphs/ tests/integration/agents/ tests/unit/runtime/ -q`
Expected: PASS — text-only turns unchanged (attachments default None; `derive_for_llm` with real protocol but no FilePart projects identically).

- [ ] **Step 8: Commit**

```bash
git add src/agent_lg/graphs/state.py src/agent_lg/runtime/turn.py src/agent_lg/graphs/react.py tests/integration/transcript/test_multimodal_turn.py
git commit -m "feat(runtime): thread attachments through turn; inject protocol into LLM projection"
```

---

### Task 7: Entry points — CLI `@path` + web upload + archive round-trip guard

**Files:**
- Create: `src/agent_lg/cli/attachments.py` (parse `@<path>` tokens from a line → `(cleaned_text, list[FilePart])`)
- Modify: `src/agent_lg/cli/repl.py` (`_run_turn` at line 332: parse attachments, pass to `run_turn`)
- Modify: `src/agent_lg/web/routes.py` (add `POST /api/upload` multipart endpoint → `store_blob` → return ref; `chat_stream` accepts optional attachment refs)
- Test: `tests/unit/cli/test_attachments.py` (create), `tests/integration/archive/test_multimodal_round_trip.py` (create)

**Interfaces:**
- Consumes: `store_blob` (Task 2), `FilePart` (Task 3), `resolve_archive_dir`, `run_turn(attachments=...)` (Task 6), size caps from Global Constraints.
- Produces:
  - `parse_attachments(line: str, archive_dir: Path) -> tuple[str, list[FilePart]]` in `cli/attachments.py` — extracts `@<path>` tokens, reads bytes (enforcing size caps + mime allow-list), calls `store_blob`, returns `(text_without_@tokens, file_parts)`. Non-existent path or unsupported type → raise `MediaError` / `MediaUnsupportedError` (caller shows a clean message, does not crash the REPL).
  - `POST /api/upload` returning `{"ref": "...", "mime": "...", "filename": "..."}`.

> **Task boundary rationale:** CLI parsing, web upload, and the archive round-trip guard all consume the same blob+FilePart backend and produce the "user can actually attach a file" deliverable. They're folded into one task because a reviewer would accept/reject the entry layer as a unit. The frontend upload widget (vite/vue) is deferred to a follow-up UI commit within this task's Step 8 — it has no backend contract to test and follows the existing `frontend/` pattern.

- [ ] **Step 1: Write the failing test for `parse_attachments`**

Create `tests/unit/cli/test_attachments.py`:

```python
import pytest

from agent_lg.cli.attachments import parse_attachments
from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import load_blob


def test_parse_extracts_image_path_and_cleans_text(tmp_path):
    img = tmp_path / "arch.png"
    img.write_bytes(b"\x89PNG fake")
    text, parts = parse_attachments(f"看看这张图 @{img}", tmp_path)
    assert text.strip() == "看看这张图"
    assert len(parts) == 1
    assert parts[0].mime == "image/png"
    assert parts[0].filename == "arch.png"
    assert load_blob(tmp_path, parts[0].ref) == b"\x89PNG fake"


def test_no_at_token_returns_text_unchanged_and_empty_parts(tmp_path):
    text, parts = parse_attachments("just a normal message", tmp_path)
    assert text == "just a normal message"
    assert parts == []


def test_missing_file_raises_media_error(tmp_path):
    with pytest.raises(MediaError):
        parse_attachments(f"@{tmp_path / 'nope.png'}", tmp_path)


def test_unsupported_extension_raises(tmp_path):
    bad = tmp_path / "clip.mp4"
    bad.write_bytes(b"video")
    with pytest.raises(MediaUnsupportedError):
        parse_attachments(f"@{bad}", tmp_path)


def test_oversize_image_rejected(tmp_path):
    big = tmp_path / "huge.png"
    big.write_bytes(b"x" * (10 * 1024 * 1024 + 1))  # > 10MB
    with pytest.raises(MediaError):
        parse_attachments(f"@{big}", tmp_path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/cli/test_attachments.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.cli.attachments'`.

- [ ] **Step 3: Implement `cli/attachments.py`**

Create `src/agent_lg/cli/attachments.py`:

```python
"""CLI `@<path>` 附件解析:从输入行提取本地图/PDF 路径 → blob → FilePart。

纯文字输入(无 @token)零影响。设计见 spec §2.3。
"""
from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import store_blob

# 大小上限(align Anthropic):图 ≤10MB、PDF ≤32MB(spec §4)。
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_PDF_BYTES = 32 * 1024 * 1024
_SUPPORTED_MIMES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"}
)
# @<path>:@ 后跟非空白路径(支持带引号的空格路径留 Future,一版取非空白 token)。
_AT_TOKEN = re.compile(r"@(\S+)")


def _mime_for(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def parse_attachments(line: str, archive_dir: Path):  # -> tuple[str, list[FilePart]]
    """从 line 提取 @<path> token → 读字节(校验大小+类型)→ store_blob → FilePart。

    返回 (去掉 @token 的文本, FilePart 列表)。
    路径不存在 / 读失败 → MediaError;类型不支持 → MediaUnsupportedError;
    超大 → MediaError。调用方兜底展示,不让 REPL 崩。
    """
    from agent_lg.transcript import FilePart  # 延迟 import 避免循环

    parts: list[FilePart] = []
    for match in _AT_TOKEN.finditer(line):
        raw = match.group(1)
        path = Path(raw).expanduser()
        if not path.is_file():
            raise MediaError(f"附件路径不存在: {raw}")
        mime = _mime_for(path)
        if mime not in _SUPPORTED_MIMES:
            raise MediaUnsupportedError(f"不支持的附件类型 {mime}: {raw}")
        data = path.read_bytes()
        cap = _MAX_PDF_BYTES if mime == "application/pdf" else _MAX_IMAGE_BYTES
        if len(data) > cap:
            raise MediaError(f"附件过大({len(data)} 字节 > {cap}): {raw}")
        ref = store_blob(archive_dir, data, mime)
        parts.append(FilePart(mime=mime, ref=ref, filename=path.name))
    cleaned = _AT_TOKEN.sub("", line).strip()
    return cleaned, parts
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/cli/test_attachments.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Wire `parse_attachments` into the REPL**

In `src/agent_lg/cli/repl.py`, modify `_run_turn` (line 332) to parse attachments before calling `run_turn`. Read the method's current body first (lines 332-360). Change it to:

```python
    async def _run_turn(self, prompt: str, token: CancellationToken) -> None:
        from agent_lg.archive.paths import resolve_archive_dir
        from agent_lg.cli.attachments import parse_attachments
        from agent_lg.errors import MediaError

        attachments = []
        try:
            prompt, attachments = parse_attachments(
                prompt, resolve_archive_dir(self.settings)
            )
        except MediaError as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}", title="附件错误", border_style="red",
            ))
            return
        try:
            await self.renderer.render(
                run_turn(
                    self.app, prompt,
                    thread_id=self.thread_id,
                    token=token,
                    sink=self._sink,
                    recursion_config=self.recursion_config,
                    attachments=attachments or None,
                )
            )
        except AgentError as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}", title="错误", border_style="red",
            ))
        except Exception as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}", title="意外错误", border_style="red",
            ))
        finally:
            await self.renderer.finalize()
```

> **Implementer:** confirm `self.settings` exists on the `Repl` instance (read `repl.py` `__init__`). If the attribute has a different name, use it. `MediaUnsupportedError` is a subclass of `MediaError`, so the single `except MediaError` catches both.

- [ ] **Step 6: Add the web upload endpoint + archive round-trip test**

Read `src/agent_lg/web/routes.py` fully first. Add a multipart upload endpoint:

```python
from fastapi import File, UploadFile

from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.media.blob import store_blob


@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    web_state: WebState = Depends(get_web_state),
) -> dict[str, str]:
    """收 multipart 字节 → store_blob → 返回 ref/mime/filename,前端消息带 ref。"""
    data = await file.read()
    mime = file.content_type or "application/octet-stream"
    ref = store_blob(resolve_archive_dir(web_state.settings), data, mime)
    return {"ref": ref, "mime": mime, "filename": file.filename or ""}
```

> **Implementer:** confirm `WebState` exposes `settings` (it does per `web/app.py:66` — `settings=settings`). The `chat_stream` endpoint accepting attachment refs (mapping refs back to `FilePart` and passing `attachments=` to the driver's `run_turn`) follows the same pattern — thread a `attachments: list[dict] | None` field through the chat request body, rebuild `FilePart(mime, ref, filename)` from each, pass to `run_turn`. Read `web/driver.py:52` for the `run_turn` call to extend.

Create `tests/integration/archive/test_multimodal_round_trip.py`:

```python
"""守护"读回来"契约(审计案例③):写含 FilePart 的会话 → load_session →
FilePart.ref 还原 + blob 字节读回一致。"""
from __future__ import annotations

from agent_lg.archive.reader import load_session
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.media.blob import load_blob, store_blob
from agent_lg.transcript import FilePart, UserText


def test_filepart_survives_archive_round_trip(tmp_path):
    ref = store_blob(tmp_path, b"png-bytes", "image/png")
    writer = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    writer.ensure_session(initial_user_input="看图")
    writer.append_new([UserText(content="看图"), FilePart(mime="image/png", ref=ref, filename="a.png")])

    loaded = load_session(tmp_path, "t1")
    file_parts = [p for p in loaded.parts if isinstance(p, FilePart)]
    assert len(file_parts) == 1
    assert file_parts[0].ref == ref
    assert file_parts[0].filename == "a.png"
    # blob 字节在同 archive_dir,读回一致
    assert load_blob(tmp_path, file_parts[0].ref) == b"png-bytes"
```

> **Implementer:** confirm `ArchiveWriter(thread_id=, archive_dir=)` and `ensure_session(initial_user_input=)` / `append_new(parts)` signatures against `src/agent_lg/archive/writer.py` (they match `runtime/turn.py:496-501` usage). Adjust the fixture if the real API differs.

- [ ] **Step 7: Run the entry + round-trip tests**

Run: `uv run pytest tests/unit/cli/test_attachments.py tests/integration/archive/test_multimodal_round_trip.py tests/integration/web/ -q`
Expected: PASS (attachments parse, archive round-trip, web routes including new upload endpoint).

- [ ] **Step 8: Add the frontend upload widget + commit**

In the existing `frontend/` vite/vue project, add a file-select / drag-drop control that POSTs to `/api/upload` and includes the returned `ref` in the chat message payload. Follow the existing component + fetch patterns in `frontend/src/`.

```bash
git add src/agent_lg/cli/attachments.py src/agent_lg/cli/repl.py src/agent_lg/web/routes.py frontend/ tests/unit/cli/test_attachments.py tests/integration/archive/test_multimodal_round_trip.py
git commit -m "feat(entry): CLI @path + web upload attachments; archive round-trip guard"
```

---

### Task 8: E2E — real anthropic sees the image

**Files:**
- Test: `tests/e2e/multimodal/test_image_understanding.py` (create)

**Interfaces:**
- Consumes: the full stack (blob → FilePart → run_turn → real ChatAnthropic).

> **Gating:** `@pytest.mark.e2e` + `E2E=true`. This is a real-LLM test — it makes a live anthropic call with a real image and asserts the model's answer references the image content (proves it truly saw the image, not an empty stub). Per CLAUDE.md red-line #3, this must be a real path, not a silently-skipped stub.

- [ ] **Step 1: Write the E2E test**

Create `tests/e2e/multimodal/test_image_understanding.py`:

```python
"""E2E:真 anthropic + 真图,模型回答须提及图片内容(验真看到图)。

门控 @pytest.mark.e2e + E2E=true。构造一张内容可判定的小图(如纯红色 PNG
或写着一个词的图),发给真 LLM,断言回答提及该内容。
"""
from __future__ import annotations

import os

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("E2E") != "true", reason="E2E gated"),
]


@pytest.mark.asyncio
async def test_anthropic_model_describes_attached_image(tmp_path):
    # Build a tiny PNG with a known, describable feature (e.g. a solid red square),
    # store_blob it, run one real turn with attachments=[FilePart(...)] against the
    # real anthropic provider (from .env / settings), collect the final assistant
    # text from the run_turn event stream, and assert it mentions "red" / "红".
    # Use the real settings (LLM_API_PROVIDER=anthropic) — do NOT stub the LLM.
    pytest.skip(
        "implement: generate red PNG, store_blob, real run_turn, assert answer "
        "mentions the color — replace this skip with the real assertion"
    )
```

> **Implementer:** replace the `pytest.skip` with real wiring: generate a minimal solid-color PNG (a few bytes via `struct`/`zlib`, or a tiny hand-crafted PNG constant), `store_blob`, build the real graph via the production factory with real settings, `run_turn(..., attachments=[fp])`, collect the final `AssistantText` content from the event stream, assert it contains the color word (case-insensitive, English or Chinese). The red-line forbids leaving this as a permanent skip — it must run under `E2E=true`.

- [ ] **Step 2: Run under the E2E gate to verify it passes**

Run: `E2E=true uv run pytest tests/e2e/multimodal/test_image_understanding.py -v`
Expected: PASS — the model's answer references the image content. (Requires a working anthropic endpoint from `.env`.)

- [ ] **Step 3: Confirm it is skipped without the gate**

Run: `uv run pytest tests/e2e/multimodal/test_image_understanding.py -v`
Expected: SKIPPED (E2E gate not set) — this is the expected default-suite behaviour, not a silent stub.

- [ ] **Step 4: Commit**

```bash
git add tests/e2e/multimodal/test_image_understanding.py
git commit -m "test(e2e): real anthropic image understanding under E2E gate"
```

---

## Final verification (whole branch)

- [ ] Run the full suite: `uv run pytest -q` — no regression (text-only paths byte-identical).
- [ ] Run ruff on new/modified files: `uv run ruff check src/agent_lg/media/ src/agent_lg/cli/attachments.py src/agent_lg/transcript/ src/agent_lg/compaction/estimate.py`
- [ ] Manual: CLI `@<path>.png` → LLM answers about the image; reopen session → FilePart still present, blob still on disk; `grep` the thread JSONL confirms only `"ref":"blob:..."` (no base64).
- [ ] Confirm PDF on a hypothetical openai config raises the clean `MediaUnsupportedError` (unit test covers it; note in changelog).
