"""守护"读回来"契约（审计案例③）：写含 FilePart 的会话 → load_session →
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
    assert load_blob(tmp_path, file_parts[0].ref) == b"png-bytes"
