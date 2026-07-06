"""mcp/logs.py: stderr 采集 + rotate + tail。"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_lg.mcp.logs import StderrCollector, _rotate


# ---------- _rotate ----------

def test_rotate_shifts_files(tmp_path: Path) -> None:
    base = tmp_path / "srv.log"
    base.write_text("current", encoding="utf-8")
    (tmp_path / "srv.log.1").write_text("old1", encoding="utf-8")
    (tmp_path / "srv.log.2").write_text("old2", encoding="utf-8")
    _rotate(base, max_rotated=3)
    assert not base.exists()
    assert (tmp_path / "srv.log.1").read_text(encoding="utf-8") == "current"
    assert (tmp_path / "srv.log.2").read_text(encoding="utf-8") == "old1"
    assert (tmp_path / "srv.log.3").read_text(encoding="utf-8") == "old2"


def test_rotate_drops_oldest(tmp_path: Path) -> None:
    base = tmp_path / "srv.log"
    base.write_text("cur", encoding="utf-8")
    (tmp_path / "srv.log.1").write_text("a", encoding="utf-8")
    (tmp_path / "srv.log.2").write_text("b", encoding="utf-8")
    (tmp_path / "srv.log.3").write_text("c", encoding="utf-8")  # 达上限
    _rotate(base, max_rotated=3)
    # 最老的 .log.3 应被丢掉
    assert not (tmp_path / "srv.log.4").exists()
    assert (tmp_path / "srv.log.3").read_text(encoding="utf-8") == "b"
    assert (tmp_path / "srv.log.2").read_text(encoding="utf-8") == "a"
    assert (tmp_path / "srv.log.1").read_text(encoding="utf-8") == "cur"


def test_rotate_when_base_missing_is_noop(tmp_path: Path) -> None:
    # 首次运行,还没有 .log 文件 → rotate 不该抛
    _rotate(tmp_path / "srv.log", max_rotated=3)


# ---------- StderrCollector ----------

async def _make_stream_from_lines(lines: list[bytes]) -> asyncio.StreamReader:
    """把 bytes 列表灌成一个 StreamReader,EOF 表示流结束。"""
    reader = asyncio.StreamReader()
    for ln in lines:
        reader.feed_data(ln)
    reader.feed_eof()
    return reader


async def test_stderr_collector_writes_lines(tmp_path: Path) -> None:
    collector = StderrCollector(
        server_name="fs", log_dir=tmp_path, max_bytes=1_000_000, max_rotated=3
    )
    stream = await _make_stream_from_lines([b"first line\n", b"second\n"])
    await collector.attach(stream)
    # 等后台 task 消化完 EOF
    for _ in range(20):
        if not collector._task or collector._task.done():
            break
        await asyncio.sleep(0.02)
    await collector.close()
    content = (tmp_path / "fs.log").read_text(encoding="utf-8")
    assert "first line" in content
    assert "second" in content


async def test_stderr_collector_rotates_on_size(tmp_path: Path) -> None:
    """写入超过 max_bytes 时触发 rotate。"""
    collector = StderrCollector(
        server_name="fs", log_dir=tmp_path, max_bytes=50, max_rotated=3,
    )
    # 每行 30 字节,写 3 行 → 第 2 行后应触发 rotate
    stream = await _make_stream_from_lines([
        b"x" * 30 + b"\n",
        b"y" * 30 + b"\n",
        b"z" * 30 + b"\n",
    ])
    await collector.attach(stream)
    for _ in range(30):
        if not collector._task or collector._task.done():
            break
        await asyncio.sleep(0.02)
    await collector.close()
    # rotate 触发至少一次
    assert (tmp_path / "fs.log.1").exists(), "expected rotation to have happened"


async def test_stderr_collector_tail_returns_last_n_lines(tmp_path: Path) -> None:
    collector = StderrCollector(
        server_name="fs", log_dir=tmp_path, max_bytes=1_000_000, max_rotated=3,
    )
    stream = await _make_stream_from_lines([
        f"line {i}\n".encode() for i in range(10)
    ])
    await collector.attach(stream)
    for _ in range(20):
        if not collector._task or collector._task.done():
            break
        await asyncio.sleep(0.02)
    await collector.close()
    tail = collector.tail(lines=3)
    assert "line 7" in tail
    assert "line 8" in tail
    assert "line 9" in tail
    assert "line 6" not in tail


def test_stderr_collector_tail_when_no_log_returns_empty(tmp_path: Path) -> None:
    collector = StderrCollector(
        server_name="never-attached", log_dir=tmp_path,
    )
    assert collector.tail(lines=100) == ""
