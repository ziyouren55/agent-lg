"""read_file 工具的边界测试。

约定：用 monkeypatch.chdir(tmp_path) 把 cwd 切到隔离临时目录，
所有路径都是 tmp_path 下的相对路径，不污染真实工作目录。
"""

from __future__ import annotations

import pytest

from agent_lg.errors import ToolError
from agent_lg.tools.filesystem import read_file


def test_read_file_returns_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "hello.txt"
    f.write_text("hi from file", encoding="utf-8")

    result = read_file.invoke({"path": "hello.txt"})

    assert result == "hi from file"


def test_read_file_rejects_path_escape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ToolError) as exc:
        read_file.invoke({"path": "../etc/passwd"})

    assert "escapes working directory" in str(exc.value)


def test_read_file_missing_raises_tool_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ToolError) as exc:
        read_file.invoke({"path": "nope.txt"})

    assert "file not found" in str(exc.value)


def test_read_file_rejects_non_regular_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sub = tmp_path / "subdir"
    sub.mkdir()

    with pytest.raises(ToolError) as exc:
        read_file.invoke({"path": "subdir"})

    assert "not a regular file" in str(exc.value)


def test_read_file_rejects_oversize(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * 200_001)

    with pytest.raises(ToolError) as exc:
        read_file.invoke({"path": "big.txt"})

    assert "file too large" in str(exc.value)


def test_read_file_rejects_non_utf8(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    binf = tmp_path / "bin.dat"
    binf.write_bytes(b"\xff\xfe\x00\x01\x02")

    with pytest.raises(ToolError) as exc:
        read_file.invoke({"path": "bin.dat"})

    assert "not utf-8" in str(exc.value)
