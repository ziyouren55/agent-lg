"""read_file 工具的边界测试。

约定：用 monkeypatch.chdir(tmp_path) 把 cwd 切到隔离临时目录，
所有路径都是 tmp_path 下的相对路径，不污染真实工作目录。
"""

from __future__ import annotations

import pytest

from agent_lg.errors import ToolError
from agent_lg.tools.filesystem import _MAX_GLOB_RESULTS, glob_search, read_file, write_file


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


def test_write_file_creates_new_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = write_file.invoke({"path": "out.txt", "content": "hello"})

    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "hello"
    assert "wrote" in result and "out.txt" in result


def test_write_file_overwrites_existing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "out.txt"
    f.write_text("old", encoding="utf-8")

    write_file.invoke({"path": "out.txt", "content": "new"})

    assert f.read_text(encoding="utf-8") == "new"


def test_write_file_creates_parent_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    write_file.invoke({"path": "a/b/c.txt", "content": "x"})

    assert (tmp_path / "a" / "b" / "c.txt").read_text(encoding="utf-8") == "x"


def test_write_file_rejects_path_escape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ToolError) as exc:
        write_file.invoke({"path": "../escape.txt", "content": "x"})

    assert "escapes working directory" in str(exc.value)
    assert not (tmp_path.parent / "escape.txt").exists()


def test_write_file_rejects_oversize(tmp_path, monkeypatch):
    """先校验 size 后 mkdir：超大内容失败时不该留下空目录。"""
    monkeypatch.chdir(tmp_path)
    big_content = "x" * 200_001

    with pytest.raises(ToolError) as exc:
        write_file.invoke({"path": "deep/nested/big.txt", "content": big_content})

    assert "content too large" in str(exc.value)
    assert not (tmp_path / "deep").exists()


def test_write_file_rejects_directory_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sub = tmp_path / "subdir"
    sub.mkdir()

    with pytest.raises(ToolError) as exc:
        write_file.invoke({"path": "subdir", "content": "x"})

    assert "is a directory" in str(exc.value)
    assert sub.is_dir()


def test_write_file_writes_unicode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "你好 🌍 emoji 中文"

    write_file.invoke({"path": "u.txt", "content": text})

    assert (tmp_path / "u.txt").read_text(encoding="utf-8") == text


def test_glob_search_matches_simple_pattern(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "b.py").write_text("", encoding="utf-8")
    (tmp_path / "c.txt").write_text("", encoding="utf-8")

    result = glob_search.invoke({"pattern": "*.py"})

    lines = set(result.splitlines())
    assert lines == {"a.py", "b.py"}


def test_glob_search_recursive_pattern(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "top.md").write_text("", encoding="utf-8")
    nested = tmp_path / "docs" / "deep"
    nested.mkdir(parents=True)
    (nested / "deep.md").write_text("", encoding="utf-8")

    result = glob_search.invoke({"pattern": "**/*.md"})

    lines = set(result.splitlines())
    assert "top.md" in lines
    assert "docs/deep/deep.md" in lines


def test_glob_search_skips_dotfiles_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("", encoding="utf-8")
    (tmp_path / "a.py").write_text("", encoding="utf-8")

    result = glob_search.invoke({"pattern": "*"})

    lines = set(result.splitlines())
    assert lines == {"a.py"}


def test_glob_search_includes_dotfiles_when_explicit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("", encoding="utf-8")
    (tmp_path / "a.py").write_text("", encoding="utf-8")

    result = glob_search.invoke({"pattern": ".env"})

    assert result.strip() == ".env"


def test_glob_search_returns_no_matches_on_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = glob_search.invoke({"pattern": "*.nonexistent"})

    assert result == "no matches"


def test_glob_search_truncates_at_limit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(_MAX_GLOB_RESULTS + 1):
        (tmp_path / f"f{i:04d}.dat").write_text("", encoding="utf-8")

    result = glob_search.invoke({"pattern": "*.dat"})

    lines = result.splitlines()
    assert len(lines) == _MAX_GLOB_RESULTS + 1
    assert lines[-1].startswith("... (truncated, showing first ")
    assert all(line.endswith(".dat") for line in lines[:-1])


@pytest.mark.parametrize("bad", ["/etc/*", "../**/*"])
def test_glob_search_rejects_absolute_or_dotdot_pattern(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ToolError) as exc:
        glob_search.invoke({"pattern": bad})

    assert "must be cwd-relative" in str(exc.value)
