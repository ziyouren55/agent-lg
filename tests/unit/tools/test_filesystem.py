"""read_file 工具的边界测试。

约定：用 monkeypatch.chdir(tmp_path) 把 cwd 切到隔离临时目录，
所有路径都是 tmp_path 下的相对路径，不污染真实工作目录。
"""

from __future__ import annotations

import re

import pytest

from agent_lg.errors import ToolError
from agent_lg.tools.filesystem import (
    _MAX_GLOB_RESULTS_DEFAULT,
    glob_search,
    ls,
    read_file,
    write_file,
    _human_size,
)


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
    """旧 200KB 硬抛错已改为截断 + 提示；单行 200KB → 走 line too large 分支。"""
    monkeypatch.chdir(tmp_path)
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * 200_001)

    out = read_file.invoke({"path": "big.txt"})
    assert "too large to read" in out  # 不再抛 ToolError
    # 不能有 continue 提示，否则 LLM 死循环
    assert "Pass offset=" not in out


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
    for i in range(_MAX_GLOB_RESULTS_DEFAULT + 1):
        (tmp_path / f"f{i:04d}.dat").write_text("", encoding="utf-8")

    result = glob_search.invoke({"pattern": "*.dat"})

    lines = result.splitlines()
    assert len(lines) == _MAX_GLOB_RESULTS_DEFAULT + 1
    assert lines[-1].startswith("... [truncated, showing first ")
    assert all(line.endswith(".dat") for line in lines[:-1])


@pytest.mark.parametrize("bad", ["/etc/*", "../**/*"])
def test_glob_search_rejects_absolute_or_dotdot_pattern(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ToolError) as exc:
        glob_search.invoke({"pattern": bad})

    assert "must be cwd-relative" in str(exc.value)


def test_read_file_default_returns_full_small_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "small.txt"
    p.write_text("line1\nline2\nline3\n", encoding="utf-8")
    out = read_file.invoke({"path": "small.txt"})
    assert "line1" in out and "line2" in out and "line3" in out
    assert "[showing lines" not in out  # 没截断


def test_read_file_offset_limit_paginates(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "many.txt"
    p.write_text("\n".join(f"row{i}" for i in range(5000)) + "\n", "utf-8")
    out = read_file.invoke({"path": "many.txt", "offset": 0, "limit": 1000})
    assert "row0" in out
    assert "row999" in out
    assert "row1000" not in out
    assert "[showing lines 0-999" in out  # 闭区间右端
    assert "Pass offset=1000 to continue" in out


def test_read_file_offset_continues_correctly(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "many.txt"
    p.write_text("\n".join(f"row{i}" for i in range(5000)) + "\n", "utf-8")
    out = read_file.invoke({"path": "many.txt", "offset": 1000, "limit": 1000})
    assert "row1000" in out
    assert "row1999" in out
    # 行末校验避免 row999 被 row1999 包含
    assert "row999\n" not in out


def test_read_file_offset_beyond_eof(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "small.txt"
    p.write_text("a\nb\nc\n", encoding="utf-8")
    out = read_file.invoke({"path": "small.txt", "offset": 100})
    assert "file has only" in out
    assert "3 lines" in out


def test_read_file_truncates_at_byte_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "wide.txt"
    # 每行 1KB × 100 行 = ~100KB, 超 _MAX_READ_BYTES (40KB)
    line = "x" * 1024
    p.write_text("\n".join([line] * 100) + "\n", encoding="utf-8")
    out = read_file.invoke({"path": "wide.txt", "limit": 1000})
    assert "[truncated at" in out
    assert "(limit:" in out  # 新提示文案，无内部常量名
    m = re.search(r"Pass offset=(\d+)", out)
    assert m is not None
    assert int(m.group(1)) > 0


def test_read_file_invalid_offset_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("a\n", encoding="utf-8")
    with pytest.raises(ToolError, match="offset"):
        read_file.invoke({"path": "f.txt", "offset": -1})


def test_read_file_invalid_limit_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("a\n", encoding="utf-8")
    with pytest.raises(ToolError, match="limit"):
        read_file.invoke({"path": "f.txt", "limit": 0})


def test_read_file_huge_no_longer_raises(tmp_path, monkeypatch) -> None:
    """単行 > 40KB 不再硬抛错, 但也不能给死循环 continue 提示。"""
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "big.txt"
    p.write_text("x" * 250_000, encoding="utf-8")  # 单行 250KB
    out = read_file.invoke({"path": "big.txt"})
    assert "too large to read" in out
    # 不能有 continue 提示，否则 LLM 死循环
    assert "Pass offset=" not in out


def test_glob_search_default_max_results_100(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for i in range(150):
        (tmp_path / f"f{i}.txt").write_text("x", encoding="utf-8")
    out = glob_search.invoke({"pattern": "*.txt"})
    lines = out.split("\n")
    # 100 个匹配 + 1 行截断提示
    assert len([ln for ln in lines if ln.endswith(".txt")]) == 100
    assert "truncated" in out
    assert "max_results=" in out  # 提示如何放大


def test_glob_search_explicit_max_results(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for i in range(50):
        (tmp_path / f"f{i}.txt").write_text("x", encoding="utf-8")
    out = glob_search.invoke({"pattern": "*.txt", "max_results": 30})
    lines = [ln for ln in out.split("\n") if ln.endswith(".txt")]
    assert len(lines) == 30
    assert "truncated" in out


def test_glob_search_max_results_above_hard_limit_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError, match="max_results"):
        glob_search.invoke({"pattern": "*.txt", "max_results": 5000})


def test_glob_search_max_results_zero_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError, match="max_results"):
        glob_search.invoke({"pattern": "*.txt", "max_results": 0})


def test_glob_search_under_limit_no_truncation(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for i in range(5):
        (tmp_path / f"f{i}.txt").write_text("x", encoding="utf-8")
    out = glob_search.invoke({"pattern": "*.txt"})
    assert "truncated" not in out


def test_glob_search_exact_boundary_no_truncation(tmp_path, monkeypatch) -> None:
    """命中数恰好等于 max_results 时不应给"truncated"提示。"""
    monkeypatch.chdir(tmp_path)
    for i in range(5):
        (tmp_path / f"f{i}.txt").write_text("x", encoding="utf-8")
    out = glob_search.invoke({"pattern": "*.txt", "max_results": 5})
    lines = [ln for ln in out.split("\n") if ln.endswith(".txt")]
    assert len(lines) == 5
    assert "truncated" not in out.lower()


def test_glob_search_truncation_hint_is_english(tmp_path, monkeypatch) -> None:
    """截断提示统一英文, 不混中文。"""
    monkeypatch.chdir(tmp_path)
    for i in range(10):
        (tmp_path / f"f{i}.txt").write_text("x", encoding="utf-8")
    out = glob_search.invoke({"pattern": "*.txt", "max_results": 5})
    assert "truncated" in out
    # 不应混用中文
    assert "缩窄" not in out
    assert "重传" not in out
    assert "硬上限" not in out
    # 应给英文提示
    assert "Narrow the pattern" in out


def test_glob_search_at_hard_limit_no_reraise_hint(tmp_path, monkeypatch) -> None:
    """已经传 max_results=hard_limit 时, 不应再给 'rerun with max_results=...' 提示。"""
    monkeypatch.chdir(tmp_path)
    # 制造截断: 1001 个文件, max_results=1000 (硬上限)
    from agent_lg.tools.filesystem import _MAX_GLOB_RESULTS_HARD

    for i in range(_MAX_GLOB_RESULTS_HARD + 1):
        (tmp_path / f"f{i:05d}.txt").write_text("x", encoding="utf-8")
    out = glob_search.invoke(
        {"pattern": "*.txt", "max_results": _MAX_GLOB_RESULTS_HARD}
    )
    assert "truncated" in out
    # 不该再叫用户 "re-run with max_results=..."
    assert "re-run with max_results" not in out
    assert "already at hard limit" in out


# --- ls 与 _human_size 测试 ---


def _run_ls(**kwargs):
    return ls.func(**kwargs) if hasattr(ls, "func") else ls.invoke(kwargs)


def test_human_size():
    assert _human_size(0) == "0B"
    assert _human_size(512) == "512B"
    assert _human_size(1536) == "1.5K"
    assert _human_size(2 * 1024 * 1024) == "2.0M"


def test_ls_lists_entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    out = _run_ls(path=".")
    assert "sub/" in out
    assert "a.txt" in out


def test_ls_dirs_before_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "zdir").mkdir()
    (tmp_path / "afile.txt").write_text("x", encoding="utf-8")
    out = _run_ls(path=".")
    assert out.index("zdir/") < out.index("afile.txt")


def test_ls_skips_dotfiles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".hidden").write_text("x", encoding="utf-8")
    (tmp_path / "visible.txt").write_text("x", encoding="utf-8")
    out = _run_ls(path=".")
    assert "visible.txt" in out
    assert ".hidden" not in out


def test_ls_empty_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty").mkdir()
    assert _run_ls(path="empty") == "(empty directory)"


def test_ls_not_a_dir_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ToolError, match="not a directory"):
        _run_ls(path="f.txt")


def test_ls_escape_cwd_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError, match="escapes"):
        _run_ls(path="..")


def test_ls_truncates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(20):
        (tmp_path / f"f{i:02d}.txt").write_text("x", encoding="utf-8")
    out = _run_ls(path=".", max_entries=5)
    assert "truncated" in out
    # 强断言：正好 5 个条目行 + 1 行截断提示 = 6 行（off-by-one 才能抓住）
    lines = out.splitlines()
    entry_lines = [ln for ln in lines if ".txt" in ln and "truncated" not in ln]
    assert len(entry_lines) == 5
