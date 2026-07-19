# tests/unit/tools/test_edit.py
import pytest
from agent_lg.errors import ToolError
from agent_lg.tools.edit import _apply_edit, edit_file, multi_edit


def _run(tool, **kwargs):
    """调 @tool 的底层 func（绕过 StructuredTool 包装）。"""
    return tool.func(**kwargs) if hasattr(tool, "func") else tool.invoke(kwargs)


# --- 纯函数 _apply_edit ---
def test_apply_edit_single_hit():
    new, n = _apply_edit("hello world", "world", "there", False)
    assert new == "hello there"
    assert n == 1


def test_apply_edit_multi_hit_no_replace_all_raises():
    with pytest.raises(ValueError):
        _apply_edit("a a a", "a", "b", False)


def test_apply_edit_multi_hit_replace_all():
    new, n = _apply_edit("a a a", "a", "b", True)
    assert new == "b b b"
    assert n == 3


def test_apply_edit_not_found_raises():
    with pytest.raises(ValueError):
        _apply_edit("hello", "xyz", "abc", False)


# --- edit_file 工具（真实文件系统）---
def test_edit_file_single(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    f.write_text("line1\nline2\nline3\n", encoding="utf-8")
    out = _run(edit_file, path="a.txt", old_string="line2", new_string="LINE2")
    assert "replaced 1" in out
    assert f.read_text(encoding="utf-8") == "line1\nLINE2\nline3\n"


def test_edit_file_not_found_string(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    with pytest.raises(ToolError, match="not found"):
        _run(edit_file, path="a.txt", old_string="zzz", new_string="q")


def test_edit_file_multi_hit_requires_context(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("x\nx\n", encoding="utf-8")
    with pytest.raises(ToolError, match="matches 2"):
        _run(edit_file, path="a.txt", old_string="x", new_string="y")


def test_edit_file_replace_all(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    f.write_text("x\nx\n", encoding="utf-8")
    out = _run(
        edit_file, path="a.txt", old_string="x", new_string="y", replace_all=True
    )
    assert "replaced 2" in out
    assert f.read_text(encoding="utf-8") == "y\ny\n"


def test_edit_file_identical_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    with pytest.raises(ToolError, match="identical"):
        _run(edit_file, path="a.txt", old_string="hello", new_string="hello")


def test_edit_file_escape_cwd_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError, match="escapes"):
        _run(edit_file, path="../x.txt", old_string="a", new_string="b")


def test_edit_file_not_utf8_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "bin.dat"
    f.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ToolError, match="utf-8"):
        _run(edit_file, path="bin.dat", old_string="a", new_string="b")


def test_edit_file_exceeds_size_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    f.write_text("SMALL\n", encoding="utf-8")
    big = "Z" * 200_001
    with pytest.raises(ToolError, match="too large"):
        _run(edit_file, path="a.txt", old_string="SMALL", new_string=big)


# --- multi_edit 工具（原子批量编辑）---


def test_multi_edit_sequential(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    f.write_text("alpha beta\n", encoding="utf-8")
    out = _run(
        multi_edit,
        path="a.txt",
        edits=[
            {"old_string": "alpha", "new_string": "A"},
            {"old_string": "beta", "new_string": "B"},
        ],
    )
    assert "applied 2 edits" in out
    assert f.read_text(encoding="utf-8") == "A B\n"


def test_multi_edit_order_dependency(tmp_path, monkeypatch):
    # #2 匹配 #1 的产物
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    f.write_text("foo\n", encoding="utf-8")
    _run(
        multi_edit,
        path="a.txt",
        edits=[
            {"old_string": "foo", "new_string": "bar"},
            {"old_string": "bar", "new_string": "baz"},
        ],
    )
    assert f.read_text(encoding="utf-8") == "baz\n"


def test_multi_edit_atomic_on_failure(tmp_path, monkeypatch):
    # 第 2 处失败 → 第 1 处也不写盘
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    original = "keep\n"
    f.write_text(original, encoding="utf-8")
    with pytest.raises(ToolError, match="edit #2"):
        _run(
            multi_edit,
            path="a.txt",
            edits=[
                {"old_string": "keep", "new_string": "CHANGED"},
                {"old_string": "nonexistent", "new_string": "q"},
            ],
        )
    assert f.read_text(encoding="utf-8") == original  # 未变


def test_multi_edit_empty_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(ToolError, match="must not be empty"):
        _run(multi_edit, path="a.txt", edits=[])


def test_multi_edit_missing_key_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(ToolError, match="edit #1"):
        _run(multi_edit, path="a.txt", edits=[{"old_string": "x"}])
