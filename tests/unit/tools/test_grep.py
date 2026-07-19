import pytest
from agent_lg.errors import ToolError
from agent_lg.tools.grep import grep_search, _detect_rg


def _run(tool, **kwargs):
    return tool.func(**kwargs) if hasattr(tool, "func") else tool.invoke(kwargs)


def _force_python(monkeypatch):
    """强制走 Python 回退（rg 检测返 None）——测回退层不依赖真 rg。"""
    monkeypatch.setattr("agent_lg.tools.grep._detect_rg", lambda: None)


def test_grep_python_basic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / "a.txt").write_text("hello\nworld\nhello again\n", encoding="utf-8")
    out = _run(grep_search, pattern="hello")
    assert "a.txt:1:hello" in out
    assert "a.txt:3:hello again" in out
    assert "world" not in out


def test_grep_python_no_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / "a.txt").write_text("abc\n", encoding="utf-8")
    assert _run(grep_search, pattern="zzz") == "no matches"


def test_grep_python_skips_dot_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "cfg").write_text("secret hello\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("hello\n", encoding="utf-8")
    out = _run(grep_search, pattern="hello")
    assert "b.txt" in out
    assert ".git" not in out


def test_grep_python_glob_filter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / "a.py").write_text("target\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("target\n", encoding="utf-8")
    out = _run(grep_search, pattern="target", glob="*.py")
    assert "a.py" in out
    assert "a.txt" not in out


def test_grep_python_truncates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / "a.txt").write_text("m\n" * 50, encoding="utf-8")
    out = _run(grep_search, pattern="m", max_results=10)
    assert "truncated" in out
    assert out.count("a.txt:") == 10


def test_grep_invalid_regex_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(ToolError, match="regex"):
        _run(grep_search, pattern="[unclosed")


def test_grep_escape_cwd_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    with pytest.raises(ToolError, match="escapes"):
        _run(grep_search, pattern="x", path="..")


def test_grep_binary_skipped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _force_python(monkeypatch)
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe hello \x00")
    (tmp_path / "t.txt").write_text("hello\n", encoding="utf-8")
    out = _run(grep_search, pattern="hello")
    assert "t.txt" in out
    assert "bin.dat" not in out


# --- rg 路径：真 rg 二进制存在才跑，否则 xfail-strict（红线3 不静默 skip）---
def _real_rg_present() -> bool:
    return _detect_rg() is not None


@pytest.mark.xfail(
    not _real_rg_present(), reason="真 ripgrep 二进制不在 PATH", strict=True
)
def test_grep_rg_path_matches_python(tmp_path, monkeypatch):
    """rg 路径与 Python 回退输出格式一致（同 pattern 同结果集）。"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("hello\nworld\n", encoding="utf-8")
    out = _run(grep_search, pattern="hello")  # 不 force python → 走 rg
    assert "a.txt:1:hello" in out
