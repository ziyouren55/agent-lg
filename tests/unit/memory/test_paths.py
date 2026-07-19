from pathlib import Path
from agent_lg.memory.paths import resolve_memory_dir, index_file, topic_file, cursor_file

class _S:
    memory_dir = ""

def test_resolve_default(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert resolve_memory_dir(_S()) == tmp_path / ".agent-lg" / "memory"

def test_resolve_override():
    class S: memory_dir = "/custom/mem"
    assert resolve_memory_dir(S()) == Path("/custom/mem")

def test_file_helpers():
    d = Path("/m")
    assert index_file(d) == d / "MEMORY.md"
    assert topic_file(d, "feedback-x") == d / "feedback-x.md"
    assert cursor_file(d) == d / ".cursor.json"
