"""tui_candidates 动态候选源:/ → slash 命令(带 help), @ → 文件, 其余 → 空。"""
from pathlib import Path
from textual_autocomplete import TargetState
from agent_lg.tui.completion import make_tui_candidates


def _state(text: str) -> TargetState:
    return TargetState(text=text, cursor_position=len(text))


def test_slash_candidates_have_help():
    cands = make_tui_candidates(Path.cwd())(_state("/he"))
    mains = [c.main.plain if hasattr(c.main, "plain") else str(c.main) for c in cands]
    assert any("help" in m for m in mains)


def test_plain_text_no_candidates():
    assert make_tui_candidates(Path.cwd())(_state("你好")) == []


def test_at_file_candidates(tmp_path):
    (tmp_path / "pic.png").write_bytes(b"x")
    cands = make_tui_candidates(tmp_path)(_state("看 @pic"))
    mains = [c.main.plain if hasattr(c.main, "plain") else str(c.main) for c in cands]
    assert any("pic.png" in m for m in mains)
