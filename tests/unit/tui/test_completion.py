"""tui_candidates 动态候选源:/ → slash 命令(带 help), @ → 文件, 其余 → 空。

Closure-level unit tests (直接调用 closure, bypass 库 pipeline) +
Dropdown-level integration tests (通过 App.run_test, 覆盖完整
get_search_string → get_matches → AutoCompleteList 链路)。
"""
from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input
from textual_autocomplete import TargetState
from textual_autocomplete._autocomplete import AutoCompleteList

from agent_lg.tui.completion import TuiAutoComplete, make_tui_candidates


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def _state(text: str) -> TargetState:
    return TargetState(text=text, cursor_position=len(text))


class _AutoCompleteApp(App):
    """最小化测试 App，只挂 Input + TuiAutoComplete，不需要 TuiRuntime。"""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root

    def compose(self) -> ComposeResult:
        yield Input(id="prompt")
        yield TuiAutoComplete(
            target="#prompt",
            candidates=make_tui_candidates(self._root),
            prevent_default_enter=False,
        )


# ---------------------------------------------------------------------------
# Closure-level 单元测试 (3 原有用例)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Dropdown-level 集成测试 (完整库 pipeline)
#
# 这些测试通过 App.run_test() + Pilot 跑完整的 Input.Changed →
# TuiAutoComplete.get_search_string → get_matches → AutoCompleteList 链路，
# 覆盖 closure 单元测试无法捕捉的 fuzzy-match 集成 bug。
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_dropdown_slash_shows_help(tmp_path):
    """/he → dropdown 里出现 /help 候选 (完整库 pipeline 不被全文 fuzzy 洗掉)。"""
    app = _AutoCompleteApp(root=tmp_path)
    async with app.run_test(headless=True) as pilot:
        inp = app.query_one("#prompt", Input)
        inp.value = "/he"
        inp.cursor_position = len(inp.value)
        await pilot.pause()
        option_list = app.query_one(AutoCompleteList)
        assert option_list.option_count > 0, "dropdown 为空：/he 未产生 slash 候选"
        prompts = [
            (option_list.get_option_at_index(i).prompt.plain
             if hasattr(option_list.get_option_at_index(i).prompt, "plain")
             else str(option_list.get_option_at_index(i).prompt))
            for i in range(option_list.option_count)
        ]
        assert any("help" in p for p in prompts), (
            f"/he dropdown 没有 /help 候选，实际: {prompts}"
        )


@pytest.mark.asyncio
async def test_dropdown_at_file_shows_candidate(tmp_path):
    """@pic → dropdown 里出现 pic.png (全文 fuzzy-match 不会洗掉正确候选)。

    这是 Task-7 reviewer 发现的真实 runtime bug：
    bare AutoComplete 用全文 '看 @pic' 对 'pic.png' fuzzy-match → score=0 → 候选消失。
    TuiAutoComplete.get_search_string 只返回 'pic'，fuzzy-match 正确命中。
    """
    (tmp_path / "pic.png").write_bytes(b"x")
    app = _AutoCompleteApp(root=tmp_path)
    async with app.run_test(headless=True) as pilot:
        inp = app.query_one("#prompt", Input)
        inp.value = "看 @pic"
        inp.cursor_position = len(inp.value)
        await pilot.pause()
        option_list = app.query_one(AutoCompleteList)
        assert option_list.option_count > 0, (
            "dropdown 为空：'看 @pic' 未产生文件候选 "
            "(可能是 get_search_string 仍用全文做 fuzzy-match)"
        )
        prompts = [
            (option_list.get_option_at_index(i).prompt.plain
             if hasattr(option_list.get_option_at_index(i).prompt, "plain")
             else str(option_list.get_option_at_index(i).prompt))
            for i in range(option_list.option_count)
        ]
        assert any("pic.png" in p for p in prompts), (
            f"@pic dropdown 没有 pic.png，实际: {prompts}"
        )


# ---------------------------------------------------------------------------
# Skill 补全测试（Task 1 新增）
# ---------------------------------------------------------------------------

from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec


def _reg() -> SkillRegistry:
    reg = SkillRegistry()
    reg.register(SkillSpec(name="mytool", description="my tool desc", body="B",
                           base_dir=Path("/tmp"), user_invocable=True))
    reg.register(SkillSpec(name="hidden", description="hidden", body="B",
                           base_dir=Path("/tmp"), user_invocable=False))
    return reg


def _ts(text: str) -> TargetState:
    return TargetState(text=text, cursor_position=len(text))


def test_slash_completion_includes_user_invocable_skills():
    cand = make_tui_candidates(Path("/tmp"), skill_registry=_reg())
    items = cand(_ts("/my"))
    mains = [i.main for i in items]
    assert "/mytool" in mains                    # user-invocable skill 出现
    # description 作为 prefix 提示
    my = next(i for i in items if i.main == "/mytool")
    assert "my tool desc" in str(my.prefix)


def test_slash_completion_excludes_hidden_skill():
    cand = make_tui_candidates(Path("/tmp"), skill_registry=_reg())
    mains = [i.main for i in cand(_ts("/hid"))]
    assert "/hidden" not in mains                 # user_invocable=False 不出现


def test_builtin_command_not_shadowed_by_skill():
    # 构造一个与内置命令同名的 skill（如 "help"），补全里内置优先、不重复
    reg = SkillRegistry()
    reg.register(SkillSpec(name="help", description="skill help", body="B",
                           base_dir=Path("/tmp"), user_invocable=True))
    cand = make_tui_candidates(Path("/tmp"), skill_registry=reg)
    mains = [i.main for i in cand(_ts("/help"))]
    assert mains.count("/help") == 1              # 只出现一次（内置），不因 skill 重复


def test_no_registry_still_lists_builtin():
    cand = make_tui_candidates(Path("/tmp"), skill_registry=None)
    mains = [i.main for i in cand(_ts("/he"))]
    assert "/help" in mains                        # registry=None 不崩，内置照常
