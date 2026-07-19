"""tests/unit/memory/test_prompts.py

守护 EXTRACT_JUDGE_PROMPT 和 REMEMBER_TOOL_GUIDANCE 的关键段不被误删。
TDD Step 1: 先写断言，Step 2 确认 RED，Step 3 实现后确认 GREEN。
"""

import pytest

from agent_lg.memory.prompts import EXTRACT_JUDGE_PROMPT, REMEMBER_TOOL_GUIDANCE


# ──────────────────────────────────────────────
# EXTRACT_JUDGE_PROMPT
# ──────────────────────────────────────────────


class TestExtractJudgePrompt:
    def test_non_empty(self) -> None:
        assert EXTRACT_JUDGE_PROMPT.strip(), "EXTRACT_JUDGE_PROMPT 不能为空"

    # --- 四类 type 关键词 ---

    def test_contains_type_user(self) -> None:
        assert "user" in EXTRACT_JUDGE_PROMPT.lower(), "应包含 type=user"

    def test_contains_type_feedback(self) -> None:
        assert "feedback" in EXTRACT_JUDGE_PROMPT.lower(), "应包含 type=feedback"

    def test_contains_type_project(self) -> None:
        assert "project" in EXTRACT_JUDGE_PROMPT.lower(), "应包含 type=project"

    def test_contains_type_reference(self) -> None:
        assert "reference" in EXTRACT_JUDGE_PROMPT.lower(), "应包含 type=reference"

    # --- WHAT_NOT_TO_SAVE 最关键段 (CC精髓防线) ---

    def test_what_not_to_save_even_if_user_asks(self) -> None:
        """最关键防线: 即使用户明确要求也不记这些。"""
        assert "即使用户" in EXTRACT_JUDGE_PROMPT, (
            "应明确提及「即使用户明确要求也不记」的防线"
        )

    def test_counter_question_for_nonobvious(self) -> None:
        """对 PR 列表/变更摘要须反问「什么是非显然的」。"""
        assert "非显然" in EXTRACT_JUDGE_PROMPT, (
            "应提及对非显然确认的反问机制"
        )

    def test_contains_claude_md_exclusion(self) -> None:
        """不记 CLAUDE.md 里已有的内容——这是最重要的防重复收集规则。"""
        assert "CLAUDE.md" in EXTRACT_JUDGE_PROMPT, "应明确提及不记 CLAUDE.md 已有内容"

    def test_contains_code_path_exclusion(self) -> None:
        """代码/文件路径/项目结构不该记——读代码就能得到。"""
        low = EXTRACT_JUDGE_PROMPT.lower()
        assert "代码" in low or "文件路径" in low, "应提及不记代码/文件路径"

    def test_what_not_to_save_section_present(self) -> None:
        """应有一个专门说明「不该记什么」的段落。"""
        low = EXTRACT_JUDGE_PROMPT.lower()
        assert "不该记" in low or "不要记" in low or "不记" in low, (
            "应包含明确的「不该记」段落"
        )

    # --- 两步保存指令 ---

    def test_contains_two_step_save_instruction(self) -> None:
        """应包含两步保存流程：topic 文件 + MEMORY.md 索引。"""
        assert "MEMORY.md" in EXTRACT_JUDGE_PROMPT and "索引" in EXTRACT_JUDGE_PROMPT, (
            "应包含更新 MEMORY.md 索引的两步保存说明"
        )

    def test_contains_dedup_instruction(self) -> None:
        """先查重、能更新已有就不新建。"""
        low = EXTRACT_JUDGE_PROMPT.lower()
        assert "查重" in low or "已有" in low or "更新" in low, (
            "应包含查重/更新已有记忆的指令"
        )

    # --- 目标句 ---

    def test_contains_goal_sentence(self) -> None:
        """应有目标句：了解用户是谁、如何协作。"""
        low = EXTRACT_JUDGE_PROMPT.lower()
        assert "用户" in low and ("协作" in low or "偏好" in low or "背景" in low), (
            "应包含目标句（了解用户 + 协作/偏好/背景）"
        )


# ──────────────────────────────────────────────
# REMEMBER_TOOL_GUIDANCE
# ──────────────────────────────────────────────


class TestRememberToolGuidance:
    def test_non_empty(self) -> None:
        assert REMEMBER_TOOL_GUIDANCE.strip(), "REMEMBER_TOOL_GUIDANCE 不能为空"

    def test_mentions_remember(self) -> None:
        assert "remember" in REMEMBER_TOOL_GUIDANCE.lower(), (
            "应提及 remember 工具名"
        )

    def test_mentions_four_types(self) -> None:
        low = REMEMBER_TOOL_GUIDANCE.lower()
        for typ in ("user", "feedback", "project", "reference"):
            assert typ in low, f"应提及四类 type 之一: {typ}"

    def test_contains_not_save_code_or_claude_md(self) -> None:
        """精简版也要包含最重要的不记规则。"""
        low = REMEMBER_TOOL_GUIDANCE.lower()
        has_code_exclusion = "代码" in low or "文件路径" in low
        has_claude_md_exclusion = "claude.md" in low
        assert has_code_exclusion and has_claude_md_exclusion, (
            "REMEMBER_TOOL_GUIDANCE 应同时提及不记代码/路径 AND 不记 CLAUDE.md 已有内容"
        )
