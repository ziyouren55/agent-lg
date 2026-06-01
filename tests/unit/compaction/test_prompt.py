from agent_lg.compaction.prompt import build_summary_system_prompt


def test_prompt_contains_required_sections() -> None:
    p = build_summary_system_prompt(max_chars=4000)
    for section in ["目标", "约束", "已完成进度", "关键决策", "下一步", "关键上下文", "涉及文件"]:
        assert section in p


def test_prompt_includes_max_chars_hint() -> None:
    p = build_summary_system_prompt(max_chars=4000)
    assert "4000" in p


def test_prompt_emphasizes_must_preserve() -> None:
    p = build_summary_system_prompt(max_chars=4000)
    assert "bug" in p.lower() or "task" in p.lower() or "偏好" in p
