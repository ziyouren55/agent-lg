"""task_write 工具的边界测试。

覆盖：
- 正常路径：三种状态混合输出
- 空 tasks 拒绝
- 多项 in_progress 拒绝
- content 空字符串拒绝（pydantic）
- status 非法值拒绝（pydantic）
- 状态枚举字面量稳定（防止后人改名漏改 prompt）
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent_lg.errors import ToolError
from agent_lg.tools.task_write import task_write


def test_task_write_renders_mixed_status() -> None:
    result = task_write.invoke({"tasks": [
        {"content": "读文件", "status": "completed"},
        {"content": "改代码", "status": "in_progress"},
        {"content": "跑测试", "status": "pending"},
    ]})
    assert "📋 任务清单（共 3 项）" in result
    assert "[✓] 1. 读文件" in result
    assert "[▶] 2. 改代码" in result
    assert "← 进行中" in result
    assert "[ ] 3. 跑测试" in result


def test_task_write_empty_tasks_raises_tool_error() -> None:
    with pytest.raises(ToolError) as exc:
        task_write.invoke({"tasks": []})
    assert "tasks 不能为空" in str(exc.value)


def test_task_write_multiple_in_progress_raises_tool_error() -> None:
    with pytest.raises(ToolError) as exc:
        task_write.invoke({"tasks": [
            {"content": "a", "status": "in_progress"},
            {"content": "b", "status": "in_progress"},
        ]})
    assert "in_progress" in str(exc.value)
    assert "2" in str(exc.value)


def test_task_write_empty_content_rejected_by_schema() -> None:
    with pytest.raises(ValidationError):
        task_write.invoke({"tasks": [
            {"content": "", "status": "pending"},
        ]})


def test_task_write_invalid_status_rejected_by_schema() -> None:
    with pytest.raises(ValidationError):
        task_write.invoke({"tasks": [
            {"content": "x", "status": "blocked"},
        ]})


def test_task_write_status_literals_are_stable() -> None:
    """硬编码三个 status 字面量做断言：阻止后人改名漏改 prompt。

    如果未来改了 status 枚举，这个断言会先失败，提醒同步改 prompt 文档。
    """
    from agent_lg.tools.task_write import _STATUS_GLYPH

    assert set(_STATUS_GLYPH.keys()) == {"pending", "in_progress", "completed"}
    assert _STATUS_GLYPH["pending"] == "[ ]"
    assert _STATUS_GLYPH["in_progress"] == "[▶]"
    assert _STATUS_GLYPH["completed"] == "[✓]"
