"""remember 工具工厂（路1 主 agent 主动记忆路径）。

主 agent 在对话中识别到值得持久化的信息时主动调用此工具。
与 B2 write 节点共用同一 MemoryStore.write 落盘（DRY）。

用法::

    tool = make_remember_tool(
        store=memory_store,
        thread_id_getter=lambda: config["configurable"]["thread_id"],
        today="2026-07-19",
    )

装配（注入 store + thread_id_getter）由 B6 assemble_tools 完成。
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import get_args

from langchain_core.tools import BaseTool, tool

from agent_lg.memory.models import Memory, MemoryType
from agent_lg.memory.store import MemoryStore

logger = logging.getLogger(__name__)

_VALID_TYPES: frozenset[str] = frozenset(get_args(MemoryType))


def make_remember_tool(
    *,
    store: MemoryStore,
    thread_id_getter: Callable[[], str],
    today: str,
) -> BaseTool:
    """工厂：装配阶段注入运行时依赖，返回 remember 工具。

    Args:
        store: 记忆库磁盘层，供落盘写入（与 B2 write 节点复用同一实例）。
        thread_id_getter: 在工具被调用时取当前 thread_id，用作 origin_session_id 戳。
            使用 getter 而非直接传值，是因为 thread_id 在工厂构造时可能尚未确定。
        today: 当日日期字符串（YYYY-MM-DD），注入供测试替换。
    """

    @tool("remember")
    def remember(name: str, type: str, content: str) -> str:  # noqa: A002
        """将值得持久化的信息写入长期记忆，供后续对话复用。

        何时调用：在对话中识别到以下信息时主动调用——
        用户的长期偏好/角色/习惯（type=user）、纠正或确认（type=feedback）、
        从代码看不出的项目背景（type=project）、外部资源位置（type=reference）。

        不记：代码、文件路径、项目结构、CLAUDE.md 里已有内容、git 历史、一次性调试解法。

        Args:
            name: 记忆条目的唯一标识符（用作文件名，英文小写、连字符分隔，如 user-prefers-ruff）。
            type: 记忆类型，必须是 user/feedback/project/reference 之一。
            content: 要记住的完整内容（可多行）。
        """
        # --- 类型校验：非法则返回提示串，不抛异常，让 LLM 自行纠正重试 ---
        if type not in _VALID_TYPES:
            return f"type 无效，必须是 user/feedback/project/reference 之一，收到：{type!r}"

        # --- description：取 content 第一行（截至 80 字符），作为索引 one-line hook ---
        first_line = content.split("\n", 1)[0].strip()
        description = first_line[:80] if first_line else content[:80]

        mem = Memory(
            name=name,
            description=description,
            type=type,  # type: ignore[arg-type]  # already validated above
            origin_session_id=thread_id_getter(),
            created_at=today,
            body=content,
        )

        try:
            store.write(mem)
        except OSError:
            logger.warning("remember: store.write failed for %r", name, exc_info=True)
            return f"记忆写入失败（磁盘错误），请稍后重试：{name}"

        return f"已记住: {name}"

    return remember
