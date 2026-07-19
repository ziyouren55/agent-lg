"""召回选择器：从记忆库中挑选与当前任务相关的记忆，拼成可直接注入的 system-reminder。

公开接口
--------
recall_memories  async 主函数
_freshness_note  纯函数，计算记忆新鲜度告警串（today 由调用方传入，保持可测性）
"""
from __future__ import annotations

import datetime
import logging

from langchain_core.messages import HumanMessage

from agent_lg.llm.client import LLMClient, StructuredResult
from agent_lg.memory.models import Memory, RecallSelection
from agent_lg.memory.prompts import RECALL_SELECTOR_PROMPT
from agent_lg.memory.store import MemoryStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 纯函数：新鲜度告警
# ---------------------------------------------------------------------------

def _freshness_note(created_at: str, today: str, warn_days: int) -> str:
    """若 created_at 距 today 超过 warn_days 天，返回中文告警串；否则返回 ""。

    created_at 和 today 均为 "YYYY-MM-DD" 字符串。
    created_at 为空或无法解析时静默返回 ""，不崩溃。
    today 由调用方传入，避免在函数内部取当前日期（保持纯函数可测）。
    """
    if not created_at:
        return ""
    try:
        d_created = datetime.date.fromisoformat(created_at)
        d_today = datetime.date.fromisoformat(today)
    except ValueError:
        return ""
    age_days = (d_today - d_created).days
    if age_days > warn_days:
        return f"（此记忆记录于 {age_days} 天前，涉及代码/文件请先核实）"
    return ""


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

async def recall_memories(
    *,
    store: MemoryStore,
    client: LLMClient,
    query: str,
    top_k: int,
    freshness_warn_days: int,
    today: str | None = None,
) -> str:
    """从记忆库中召回与 query 相关的记忆，返回可直接注入的 system-reminder 字符串。

    流程：
        1. store.list_memories() → 无则返 ""
        2. 拼 manifest（name + description）
        3. client.call_structured(RecallSelection, ...) → 取 selected_files[:top_k]
        4. 读每个文件正文，附新鲜度告警
        5. 拼成 <system-reminder>...</system-reminder> 返回

    today: 可选注入今日日期（"YYYY-MM-DD"），用于确定性测试 freshness 路径。
           None（默认）时取 datetime.date.today().isoformat()。
    任何 LLM / 解析异常 → warn + 返 ""（降级，不崩）。
    """
    memories = store.list_memories()
    if not memories:
        return ""

    # 1. 构建 manifest
    manifest_lines = [f"- {m.name}.md：{m.description}" for m in memories]
    manifest = "\n".join(manifest_lines)
    user_message = HumanMessage(content=f"记忆清单：\n{manifest}\n\n当前任务：{query}")

    # 2. 调用 LLM 选择器
    try:
        result: StructuredResult[RecallSelection] = await client.call_structured(
            schema=RecallSelection,
            system=RECALL_SELECTOR_PROMPT,
            messages=[user_message],
        )
    except Exception:
        logger.warning("recall_memories: LLM call failed, degrading to no injection", exc_info=True)
        return ""

    if result.parsed is None:
        logger.warning("recall_memories: LLM returned unparseable result, degrading to no injection")
        return ""

    # 3. 截断到 top_k
    selected: list[str] = result.parsed.selected_files[:top_k]
    if not selected:
        return ""

    # 4. 读正文，附新鲜度告警
    effective_today = today if today is not None else datetime.date.today().isoformat()
    sections: list[str] = []
    for file_name in selected:
        mem: Memory | None = store.read_memory(file_name)
        if mem is None:
            logger.warning("recall_memories: selected file %r not found, skipping", file_name)
            continue
        note = _freshness_note(created_at=mem.created_at, today=effective_today, warn_days=freshness_warn_days)
        header = f"## {mem.name}{('  ' + note) if note else ''}"
        sections.append(f"{header}\n{mem.body}")

    if not sections:
        return ""

    # 5. 拼成 system-reminder
    body = "\n\n".join(sections)
    return f"<system-reminder>\n{body}\n</system-reminder>"
