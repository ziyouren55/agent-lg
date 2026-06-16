"""E2E：压缩后第二轮仍能正常读文件。

场景：
  - MODEL_CONTEXT_WINDOW=1010 + COMPACT_BUFFER_TOKENS=10 → threshold=1000 tokens
    (首轮 last_input_tokens=0 走 chars/4 降级,~4000 chars 即可触发);
    TAIL_BUDGET_TOKENS=125 (≈500 chars) 控制压后保留量
  - 第一轮：让 agent 读 tests/e2e/_repl_driver.py（3 KB），回答后 transcript 超阈值
  - 第二轮：让 agent 读 tests/e2e/test_repl_sigint.py，验证：
      1. compact 节点确实触发过（compact_events 非空且至少一条 noop=False）
      2. 第二轮 agent 能正确调用 read_file 并给出实质性回答（非空、非乱码）

运行：pytest --run-e2e tests/e2e/test_compact_e2e.py -v -s
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).parent

# 被读文件的绝对路径（让 agent 不用猜路径）
FILE1 = str(HERE / "_repl_driver.py")
FILE2 = str(HERE / "test_repl_sigint.py")


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_compact_fires_and_second_turn_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """两轮对话：第一轮读大文件触发压缩，第二轮读另一个文件验证上下文完整。"""
    # 设置紧凑阈值：MODEL_CONTEXT_WINDOW=1010 + COMPACT_BUFFER_TOKENS=10 → threshold=1000
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "1010")
    monkeypatch.setenv("COMPACT_BUFFER_TOKENS", "10")
    monkeypatch.setenv("TAIL_BUDGET_TOKENS", "125")
    monkeypatch.setenv("LOG_ENABLED", "false")

    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from dotenv import load_dotenv

    from agent_lg.graphs.react import build_react_graph
    from agent_lg.llm import create_chat_model
    from agent_lg.runtime.checkpoint import make_repl_serde
    from agent_lg.runtime.turn import run_turn
    from agent_lg.tools import BUILTIN_TOOLS
    from langgraph.checkpoint.memory import InMemorySaver

    load_dotenv()
    llm = create_chat_model()
    app = build_react_graph(
        llm=llm,
        tools=BUILTIN_TOOLS,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )
    thread_id = str(uuid.uuid4())

    # ── 第一轮：读 _repl_driver.py ──────────────────────────────────────────
    events1: list[dict[str, Any]] = []
    async for ev in run_turn(
        app,
        f"请读取文件 {FILE1}，告诉我这个文件里定义了哪些类。",
        thread_id=thread_id,
    ):
        events1.append(ev)

    # 第一轮应该有 llm_end 事件
    llm_ends_1 = [e for e in events1 if e.get("event") == "on_chat_model_end"]
    assert llm_ends_1, "第一轮没有收到 on_chat_model_end 事件"

    # ── 检查 compact 是否触发 ────────────────────────────────────────────────
    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})

    # compact 必须在某轮触发且成功
    # （可能在第一轮末或第二轮初触发，取决于 chars 计算时机）
    # 至少断言第一轮结束后 transcript 超了阈值，compact_events 可能在第二轮初填充
    transcript_after_turn1 = snapshot.values.get("transcript") or []
    assert len(transcript_after_turn1) > 0, "第一轮结束后 transcript 应非空"

    # ── 第二轮：读 test_repl_sigint.py ──────────────────────────────────────
    events2: list[dict[str, Any]] = []
    async for ev in run_turn(
        app,
        f"好的。现在请读取文件 {FILE2}，告诉我这个文件测试了什么行为。",
        thread_id=thread_id,
    ):
        events2.append(ev)

    # ── 断言：compact 已触发 ─────────────────────────────────────────────────
    snapshot2 = await app.aget_state({"configurable": {"thread_id": thread_id}})
    compact_events2: list[dict] = snapshot2.values.get("compact_events") or []
    assert compact_events2, (
        "两轮结束后 compact_events 仍为空——压缩从未触发。\n"
        f"transcript 长度={len(snapshot2.values.get('transcript', []))}"
    )
    successful = [e for e in compact_events2 if not e.get("noop", False)]
    assert successful, f"compact_events 里没有成功的压缩记录：{compact_events2}"

    # ── 断言：第二轮 agent 实际调用了 read_file ──────────────────────────────
    tool_starts_2 = [
        e for e in events2
        if e.get("event") == "on_tool_start"
        and e.get("name") == "read_file"
    ]
    assert tool_starts_2, (
        "第二轮 agent 没有调用 read_file——压缩后上下文可能丢失导致 agent 迷失。\n"
        f"第二轮事件列表：{[e.get('event') for e in events2]}"
    )

    # ── 断言：第二轮有实质性回答 ─────────────────────────────────────────────
    llm_ends_2 = [e for e in events2 if e.get("event") == "on_chat_model_end"]
    assert llm_ends_2, "第二轮没有收到 on_chat_model_end 事件"

    # 拿最后一次 llm_end 的输出内容
    last_output = llm_ends_2[-1].get("data", {}).get("output")
    assert last_output is not None, "最后一次 llm_end 没有 output"
    content = getattr(last_output, "content", "") or ""
    assert len(content) > 50, f"第二轮 LLM 回答太短（可能是空/乱码）：{content!r}"
