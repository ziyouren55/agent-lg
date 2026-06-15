"""E2E：三轮对话 + 极短上下文窗口，验证压缩机制全程无 400 错误。

场景：
  - MODEL_CONTEXT_WINDOW=810 + COMPACT_BUFFER_TOKENS=10 → threshold=800 tokens
    (首轮 last_input_tokens=0 走 chars/4 降级,~3200 chars 即可触发);
    COMPACT_PRESERVE_RECENT_CHARS=300
  - 每轮让 agent 读一个真实文件（足够大，保证每轮工具调用后 transcript 涨超阈值）
  - 验证：
      1. 每轮都有实质性 LLM 回答（非空、非乱码）
      2. 三轮内压缩至少触发一次且至少一次成功
      3. 全程没有 BadRequestError（400）崩掉

运行：pytest --run-e2e tests/e2e/test_compact_three_turns.py -v -s
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).parent

# 三个目标文件，每个都足够大，保证读完后 transcript 超阈值
FILE1 = str(HERE / "_repl_driver.py")
FILE2 = str(HERE / "test_repl_sigint.py")
FILE3 = str(HERE.parent.parent / "src/agent_lg/cli/render.py")


def _last_llm_content(events: list[dict[str, Any]]) -> str:
    """从事件流里取最后一次 on_chat_model_end 的输出文本。"""
    for ev in reversed(events):
        if ev.get("event") == "on_chat_model_end":
            output = ev.get("data", {}).get("output")
            if output is not None:
                return str(getattr(output, "content", "") or "")
    return ""


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_three_turns_with_aggressive_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """三轮读文件 + 极短上下文，全程不 400，压缩至少成功一次。"""
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "810")
    monkeypatch.setenv("COMPACT_BUFFER_TOKENS", "10")
    monkeypatch.setenv("COMPACT_PRESERVE_RECENT_CHARS", "300")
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

    all_events: list[list[dict[str, Any]]] = []

    prompts = [
        f"请读取文件 {FILE1}，告诉我这个文件里定义了哪些函数。",
        f"好。现在请读取文件 {FILE2}，告诉我这个文件测试了什么行为。",
        f"好。现在请读取文件 {FILE3}，告诉我这个文件里有哪些主要的 class。",
    ]

    for turn_idx, prompt in enumerate(prompts, start=1):
        events: list[dict[str, Any]] = []
        try:
            async for ev in run_turn(app, prompt, thread_id=thread_id):
                events.append(ev)
        except Exception as exc:
            pytest.fail(f"第 {turn_idx} 轮抛出异常（期望无 400）：{exc}")

        all_events.append(events)

        # 每轮都要有 LLM 回答
        llm_ends = [e for e in events if e.get("event") == "on_chat_model_end"]
        assert llm_ends, f"第 {turn_idx} 轮没有收到 on_chat_model_end 事件"

        content = _last_llm_content(events)
        assert len(content) > 20, (
            f"第 {turn_idx} 轮 LLM 回答太短（可能空/乱码）：{content!r}"
        )

    # 三轮结束后验证压缩至少触发且成功一次
    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    compact_events: list[dict] = snapshot.values.get("compact_events") or []
    assert compact_events, (
        "三轮结束后 compact_events 仍为空——压缩从未触发。\n"
        f"transcript 长度={len(snapshot.values.get('transcript', []))}"
    )
    successful = [e for e in compact_events if e.get("success")]
    assert successful, (
        f"压缩触发了但全部失败：{compact_events}\n"
        "最可能原因：head_messages 协议不合法（孤儿 tool_call/tool_result）"
    )
