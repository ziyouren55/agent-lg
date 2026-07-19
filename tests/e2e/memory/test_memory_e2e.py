"""E2E: 真 LLM 跑记忆提炼→落盘→召回闭环。

场景：
  1. 用户在对话中表达一个持久偏好（"以后所有单元测试都用 pytest fixtures 风格"）
  2. 真 build_memory_graph + 真 LLM 提炼 → 断言 topic .md 文件落盘，内容含该偏好
  3. 真 recall_memories + 真 LLM selector → 断言召回串非空且含该偏好关键词

门控双闸：
  - @pytest.mark.e2e → conftest 的 --run-e2e 开关（默认跳）
  - skipif(not E2E) → 额外 env 开关
  - E2E=true 但缺 LLM_API_KEY → xfail(strict=True)，不静默跳（守红线3）

跑法：
    set -a; source .env; set +a
    E2E=true uv run pytest tests/e2e/memory -v -s --run-e2e
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

_HAS_E2E = os.environ.get("E2E", "").lower() in ("1", "true", "yes")
_HAS_KEY = bool(os.environ.get("LLM_API_KEY"))
_TODAY = date.today().isoformat()


@pytest.mark.e2e
@pytest.mark.skipif(not _HAS_E2E, reason="e2e requires E2E=true")
@pytest.mark.xfail(
    _HAS_E2E and not _HAS_KEY,
    strict=True,
    reason="E2E=true 但缺 LLM_API_KEY —— 不静默跳,标记 xfail-strict",
)
@pytest.mark.asyncio
async def test_memory_distill_then_recall_e2e(tmp_path: Path) -> None:
    """真 LLM 提炼用户偏好 → 落盘 topic 文件 → 真 LLM 召回包含该偏好。"""
    from dotenv import load_dotenv

    from agent_lg.config.settings import get_settings
    from agent_lg.llm import DefaultLLMClient, create_chat_model
    from agent_lg.llm.factory import resolve_client_protocol
    from agent_lg.memory.graph import build_memory_graph
    from agent_lg.memory.recall import recall_memories
    from agent_lg.memory.store import MemoryStore

    load_dotenv()

    # 隔离记忆目录到 tmp_path，不污染真实 .agent-lg/memory/
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()

    # 构造真实 LLM + client
    settings = get_settings()
    llm = create_chat_model(settings)
    provider = resolve_client_protocol(settings)
    client = DefaultLLMClient(llm, provider=provider)

    store = MemoryStore(memory_dir)

    # -----------------------------------------------------------------------
    # Phase 1: 提炼
    # 模拟一段对话，用户表达了一个持久偏好
    # -----------------------------------------------------------------------
    user_preference = "以后所有单元测试都用 pytest fixtures 风格，不要用 unittest.TestCase"
    messages = [
        HumanMessage(content=user_preference),
        AIMessage(content="明白，我会记住这个偏好，以后帮你写测试时统一用 pytest fixtures 风格。"),
    ]

    memory_graph = build_memory_graph(
        client=client,
        store=store,
        today=_TODAY,
    )

    result = await memory_graph.ainvoke(
        {
            "new_messages": messages,
            "manifest": "",
            "thread_id": "e2e-test-session",
        }
    )

    written: list[str] = result.get("written") or []
    assert written, (
        "提炼阶段：LLM 未提炼出任何记忆，written 为空。\n"
        f"extracted={result.get('extracted')}"
    )

    # 断言 topic 文件真实落盘
    topic_files = list(memory_dir.glob("*.md"))
    # 排除 MEMORY.md 索引
    topic_files = [f for f in topic_files if f.name != "MEMORY.md"]
    assert topic_files, (
        f"提炼阶段：written={written} 但 memory_dir 中无 topic .md 文件。"
    )

    # 断言至少一个文件的内容包含偏好关键词
    keywords = ["pytest", "fixture", "unittest"]
    found_keyword = False
    topic_contents: list[str] = []
    for tf in topic_files:
        content = tf.read_text(encoding="utf-8")
        topic_contents.append(content)
        if any(kw in content for kw in keywords):
            found_keyword = True
            break

    assert found_keyword, (
        f"提炼阶段：topic 文件存在但内容不含偏好关键词 {keywords}。\n"
        f"文件内容：{topic_contents}"
    )

    # -----------------------------------------------------------------------
    # Phase 2: 召回
    # 用与偏好话题相关的 query，断言召回串含偏好内容
    # -----------------------------------------------------------------------
    recall_str = await recall_memories(
        store=store,
        client=client,
        query="帮我写一个单元测试",
        top_k=5,
        freshness_warn_days=7,
        today=_TODAY,
    )

    assert recall_str, (
        "召回阶段：recall_memories 返回空串，LLM selector 未选中任何记忆。\n"
        f"memory_dir 中的文件：{[f.name for f in memory_dir.glob('*.md')]}"
    )

    assert any(kw in recall_str for kw in keywords), (
        f"召回阶段：recall_str 非空但不含偏好关键词 {keywords}。\n"
        f"recall_str={recall_str!r}"
    )
