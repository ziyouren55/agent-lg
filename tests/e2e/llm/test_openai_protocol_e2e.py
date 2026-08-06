"""E2E: openai 契约腿真跑一轮。

场景：LLM_MODEL_PROVIDER=openai + LLM_API_PROVIDER=litellm 组合下，
resolve_client_protocol 返回 "openai"，build_react_graph 跑一轮文字对话，
全程不抛 ValueError: unsupported LLM provider，不 400，回复非空。

门控：
  - E2E=true 环境变量（模块级 skipif，项目统一约定）
  - 缺 LLM_API_KEY / LLM_BASE_URL → pytest.xfail() 即时标 xfail（红线3：不静默 skip）

跑法（无凭据时）：
    E2E=true uv run pytest tests/e2e/llm/test_openai_protocol_e2e.py -v --run-e2e
    → xfailed（缺 key），非 skipped、非 error

跑法（有凭据时）：
    set -a; source .env; set +a
    E2E=true uv run pytest tests/e2e/llm/test_openai_protocol_e2e.py -v -s --run-e2e
    → PASSED
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("E2E") not in ("1", "true", "yes"),
    reason="E2E 门控：设 E2E=true 运行",
)


@pytest.fixture
def openai_e2e_settings():
    """构造 LLM_MODEL_PROVIDER=openai 的 Settings。

    缺 LLM_API_KEY 或 LLM_BASE_URL 时立即 xfail（不静默 skip，守红线3）。
    """
    from agent_lg.config.settings import Settings

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    if not api_key or not base_url:
        pytest.xfail("缺 LLM_API_KEY/LLM_BASE_URL：openai e2e 需真实网关凭据（xfail，不静默 skip）")

    return Settings(
        _env_file=None,
        LLM_API_KEY=api_key,
        LLM_BASE_URL=base_url,
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
        LLM_MODEL_ID=os.getenv("E2E_OPENAI_MODEL", "gpt-4o-mini"),
    )


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_openai_protocol_one_turn_text(openai_e2e_settings) -> None:
    """LLM_MODEL_PROVIDER=openai 走真实网关，一轮文本对话跑通。

    验证 openai 契约腿：prepare_messages 不抛 unsupported provider，
    LLM 返回非空回复。
    """
    from agent_lg.graphs.react import build_react_graph
    from agent_lg.graphs.state import initial_react_state
    from agent_lg.llm.factory import create_chat_model, resolve_client_protocol

    settings = openai_e2e_settings
    assert resolve_client_protocol(settings) == "openai", (
        f"期望 openai 协议，实际 {resolve_client_protocol(settings)!r}"
    )

    llm = create_chat_model(settings)
    app = build_react_graph(llm, tools=[])
    # initial_react_state(user_input: str) 接受字符串，非 parts 列表
    state = initial_react_state("用一句话说你好")
    result = await app.ainvoke(state, {"recursion_limit": 10})

    from agent_lg.transcript import AssistantText

    texts = [
        p for p in result["transcript"]
        if isinstance(p, AssistantText) and p.content.strip()
    ]
    assert texts, (
        "openai 契约腿未产出非空 AssistantText 回复。\n"
        f"transcript={result['transcript']!r}"
    )
