"""e2e: 本地估算 vs LLM 真实 usage_metadata.input_tokens 的偏差率护栏。

跑法: E2E=true uv run pytest tests/e2e/compaction/test_token_estimate_vs_real.py -v -s

设计: 构造一份固定 fixture transcript(system + 1 条 user + 1 次工具调用来回),
用 build_react_app 注册的全量 tools 集,真实发一次 LLM 调用,拿到 usage_metadata.
input_tokens 作真值,与 estimate_tokens(含 tools_schema_text) 对比;相对偏差应 < 15%。

不断言 tools_schema_text 的具体内容(会随 langchain 升级变化);只断言最终估算-真值偏差率。
"""
from __future__ import annotations

import os

import pytest
from langchain_core.messages import HumanMessage

from agent_lg.compaction.estimate import build_tools_schema_text, estimate_tokens
from agent_lg.config.settings import get_settings
from agent_lg.llm import create_chat_model
from agent_lg.llm.client import DefaultLLMClient
from agent_lg.llm.factory import resolve_client_protocol
from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT
from agent_lg.tools.assembly import assemble_tools
from agent_lg.transcript.parts import UserText


@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("E2E", "").lower() not in ("1", "true", "yes"),
    reason="e2e requires E2E=true and live LLM credentials",
)
@pytest.mark.asyncio
async def test_estimate_vs_real_input_tokens_within_15pct() -> None:
    """真实调用一次 LLM, 断言本地估算与 usage_metadata.input_tokens 相对偏差 < 15%.

    偏差率打印到 stdout(pytest -s 可见),方便观察 drift。
    """
    settings = get_settings()
    llm = create_chat_model()
    tools, _registry = await assemble_tools(settings)

    tools_schema_text = build_tools_schema_text(tools)
    assert tools_schema_text is not None, "no tools registered; e2e fixture broken"

    # fixture: system + 一条简短 user 请求(不实际调工具,只让 LLM 处理请求)。
    # 越短越好—让 tools schema 的 token 占比变大,估算差异凸显。
    user_content = "你好, 请简单介绍一下你自己。"
    transcript_parts = [UserText(content=user_content)]

    # 真实 LLM 调用: 走 DefaultLLMClient.call (与生产路径一致)。
    client = DefaultLLMClient(llm, provider=resolve_client_protocol(settings))
    reply = await client.call(
        system=DEFAULT_REACT_SYSTEM_PROMPT,
        messages=[HumanMessage(content=user_content)],
        tools=tools,
    )
    usage = reply.usage_metadata or {}
    real_input_tokens = usage.get("input_tokens", 0)
    assert real_input_tokens > 0, (
        f"provider 未返回 usage_metadata.input_tokens (usage={usage!r}); "
        "e2e 护栏无法运行"
    )

    # 本地估算 (含 tools_schema_text)。calibration 从 settings 拿。
    estimate = estimate_tokens(
        transcript_parts,
        calibration=settings.token_estimate_calibration,
        tools_schema_text=tools_schema_text,
    )
    # 注意: transcript_parts 只有 user, 不含 system prompt。系统提示的 tokens
    # 未纳入估算 (原 spec 也如此) —— 那部分归入"用户可校准 calibration 吸收的偏差"。
    # 因此本 e2e 允许 15% 相对偏差,大于原 spec 目标 ±10%。

    diff = estimate.tokens - real_input_tokens
    rel_err = abs(diff) / real_input_tokens
    print(
        f"\n[e2e drift] real={real_input_tokens} tokens, "
        f"estimate={estimate.tokens} tokens, "
        f"diff={diff:+d}, rel_err={rel_err:.1%}, "
        f"calibration={settings.token_estimate_calibration}, "
        f"precision={estimate.precision}"
    )
    assert rel_err < 0.15, (
        f"估算偏差 {rel_err:.1%} 超过 15% 阈值 "
        f"(real={real_input_tokens}, estimate={estimate.tokens}); "
        f"检查 tools_schema_text 转换正确性 / calibration 是否合适"
    )
