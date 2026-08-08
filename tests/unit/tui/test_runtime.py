"""build_tui_runtime 测试：最小装配产出可跑 graph。

只 mock LLM（项目允许边界），真跑 assemble_tools + build_react_graph。
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent_lg.config.settings import Settings
from agent_lg.tui.runtime import TuiRuntime, build_tui_runtime


def _settings() -> Settings:
    # _env_file=None：不让仓库 .env 漏进测试（项目红线）。
    # llm_api_provider="openai" 是直连场景（client_protocol="openai"），
    # 不需要 llm_base_url，也不需要 llm_model_provider。
    return Settings(
        _env_file=None,
        llm_api_key="test-key",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
    )


@pytest.mark.asyncio
async def test_build_tui_runtime_returns_compiled_app():
    fake = FakeListChatModel(responses=["hi"])
    rt = await build_tui_runtime(_settings(), llm=fake)
    assert isinstance(rt, TuiRuntime)
    assert rt.app is not None
    assert isinstance(rt.thread_id, str) and len(rt.thread_id) > 0
    # graph 可查 state（编译成功的信号）
    state = rt.app.get_state({"configurable": {"thread_id": rt.thread_id}})
    assert state is not None


@pytest.mark.asyncio
async def test_build_tui_runtime_full_assembly_fields():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["hi"]))
    # 全装配后字段齐备(供 slash / 状态栏 / resume 用)
    assert rt.settings is not None
    assert rt.blob_store is not None
    assert rt.session_store is not None
    assert rt.recursion_config is not None
    assert rt.system_prompt_text
    assert rt.mcp_manager is None  # mcp_enabled=False
