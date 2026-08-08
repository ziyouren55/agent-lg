"""build_agent_runtime 前端无关全装配测试。只 mock LLM(项目允许边界)。"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent_lg.config.settings import Settings
from agent_lg.media.blob import FileBlobStore
from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.runtime.assembly import AgentRuntime, build_agent_runtime


def _settings(**over) -> Settings:
    base = dict(
        _env_file=None, llm_api_key="k", llm_model_id="fake",
        llm_api_provider="openai", mcp_enabled=False, archive_enabled=False,
        memory_enabled=False,
    )
    base.update(over)
    return Settings(**base)


@pytest.mark.asyncio
async def test_build_agent_runtime_minimal():
    s = _settings()
    blob = FileBlobStore(resolve_archive_dir(s))
    rt = await build_agent_runtime(FakeListChatModel(responses=["hi"]), s, blob, mcp_manager=None)
    assert isinstance(rt, AgentRuntime)
    assert rt.app is not None
    assert isinstance(rt.tools, list) and len(rt.tools) > 0
    assert rt.memory_components is None  # memory_enabled=False
    assert isinstance(rt.system_prompt_text, str) and rt.system_prompt_text
    # graph 可 get_state = 编译成功
    st = rt.app.get_state({"configurable": {"thread_id": "t"}})
    assert st is not None


@pytest.mark.asyncio
async def test_build_agent_runtime_memory_on_injects_components():
    s = _settings(memory_enabled=True)
    blob = FileBlobStore(resolve_archive_dir(s))
    rt = await build_agent_runtime(FakeListChatModel(responses=["hi"]), s, blob, mcp_manager=None)
    assert rt.memory_components is not None  # memory_enabled=True → 构造
