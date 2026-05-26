"""项目级 pytest fixtures。

- _clean_settings_cache：每个测试自动清 lru_cache，避免上一个测试的配置泄漏到下一个
- clean_llm_env：按需注入，清空 LLM_* 环境变量（用于测试缺失配置场景）
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from agent_lg.config.settings import get_settings


@pytest.fixture(autouse=True)
def _clean_settings_cache() -> Generator[None, None, None]:
    """每个测试前后清 get_settings 缓存，避免跨测试污染。"""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清空所有 LLM_* 环境变量。模拟"用户什么都没配"的场景。"""
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL_ID", "LLM_TEMPERATURE"):
        monkeypatch.delenv(key, raising=False)
