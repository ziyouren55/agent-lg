"""项目级 pytest fixtures。

- _clean_settings_cache：每个测试自动清 lru_cache，避免上一个测试的配置泄漏到下一个
- clean_llm_env：按需注入，清空 LLM_* 环境变量（用于测试缺失配置场景）
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from agent_lg.config.settings import (
    _emit_deprecated_alias_warning_once,
    _emit_unknown_model_warning_once,
    get_settings,
)


@pytest.fixture(autouse=True)
def _clean_settings_cache() -> Generator[None, None, None]:
    """每个测试前后清 get_settings 与 warning 缓存，避免跨测试污染。"""
    get_settings.cache_clear()
    _emit_unknown_model_warning_once.cache_clear()
    _emit_deprecated_alias_warning_once.cache_clear()
    yield
    get_settings.cache_clear()
    _emit_unknown_model_warning_once.cache_clear()
    _emit_deprecated_alias_warning_once.cache_clear()


@pytest.fixture(autouse=True)
def _disable_archive_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认关闭归档，避免测试污染文件系统。需要测归档逻辑的测试显式 enable。"""
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "false")


@pytest.fixture
def clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清空所有 LLM_* 环境变量。模拟"用户什么都没配"的场景。"""
    for key in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL_ID",
        "LLM_TEMPERATURE",
        "LLM_API_PROVIDER",
        "LLM_MODEL_PROVIDER",
    ):
        monkeypatch.delenv(key, raising=False)


def pytest_addoption(parser: pytest.Parser) -> None:
    """加 --run-e2e flag。e2e 测试默认跳过（subprocess + 信号，慢且对环境敏感）。"""
    parser.addoption(
        "--run-e2e",
        action="store_true",
        default=False,
        help="run e2e tests (subprocess + signals); slow",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """没传 --run-e2e 时，给所有 @pytest.mark.e2e 测试加 skip 标记。"""
    if config.getoption("--run-e2e"):
        return
    skip_e2e = pytest.mark.skip(reason="e2e disabled (use --run-e2e to enable)")
    for item in items:
        if "e2e" in item.keywords:
            item.add_marker(skip_e2e)
