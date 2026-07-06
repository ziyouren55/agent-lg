"""tests for token_estimate_calibration settings field."""

from __future__ import annotations

import pytest

from agent_lg.config.settings import Settings


@pytest.fixture
def base_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")


def test_default_is_1_0(base_env: None) -> None:
    """默认 1.0(中性起点,2026-07-06 起补齐 tools schema 到估算里)。"""
    s = Settings()  # type: ignore[call-arg]
    assert s.token_estimate_calibration == 1.0


def test_env_override(monkeypatch: pytest.MonkeyPatch, base_env: None) -> None:
    """TOKEN_ESTIMATE_CALIBRATION env 可覆盖。"""
    monkeypatch.setenv("TOKEN_ESTIMATE_CALIBRATION", "1.8")
    s = Settings()  # type: ignore[call-arg]
    assert s.token_estimate_calibration == 1.8


def test_must_be_positive(monkeypatch: pytest.MonkeyPatch, base_env: None) -> None:
    """gt=0 — 0 或负数应触发 ValidationError。"""
    monkeypatch.setenv("TOKEN_ESTIMATE_CALIBRATION", "0")
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_negative_rejected(monkeypatch: pytest.MonkeyPatch, base_env: None) -> None:
    monkeypatch.setenv("TOKEN_ESTIMATE_CALIBRATION", "-1.0")
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]
