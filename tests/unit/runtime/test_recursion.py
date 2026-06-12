"""RuntimeRecursionConfig 单元测试。"""

from __future__ import annotations

import pytest

from agent_lg.errors.types import ConfigError
from agent_lg.runtime.recursion import PRESETS, RuntimeRecursionConfig


class _FakeSettings:
    react_soft_limit = 50
    react_extension_grants = 3
    react_extension_size = 50
    react_hard_ceiling = 500


def test_runtime_config_from_settings() -> None:
    cfg = RuntimeRecursionConfig.from_settings(_FakeSettings())  # type: ignore[arg-type]
    assert cfg.soft_limit == 50
    assert cfg.extension_grants == 3
    assert cfg.extension_size == 50
    assert cfg.hard_ceiling == 500
    assert cfg.grants_used == 0


def test_runtime_config_validate_accepts_valid() -> None:
    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=10, hard_ceiling=100
    )
    cfg.validate()  # 不抛


def test_runtime_config_validate_rejects_negative_soft_limit() -> None:
    cfg = RuntimeRecursionConfig(
        soft_limit=0, extension_grants=2, extension_size=10, hard_ceiling=100
    )
    with pytest.raises(ConfigError, match="soft_limit"):
        cfg.validate()


def test_runtime_config_validate_rejects_negative_grants() -> None:
    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=-1, extension_size=10, hard_ceiling=100
    )
    with pytest.raises(ConfigError, match="extension_grants"):
        cfg.validate()


def test_runtime_config_validate_rejects_zero_extension_size() -> None:
    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=0, hard_ceiling=100
    )
    with pytest.raises(ConfigError, match="extension_size"):
        cfg.validate()


def test_runtime_config_validate_rejects_ceiling_below_soft() -> None:
    cfg = RuntimeRecursionConfig(
        soft_limit=100, extension_grants=2, extension_size=10, hard_ceiling=50
    )
    with pytest.raises(ConfigError, match="hard_ceiling"):
        cfg.validate()


def test_runtime_config_grants_used_zero_grants_allowed() -> None:
    """grants=0 是合法的(等价于禁用续杯)。"""
    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=0, extension_size=10, hard_ceiling=10
    )
    cfg.validate()  # 不抛


def test_reset_grants() -> None:
    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=10, hard_ceiling=100
    )
    cfg.grants_used = 2
    cfg.reset_grants()
    assert cfg.grants_used == 0


def test_preset_keys_match_design() -> None:
    """spec §5.3 的 5 个 preset 都存在。"""
    assert set(PRESETS.keys()) == {"tight", "default", "long", "off", "unlimited"}


def test_preset_values_construct_valid_config() -> None:
    """每个 preset 的值都能构造合法 dataclass。"""
    for name, fields in PRESETS.items():
        cfg = RuntimeRecursionConfig(**fields)
        cfg.validate()  # 不抛


def test_preset_off_has_zero_grants() -> None:
    """off preset 等价于禁用续杯。"""
    assert PRESETS["off"]["extension_grants"] == 0


def test_preset_default_matches_settings_defaults() -> None:
    """default preset 必须和 Settings 字段默认值同步。"""
    assert PRESETS["default"]["soft_limit"] == 50
    assert PRESETS["default"]["extension_grants"] == 3
    assert PRESETS["default"]["extension_size"] == 50
    assert PRESETS["default"]["hard_ceiling"] == 500
