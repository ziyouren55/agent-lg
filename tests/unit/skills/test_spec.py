"""SkillSpec 校验单元测。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.skills.spec import SkillSpec


def _spec(name: str) -> SkillSpec:
    return SkillSpec(name=name, description="d", body="b", base_dir=Path("/tmp"))


def test_valid_name() -> None:
    assert _spec("commit-helper").name == "commit-helper"


@pytest.mark.parametrize("bad", ["Commit", "a_b", "a b", "", "x" * 65, "-x", "x-"])
def test_invalid_name_raises(bad: str) -> None:
    with pytest.raises(ValueError):
        _spec(bad)
