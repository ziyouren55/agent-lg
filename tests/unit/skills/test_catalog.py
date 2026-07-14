"""catalog 文本生成单元测。"""
from __future__ import annotations

from pathlib import Path

from agent_lg.skills.catalog import build_catalog
from agent_lg.skills.spec import SkillSpec


def _spec(name: str, **kw: object) -> SkillSpec:
    return SkillSpec(name=name, description=f"用于{name}", body="b", base_dir=Path("/tmp"), **kw)  # type: ignore[arg-type]


def test_catalog_lists_name_and_description() -> None:
    text = build_catalog([_spec("a"), _spec("b")])
    assert "a: 用于a" in text
    assert "b: 用于b" in text


def test_catalog_includes_when_to_use() -> None:
    text = build_catalog([_spec("a", when_to_use="场景X")])
    assert "场景X" in text


def test_catalog_excludes_disable_model_invocation() -> None:
    text = build_catalog([_spec("a"), _spec("secret", disable_model_invocation=True)])
    assert "a:" in text
    assert "secret" not in text


def test_catalog_empty() -> None:
    assert build_catalog([]) == ""
