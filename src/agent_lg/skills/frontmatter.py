"""SKILL.md 极简 frontmatter 解析(手写,不引 pyyaml)。

frontmatter 是 --- 之间几行平铺 key: value。支持:
- str 字段: name / description / when_to_use
- bool 字段: disable-model-invocation / user-invocable (true/false 大小写不敏感)
- list 字段: allowed-tools (逗号分隔)
未知 key 忽略。复杂 YAML(嵌套/多行/引号转义)不支持——真需要再引 pyyaml。

name/description 缺失或 body 空 → 返回 None(该 skill 无效,由 loader warn 跳过)。
"""

from __future__ import annotations

import logging
from pathlib import Path

from agent_lg.skills.spec import SkillSpec

_logger = logging.getLogger(__name__)


def parse_skill_md(text: str, *, base_dir: Path, source: str) -> SkillSpec | None:
    """解析 SKILL.md 全文 → SkillSpec。无效返 None。"""
    fields, body = _split_frontmatter(text)
    name = fields.get("name")
    description = fields.get("description")
    if not name or not description:
        return None
    if not body.strip():
        return None

    allowed_raw = fields.get("allowed-tools")
    allowed_tools: tuple[str, ...] | None = None
    if allowed_raw:
        allowed_tools = tuple(
            t.strip() for t in allowed_raw.split(",") if t.strip()
        ) or None

    try:
        return SkillSpec(
            name=name,
            description=description,
            body=body,
            base_dir=base_dir,
            when_to_use=fields.get("when_to_use") or None,
            allowed_tools=allowed_tools,
            disable_model_invocation=_as_bool(fields.get("disable-model-invocation")),
            user_invocable=_as_bool(fields.get("user-invocable"), default=True),
            source=source,
        )
    except ValueError as exc:
        # name 非法等 → 无效跳过
        _logger.warning("skill %r invalid: %s", name, exc)
        return None


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """返回 (frontmatter dict, body)。无 frontmatter → ({}, 全文)。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    # 找第二个 ---
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    body = "\n".join(lines[end + 1:])
    return fields, body


def _as_bool(raw: str | None, *, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() == "true"
