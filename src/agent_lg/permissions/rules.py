"""决策规则与 evaluate 纯函数。

evaluate 短路顺序（对齐 cc hasPermissionsToUseToolInner，fail-safe）：
1. safety_fn 命中 → ask（不可绕过）
2. 工具名级 deny → deny
3. 工具名级 ask → ask
4. matcher_fn 命中 → 其判定
5. 工具名级 allow（含 session always）→ allow
6. 默认档 → allow/ask
7. 兜底 passthrough → ask
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Literal
from agent_lg.permissions.models import Decision

# 只读放行 / 写与执行要问（spec §3.5）
_DEFAULT_ALLOW = frozenset(
    {
        "read_file",
        "glob_search",
        "grep_search",
        "ls",
        "doc_search",
        "web_search",
        "task_write",
        "spawn_subagent",
    }
)
_DEFAULT_ASK = frozenset({"write_file", "edit_file", "multi_edit", "run_shell"})

SafetyFn = Callable[[str, dict], str | None]
MatcherFn = Callable[[str, dict], "tuple[Literal['allow','ask','deny'], str] | None"]


@dataclass(frozen=True)
class Rule:
    tool_name: str
    content: str | None
    behavior: Literal["allow", "ask", "deny"]


class Ruleset:
    def __init__(self, rules: list[Rule] | None = None) -> None:
        self._rules: list[Rule] = list(rules or [])

    def add(self, rule: Rule) -> None:
        self._rules.append(rule)

    def by_tool(self, tool_name: str, behavior: str) -> bool:
        return any(
            r.tool_name == tool_name and r.behavior == behavior for r in self._rules
        )


def evaluate(
    tool_name: str,
    args: dict,
    ruleset: Ruleset,
    *,
    safety_fn: SafetyFn,
    matcher_fn: MatcherFn,
) -> tuple[Decision, str]:
    # 1. safety（不可绕过，最高优先）
    hit = safety_fn(tool_name, args)
    if hit is not None:
        return "ask", f"safety: {hit}"
    # 2. 工具名级 deny
    if ruleset.by_tool(tool_name, "deny"):
        return "deny", "rule: deny"
    # 3. 工具名级 ask
    if ruleset.by_tool(tool_name, "ask"):
        return "ask", "rule: ask"
    # 4. matcher
    m = matcher_fn(tool_name, args)
    if m is not None:
        behavior, why = m
        return behavior, f"matcher: {why}"
    # 5. 工具名级 allow（含 session always）
    if ruleset.by_tool(tool_name, "allow"):
        return "allow", "session_always"
    # 6. 默认档
    if tool_name in _DEFAULT_ALLOW:
        return "allow", "default"
    if tool_name in _DEFAULT_ASK:
        return "ask", "default"
    # 7. passthrough → ask
    return "ask", "passthrough"
