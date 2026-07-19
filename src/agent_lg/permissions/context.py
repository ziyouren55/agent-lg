"""wrap 层的权限上下文：session_ruleset + interactive 经 ContextVar 传。

类比 runtime.cancellation.current_token —— 装配层 set，wrap._runner get。
未 set 时安全默认（新空 Ruleset + interactive=False），oneshot/无上下文时自动降级
不挂起（interactive=False → gate 直接 allow）。

set_permission_context 由：
  - REPL 装配层调用（interactive=True）
  - oneshot 装配层调用（interactive=False，显式降级）
  - 集成测试直接调用

设计见 mydocs/specs/2026-07-19-tool-permission-design.md §4.3。
"""
from __future__ import annotations

from contextvars import ContextVar

from agent_lg.permissions.rules import Ruleset

_ruleset: ContextVar[Ruleset | None] = ContextVar("_perm_ruleset", default=None)
_interactive: ContextVar[bool] = ContextVar("_perm_interactive", default=False)


def set_permission_context(
    *,
    interactive: bool,
    ruleset: Ruleset | None = None,
) -> None:
    """装配层统一入口：设置当前异步上下文的权限上下文。

    Args:
        interactive: True = REPL 模式（审批挂起等人），False = oneshot/web（降级 allow）。
        ruleset: 本会话共享的规则集；None 则新建空 Ruleset。
    """
    _interactive.set(interactive)
    _ruleset.set(ruleset if ruleset is not None else Ruleset([]))


def current_ruleset() -> Ruleset:
    """返回当前 ContextVar 里的 Ruleset；未 set 过则惰性创建空 Ruleset 并存入。"""
    rs = _ruleset.get()
    if rs is None:
        rs = Ruleset([])
        _ruleset.set(rs)
    return rs


def is_interactive() -> bool:
    """返回当前上下文是否为交互模式。未 set 过默认 False（安全降级）。"""
    return _interactive.get()
