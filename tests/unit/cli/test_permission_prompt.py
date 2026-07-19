"""test_permission_prompt.py — decode_choice 纯函数单测。

prompt_and_resolve 读真实键盘，无法在单测里真跑——走手测清单。
（红线2/3：不 syscall 抄近路，键盘交互进手测，不在单测 mock 键盘假验证）
"""
from __future__ import annotations

from agent_lg.cli.permission_prompt import decode_choice


def test_decode_choice_once() -> None:
    reply = decode_choice("1")
    assert reply.decision == "allow" and reply.scope == "once"


def test_decode_choice_session() -> None:
    reply = decode_choice("2")
    assert reply.decision == "allow" and reply.scope == "session"


def test_decode_choice_deny() -> None:
    reply = decode_choice("3")
    assert reply.decision == "deny"


def test_decode_choice_invalid_defaults_deny() -> None:
    # 非法输入安全默认 deny（fail-safe）
    reply = decode_choice("x")
    assert reply.decision == "deny"
