"""工具内容 matcher：框架不懂命令/路径语义，交给工具自解释（spec §3.2）。

MVP 只做 glob→regex 工具 + 空 match（无内置内容规则）。真正的 pattern 规则
由 session always（写具体命令 pattern）在 Task 4/6 注入 ruleset，走 evaluate
的工具名 allow 分支——matcher 这里 MVP 返 None 交给默认档即可。
保留 match() 接口是为未来内容级规则（如配置文件里的 `run_shell(git *)`）铺路。
"""
from __future__ import annotations
import re
from typing import Literal


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """glob → 锚定正则。`*`→`.*`；`\\*` 转义为字面量星号。"""
    out: list[str] = ["^"]
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern) and pattern[i + 1] == "*":
            out.append(re.escape("*"))
            i += 2
            continue
        if c == "*":
            out.append(".*")
        else:
            out.append(re.escape(c))
        i += 1
    out.append("$")
    return re.compile("".join(out))


def match(
    tool_name: str, args: dict
) -> tuple[Literal["allow", "ask", "deny"], str] | None:
    """MVP：无内置内容级规则 → 返 None（交默认档）。接口为未来配置规则铺路。"""
    return None
