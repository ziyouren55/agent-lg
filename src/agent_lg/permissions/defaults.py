"""内置默认档 + 不可绕过的 safety_check 敏感表。

is_sensitive 命中即强制 ask（evaluate 第 1 步），即使 session always 过。
MVP 命中 → ask（不 deny，给用户"我确实要"的余地）。
"""

from __future__ import annotations

# shell 命令敏感子串（大小写不敏感匹配）
_SHELL_SENSITIVE = (
    "rm -rf",
    "rm -fr",
    "sudo ",
    ":(){",
    "mkfs",
    "dd if=",
    "> /dev/sd",
)
# 写路径敏感前缀/片段
_PATH_SENSITIVE = (
    ".git/",
    ".claude/",
    ".ssh/",
    ".bashrc",
    ".zshrc",
    ".profile",
)
# 所有写文件工具（需要敏感路径检查的）
_WRITE_TOOLS = frozenset({"write_file", "edit_file", "multi_edit"})


def is_sensitive(tool_name: str, args: dict) -> str | None:
    if tool_name == "run_shell":
        cmd = str(args.get("command", "")).lower()
        for sig in _SHELL_SENSITIVE:
            if sig in cmd:
                return f"命中敏感命令 {sig.strip()!r}"
    if tool_name in _WRITE_TOOLS:
        path = str(args.get("path", ""))
        for sig in _PATH_SENSITIVE:
            if sig in path:
                return f"写敏感路径 {sig!r}"
    return None
