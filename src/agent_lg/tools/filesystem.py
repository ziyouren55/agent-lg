"""文件系统类工具。当前只一个：read_file。

设计原则：
- 路径必须落在当前工作目录之内（Path.cwd()），用 ../ 跳出会被拒
- 200KB 上限避免把整个二进制塞进 prompt
- UTF-8 文本，二进制直接拒
- 所有失败抛 ToolError，由 ToolNode 包成 ToolMessage
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool

from agent_lg.errors import ToolError

_MAX_BYTES = 200_000


@tool
def read_file(path: str) -> str:
    """读取文本文件并返回内容。

    Args:
        path: 文件路径，相对路径会基于当前工作目录解析。
              路径必须落在工作目录之内，不能用 ../ 跳出。
    """
    p = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if not p.is_relative_to(cwd):
        raise ToolError(f"path {path!r} escapes working directory")
    if not p.exists():
        raise ToolError(f"file not found: {path}")
    if not p.is_file():
        raise ToolError(f"not a regular file: {path}")
    size = p.stat().st_size
    if size > _MAX_BYTES:
        raise ToolError(
            f"file too large: {path} ({size} bytes, max {_MAX_BYTES})"
        )
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file is not utf-8 text: {path}") from exc
