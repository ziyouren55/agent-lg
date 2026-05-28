"""文件系统类工具。目前提供：read_file / write_file / glob_search。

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


@tool
def write_file(path: str, content: str) -> str:
    """写入文本文件。已存在则覆盖；父目录不存在则自动创建。

    Args:
        path: 目标文件路径，相对路径基于当前工作目录解析。
              路径必须落在工作目录之内，不能用 ../ 跳出。
        content: 要写入的文本内容（UTF-8）。上限 200KB。
    """
    p = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if not p.is_relative_to(cwd):
        raise ToolError(f"path {path!r} escapes working directory")
    n = len(content.encode("utf-8"))
    if n > _MAX_BYTES:
        raise ToolError(f"content too large: {n} bytes, max {_MAX_BYTES}")
    if p.exists() and p.is_dir():
        raise ToolError(f"target is a directory: {path}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {n} bytes to {path}"
