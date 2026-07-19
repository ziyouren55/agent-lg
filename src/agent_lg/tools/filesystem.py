"""文件系统类工具。目前提供：read_file / write_file / glob_search。

设计原则：
- 路径必须落在当前工作目录之内（Path.cwd()），用 ../ 跳出会被拒
- read_file 支持 offset/limit 行级分页，单次返回字节上限 40KB（截断 + 续读提示）
- UTF-8 文本，二进制直接拒
- 所有失败抛 ToolError，由 ToolNode 包成 ToolMessage
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool

from agent_lg.errors import ToolError

_MAX_BYTES = 200_000  # write_file 仍用这个
_MAX_READ_BYTES = 40_000  # read_file 单次返回字节硬上限
_MAX_READ_LINES_DEFAULT = 1000  # read_file 默认 limit
_MAX_GLOB_RESULTS_DEFAULT = 100  # glob_search 默认 max_results
_MAX_GLOB_RESULTS_HARD = 1000  # glob_search 允许传入的硬上限
_MAX_LS_ENTRIES_DEFAULT = 200
_MAX_LS_ENTRIES_HARD = 1000


@tool
def read_file(
    path: str,
    offset: int = 0,
    limit: int = _MAX_READ_LINES_DEFAULT,
) -> str:
    """读取文本文件, 按行分页。

    Args:
        path: 文件路径, 相对路径基于当前工作目录解析。
              路径必须落在工作目录之内, 不能用 ../ 跳出。
        offset: 0-based 起始行号, 默认 0 (从首行开始)。
        limit: 返回行数上限, 默认 1000。

    Returns:
        - 正常: 拼接的行内容
        - 字节超 40KB: 截到上限并尾追 "[truncated at N bytes...]" 提示
        - 末尾未读完: 尾追 "[showing lines A-B of N total. Pass offset=B to continue]"
        - offset 越界: 返回 "file has only N lines" 提示

    无 size 硬上限——大文件改成截断 + 续读提示, 由 LLM 自主分页。
    """
    if offset < 0:
        raise ToolError(f"offset must be >= 0, got {offset}")
    if limit <= 0:
        raise ToolError(f"limit must be > 0, got {limit}")

    p = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if not p.is_relative_to(cwd):
        raise ToolError(f"path {path!r} escapes working directory")
    if not p.exists():
        raise ToolError(f"file not found: {path}")
    if not p.is_file():
        raise ToolError(f"not a regular file: {path}")

    collected: list[str] = []
    bytes_used = 0
    end_line = offset
    total_lines = 0
    truncated_by_bytes = False

    try:
        with p.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f):
                total_lines = lineno + 1
                if lineno < offset:
                    continue
                if lineno >= offset + limit:
                    # 已读够 limit 行, 但要把 total_lines 数完
                    continue
                line_bytes = len(line.encode("utf-8"))
                if bytes_used + line_bytes > _MAX_READ_BYTES:
                    truncated_by_bytes = True
                    break
                collected.append(line)
                bytes_used += line_bytes
                end_line = lineno + 1
            # 如果是 break 出来的, 还要扫完拿 total_lines
            if truncated_by_bytes:
                for line in f:
                    total_lines += 1
    except UnicodeDecodeError as exc:
        raise ToolError(f"file is not utf-8 text: {path}") from exc

    if not collected and offset >= total_lines:
        return f"file has only {total_lines} lines (offset={offset})"

    body = "".join(collected)
    if truncated_by_bytes:
        if not collected:
            # 当前行单独就超 _MAX_READ_BYTES，续读 offset 不变也读不出来 → 不给 continue 提示
            return (
                f"[line {end_line} too large to read in a single call "
                f"(line size > {_MAX_READ_BYTES} bytes). "
                f"Use a binary-safe tool or split the file.]"
            )
        body += (
            f"\n[truncated at {bytes_used} bytes "
            f"(limit: {_MAX_READ_BYTES} bytes). "
            f"Pass offset={end_line} to continue]"
        )
    elif end_line < total_lines:
        display_end = end_line - 1
        body += (
            f"\n[showing lines {offset}-{display_end} of {total_lines} total. "
            f"Pass offset={end_line} to continue]"
        )
    return body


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


@tool
def glob_search(
    pattern: str,
    max_results: int = _MAX_GLOB_RESULTS_DEFAULT,
) -> str:
    """按 glob pattern 在工作目录下查找文件, 返回相对路径列表。

    支持 *、**、?、[abc] 等 glob 元字符。pattern 默认不命中以 . 开头的
    路径段 (dotfile); 要找 .env 之类需在 pattern 里显式写出 (如 ".env"
    或 "**/.config/*")。

    Args:
        pattern: 相对 cwd 的 glob pattern。不能含 ".." 或以 "/" 开头。
        max_results: 返回条数上限, 默认 100, 硬上限 1000。

    Returns:
        换行连接的相对路径列表 (POSIX 分隔); 空命中返回 "no matches";
        超过 max_results 截断并附"如何加大"提示。
    """
    if not (1 <= max_results <= _MAX_GLOB_RESULTS_HARD):
        raise ToolError(
            f"max_results must be in [1, {_MAX_GLOB_RESULTS_HARD}], got {max_results}"
        )
    if pattern.startswith("/") or ".." in Path(pattern).parts:
        raise ToolError(f"pattern must be cwd-relative, got: {pattern!r}")

    cwd = Path.cwd().resolve()
    # pathlib 的 glob 不区分 dotfile：`*` 会命中 .env，`**` 会下降进 .git/ 这类
    # 目录。本工具契约是默认全段跳过 dot-prefixed 路径段，只有当 pattern 字面里
    # 写出了 dot 段时才放行（见 spec §"工具契约 → glob_search"）。
    allow_dotfiles = any(seg.startswith(".") for seg in Path(pattern).parts)

    results: list[str] = []
    truncated = False
    matches_iter = cwd.glob(pattern)
    for p in matches_iter:
        if not p.is_file():
            continue
        try:
            if not p.resolve().is_relative_to(cwd):
                continue
        except OSError:
            continue
        rel = p.relative_to(cwd)
        if not allow_dotfiles and any(seg.startswith(".") for seg in rel.parts):
            continue
        results.append(rel.as_posix())
        if len(results) >= max_results:
            # peek at iterator to confirm there's actually more to truncate;
            # 命中数恰好等于 max_results 时不该报 truncated
            for extra in matches_iter:
                if not extra.is_file():
                    continue
                try:
                    if not extra.resolve().is_relative_to(cwd):
                        continue
                except OSError:
                    continue
                extra_rel = extra.relative_to(cwd)
                if not allow_dotfiles and any(
                    seg.startswith(".") for seg in extra_rel.parts
                ):
                    continue
                truncated = True
                break
            break

    if not results:
        return "no matches"
    if truncated:
        if max_results >= _MAX_GLOB_RESULTS_HARD:
            hint = (
                f"... [truncated, showing first {max_results} matches. "
                f"Narrow the pattern (already at hard limit "
                f"{_MAX_GLOB_RESULTS_HARD}).]"
            )
        else:
            suggested = min(max_results * 2, _MAX_GLOB_RESULTS_HARD)
            hint = (
                f"... [truncated, showing first {max_results} matches. "
                f"Narrow the pattern or re-run with max_results={suggested} "
                f"(hard limit {_MAX_GLOB_RESULTS_HARD}).]"
            )
        results.append(hint)
    return "\n".join(results)


def _human_size(n: int) -> str:
    """字节数转人类可读（512B / 1.5K / 2.0M / 1.0G）。"""
    if n < 1024:
        return f"{n}B"
    val: float = n
    for unit in ("K", "M", "G"):
        val /= 1024
        if val < 1024:
            return f"{val:.1f}{unit}"
    return f"{val:.1f}T"


@tool
def ls(path: str = ".", max_entries: int = _MAX_LS_ENTRIES_DEFAULT) -> str:
    """列出单层目录内容（不递归），每项标注类型与大小。

    目录排在文件前，各组内字母序。默认跳过 . 开头的隐藏条目。

    Args:
        path: 目录路径，相对 cwd 解析，不能用 ../ 跳出。默认当前目录。
        max_entries: 返回条目上限，默认 200，硬上限 1000。

    Returns:
        换行连接的条目列表（目录带尾 "/"，文件带大小）；空目录返回
        "(empty directory)"；超上限截断并附提示。
    """
    if not (1 <= max_entries <= _MAX_LS_ENTRIES_HARD):
        raise ToolError(
            f"max_entries must be in [1, {_MAX_LS_ENTRIES_HARD}], got {max_entries}"
        )
    p = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if not p.is_relative_to(cwd):
        raise ToolError(f"path {path!r} escapes working directory")
    if not p.exists():
        raise ToolError(f"path not found: {path}")
    if not p.is_dir():
        raise ToolError(f"not a directory: {path}")

    dirs: list[str] = []
    files: list[tuple[str, int]] = []
    for entry in p.iterdir():
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            dirs.append(entry.name)
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            files.append((entry.name, size))

    dirs.sort()
    files.sort(key=lambda x: x[0])
    lines = [f"{d}/" for d in dirs] + [
        f"{name}  {_human_size(sz)}" for name, sz in files
    ]

    if not lines:
        return "(empty directory)"
    truncated = len(lines) > max_entries
    lines = lines[:max_entries]
    if truncated:
        lines.append(
            f"... [truncated at {max_entries} entries, narrow with a subdirectory]"
        )
    return "\n".join(lines)
