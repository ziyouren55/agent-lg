"""内容检索工具 grep_search：rg 优先 + 纯 Python 回退。

设计原则（见 mydocs/specs/2026-07-19-code-editing-search-tools-design.md）：
- rg 检测跑 --version 确认是真 ripgrep 二进制（防 shell alias/函数劫持）
- 检测失败回退 os.walk + re，两层都锁 cwd、跳 dotfile 目录、结果上限截断
- 只读工具，结构化输出 "相对路径:行号:内容"
- 失败抛 ToolError
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from langchain_core.tools import tool

from agent_lg.errors import ToolError

_MAX_RESULTS_DEFAULT = 100
_MAX_RESULTS_HARD = 1000
_LINE_MAX_CHARS = 200


def _detect_rg() -> str | None:
    """返回真 ripgrep 二进制路径，或 None（不可用/被劫持）。

    which 拿到路径后跑 --version 确认输出含 "ripgrep"——用户 shell 里 rg 可能
    是 alias/函数（如 Claude Code 注入的 wrapper），which 可能返回非真二进制。
    """
    path = shutil.which("rg")
    if not path:
        return None
    try:
        r = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode == 0 and "ripgrep" in r.stdout.lower():
        return path
    return None


def _resolve_root(path: str) -> Path:
    p = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if not p.is_relative_to(cwd):
        raise ToolError(f"path {path!r} escapes working directory")
    if not p.exists():
        raise ToolError(f"path not found: {path}")
    return p


def _grep_python(
    pattern: re.Pattern[str], root: Path, glob: str | None, max_results: int
) -> tuple[list[str], bool]:
    """os.walk + re 回退。返回 (匹配行列表, 是否截断)。行格式 rel:lineno:content。

    跳过 . 开头的目录段（.git/.venv 等噪声）；只读 utf-8 文本，解码失败/二进制跳过。
    """
    cwd = Path.cwd().resolve()
    results: list[str] = []
    walk_root = root if root.is_dir() else root.parent
    for dirpath, dirnames, filenames in os.walk(walk_root):
        # 原地过滤 dot 目录（阻止 os.walk 下降）
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if fn.startswith("."):
                continue
            fpath = Path(dirpath) / fn
            if glob is not None and not fpath.match(glob):
                continue
            try:
                content = fpath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # 二进制 / 无法读 → 跳过
            rel = fpath.relative_to(cwd).as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    snippet = line[:_LINE_MAX_CHARS]
                    results.append(f"{rel}:{lineno}:{snippet}")
                    if len(results) >= max_results:
                        return results, True
    return results, False


def _grep_rg(
    rg_path: str, pattern: str, root: Path, glob: str | None, max_results: int
) -> tuple[list[str], bool]:
    """调 rg 二进制。返回 (匹配行列表, 是否截断)。行格式 rel:lineno:content。"""
    cwd = Path.cwd().resolve()
    cmd = [
        rg_path,
        "--line-number",
        "--no-heading",
        "--color=never",
        "--max-count",
        str(max_results + 1),
        pattern,
        str(root),
    ]
    if glob is not None:
        cmd[-2:-2] = ["--glob", glob]  # 插在 pattern 前
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    # rg exit 1 = 无匹配（正常）；exit >1 = 错误
    if r.returncode > 1:
        raise ToolError(f"ripgrep failed: {r.stderr.strip()[:200]}")
    results: list[str] = []
    for raw in r.stdout.splitlines():
        # rg 输出 abs_or_rel_path:lineno:content —— 统一相对 cwd
        parts = raw.split(":", 2)
        if len(parts) < 3:
            continue
        fpath, lineno, content = parts
        try:
            rel = Path(fpath).resolve().relative_to(cwd).as_posix()
        except ValueError:
            rel = fpath
        results.append(f"{rel}:{lineno}:{content[:_LINE_MAX_CHARS]}")
        if len(results) >= max_results:
            return results, True
    return results, False


@tool
def grep_search(
    pattern: str,
    path: str = ".",
    glob: str | None = None,
    max_results: int = _MAX_RESULTS_DEFAULT,
) -> str:
    """按正则在文件内容里搜索，返回匹配行（结构化 路径:行号:内容）。

    优先用 ripgrep（若装了），否则纯 Python 遍历。自动跳过 . 开头的目录
    （.git/.venv 等）和二进制文件。

    Args:
        pattern: 正则表达式（Python re 语法）。非法正则会报错。
        path: 搜索根目录/文件，相对 cwd 解析，不能用 ../ 跳出。默认当前目录。
        glob: 可选文件名过滤（如 "*.py"），只搜匹配的文件。
        max_results: 返回匹配行上限，默认 100，硬上限 1000。

    Returns:
        换行连接的 "相对路径:行号:该行内容"（内容单行截断到 200 字符）；
        无命中返回 "no matches"；超上限截断并附提示。
    """
    if not (1 <= max_results <= _MAX_RESULTS_HARD):
        raise ToolError(
            f"max_results must be in [1, {_MAX_RESULTS_HARD}], got {max_results}"
        )
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid regex {pattern!r}: {exc}") from exc

    root = _resolve_root(path)
    rg_path = _detect_rg()
    if rg_path is not None:
        results, truncated = _grep_rg(rg_path, pattern, root, glob, max_results)
    else:
        results, truncated = _grep_python(compiled, root, glob, max_results)

    if not results:
        return "no matches"
    if truncated:
        results.append(
            f"... [truncated at {max_results} matches, narrow pattern or path]"
        )
    return "\n".join(results)
