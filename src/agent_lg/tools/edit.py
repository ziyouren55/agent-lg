"""局部编辑工具：edit_file / multi_edit（multi_edit 在 Task 2 追加）。

设计原则（见 mydocs/specs/2026-07-19-code-editing-search-tools-design.md）：
- old/new 字符串替换，严格字面匹配（含空白/缩进，不归一化）
- 命中 0 次 / 多次未放行 → 报错让 LLM 加上下文，绝不静默改错地方
- 路径必须落在 cwd 之内；utf-8 文本；写回字节上限 200KB
- 失败抛 ToolError，由 ToolNode 包成 ToolMessage
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool

from agent_lg.errors import ToolError

_MAX_BYTES = 200_000


def _resolve_in_cwd(path: str) -> Path:
    """resolve 路径并校验落在 cwd 内。逃逸抛 ToolError。"""
    p = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if not p.is_relative_to(cwd):
        raise ToolError(f"path {path!r} escapes working directory")
    return p


def _read_text_file(p: Path, path: str) -> str:
    """读文件校验（存在/普通文件/utf-8）。失败抛 ToolError。"""
    if not p.exists():
        raise ToolError(f"file not found: {path}")
    if not p.is_file():
        raise ToolError(f"not a regular file: {path}")
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file is not utf-8 text: {path}") from exc


def _apply_edit(
    text: str, old_string: str, new_string: str, replace_all: bool
) -> tuple[str, int]:
    """在 text 上做字面替换，返回 (新文本, 替换数)。

    命中 0 次 / 多次未放行 → raise ValueError（调用方转 ToolError，
    multi_edit 用序号包装）。纯函数，不碰文件系统。
    """
    if old_string == new_string:
        raise ValueError("old_string and new_string are identical")
    count = text.count(old_string)
    if count == 0:
        raise ValueError("old_string not found")
    if count > 1 and not replace_all:
        raise ValueError(
            f"old_string matches {count} places; add surrounding context "
            "to make it unique, or pass replace_all=true"
        )
    if replace_all:
        return text.replace(old_string, new_string), count
    return text.replace(old_string, new_string, 1), 1


@tool
def edit_file(
    path: str, old_string: str, new_string: str, replace_all: bool = False
) -> str:
    """对文本文件做局部字符串替换（不重写整个文件）。

    Args:
        path: 文件路径，相对 cwd 解析，不能用 ../ 跳出工作目录。
        old_string: 要替换的原文，**必须与文件里的内容逐字一致**（含空白/缩进）。
              默认要求它在全文唯一出现——不唯一时报错，请多带几行上下文让它唯一。
        new_string: 替换成的新内容。不能与 old_string 完全相同。
        replace_all: True 时替换所有出现处（默认 False，只在唯一命中时替换）。

    Returns:
        "edited <path>: replaced N occurrence(s)"

    失败情形（均抛错，读错误消息后调整）：old_string 未找到 / 命中多处但
    未 replace_all / old==new / 文件非 utf-8 / 路径逃逸 cwd / 写回超 200KB。
    """
    p = _resolve_in_cwd(path)
    text = _read_text_file(p, path)
    try:
        new_text, n = _apply_edit(text, old_string, new_string, replace_all)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    nbytes = len(new_text.encode("utf-8"))
    if nbytes > _MAX_BYTES:
        raise ToolError(f"result too large: {nbytes} bytes, max {_MAX_BYTES}")
    p.write_text(new_text, encoding="utf-8")
    return f"edited {path}: replaced {n} occurrence(s)"


@tool
def multi_edit(path: str, edits: list[dict]) -> str:
    """对同一文件顺序应用多处字符串替换，原子性（全成或全不写盘）。

    Args:
        path: 文件路径，相对 cwd 解析，不能用 ../ 跳出。
        edits: 编辑列表，每项 {"old_string": str, "new_string": str,
              "replace_all": bool（可选，默认 False）}。按顺序应用——第 i 处
              在前 i-1 处已应用后的文本上匹配。任一处匹配失败则整个文件不写盘。

    Returns:
        "multi-edited <path>: applied M edits, replaced N total occurrence(s)"

    失败情形（均抛错，文件保持不变）：edits 为空 / 某项缺 old_string 或
    new_string / 某项 old==new / 某项未找到或多处命中未 replace_all /
    最终结果超 200KB / 路径逃逸 cwd / 文件非 utf-8。
    """
    if not edits:
        raise ToolError("edits must not be empty")
    p = _resolve_in_cwd(path)
    text = _read_text_file(p, path)

    total = 0
    for i, e in enumerate(edits, start=1):
        try:
            old = e["old_string"]
            new = e["new_string"]
        except (KeyError, TypeError) as exc:
            raise ToolError(
                f"edit #{i} malformed: each edit needs old_string and new_string"
            ) from exc
        replace_all = bool(e.get("replace_all", False))
        try:
            text, n = _apply_edit(text, old, new, replace_all)
        except ValueError as exc:
            raise ToolError(f"edit #{i} failed: {exc}") from exc
        total += n

    nbytes = len(text.encode("utf-8"))
    if nbytes > _MAX_BYTES:
        raise ToolError(f"result too large: {nbytes} bytes, max {_MAX_BYTES}")
    p.write_text(text, encoding="utf-8")  # 仅在全部 edits 成功后写一次盘（原子）
    return f"multi-edited {path}: applied {len(edits)} edits, replaced {total} total occurrence(s)"
