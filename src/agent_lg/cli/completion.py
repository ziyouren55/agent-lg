"""CLI 输入补全：/ 命令 + @ 文件路径。

@ 补全候选仅图/PDF(对齐 attachments.SUPPORTED_MIMES)。
# 已知缺口: 文本文件(.py/.md 等)引用未实现 —— attachments.py 当前只解析
# 图/PDF 为多模态附件,文本文件 @ 引用需扩展消息链路,见
# mydocs/specs/2026-07-20-cli-appearance-design.md §0 非目标。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document

from agent_lg.cli.attachments import SUPPORTED_MIMES
from agent_lg.cli import slash
from agent_lg.tools.grep import _NOISE_DIRS

# 从 SUPPORTED_MIMES 反推允许扩展名(与 attachments 对齐;新增支持类型时同步)。
_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",  # .jpeg 一并纳入(见下)
    "image/gif": ".gif",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
}
_ALLOWED_EXTS = {_MIME_TO_EXT[m] for m in SUPPORTED_MIMES if m in _MIME_TO_EXT} | {".jpeg"}


def iter_attachment_files(root: Path, limit: int = 500) -> list[str]:
    """枚举 root 下可作附件的文件相对路径(仅图/PDF 扩展名)。

    跳 dot 目录/文件 + tools.grep._NOISE_DIRS 噪声目录。posix 风格分隔。
    limit 截断防大仓卡顿(补全是辅助,不保证全量)。
    """
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # 原地过滤: 阻止 os.walk 下降到 dot / 噪声目录
        dirnames[:] = [
            d for d in dirnames if not d.startswith(".") and d not in _NOISE_DIRS
        ]
        for fn in filenames:
            if fn.startswith("."):
                continue
            if Path(fn).suffix.lower() not in _ALLOWED_EXTS:
                continue
            rel = Path(dirpath, fn).relative_to(root).as_posix()
            out.append(rel)
            if len(out) >= limit:
                return out
    return out


class ReplCompleter(Completer):
    """/ 命令 + @ 文件路径补全。root 注入以便测试。"""

    def __init__(self, root: Path, file_limit: int = 500) -> None:
        self._root = root
        self._file_limit = file_limit

    def get_completions(
        self, document: Document, complete_event: object
    ) -> Iterator[Completion]:
        try:
            text = document.text_before_cursor
            stripped = text.lstrip()
            # slash: 整行(去左空白)以 / 开头,且仍在首 token 内(无空格)
            if stripped.startswith("/") and " " not in stripped:
                prefix = stripped[1:]  # / 之后
                for name in slash.command_names():
                    if name.startswith(prefix):
                        yield Completion(
                            name,
                            start_position=-len(prefix),
                            display=name,
                            display_meta=slash.help_for(name),
                        )
                return
            # @: 光标前最近的 @token(到空格中断)
            at = text.rfind("@")
            if at != -1:
                token = text[at + 1:]
                if " " not in token:  # token 未被空格中断
                    q = token.lower()
                    for rel in iter_attachment_files(self._root, self._file_limit):
                        if q in rel.lower():
                            yield Completion(
                                rel,
                                start_position=-len(token),
                                display=rel,
                            )
        except Exception:  # noqa: BLE001 补全失败不应影响输入
            return
