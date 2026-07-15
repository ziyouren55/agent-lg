"""read_media_file 工具:让 agent 读本地图片/PDF,使其对模型可见。

不同于 read_file(纯文本、40KB 行读):整文件读进 blob,绕开文本上限
(图不能分页)。大小由 validate_media 管(图 ≤10MB / PDF ≤32MB)。
返回 (摘要文字, [FilePart]),FilePart 携带 blob ref,投影层据此送进视觉通路。
设计见 mydocs/specs/2026-07-15-multimodal-tool-result-design.md §2.2。
"""
from __future__ import annotations

import mimetypes
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from agent_lg.cli.attachments import validate_media
from agent_lg.errors import ToolError
from agent_lg.media.blob import store_blob
from agent_lg.transcript.parts import FilePart


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def make_read_media_tool(archive_dir: Path) -> BaseTool:
    """工厂:装配阶段注入 archive_dir(闭包捕获),返回 read_media_file 工具。

    archive_dir 必须与输入方向 store_blob 用的同一个 resolve_archive_dir(settings),
    否则重开会话时 blob 找不到。装配层(assembly)统一保证。
    """

    @tool(response_format="content_and_artifact")
    def read_media_file(path: str) -> tuple[str, list[FilePart]]:
        """读取本地图片或 PDF 文件,使其内容对你(模型)可见。

        用于"查看某张截图/图片/PDF 的实际内容"——不同于 read_file(只读文本)。
        支持 png/jpeg/gif/webp/pdf。图片经视觉理解,PDF 经原生文档理解。

        Args:
            path: 文件路径,相对路径基于当前工作目录解析,不能用 ../ 跳出。
        """
        p = Path(path).resolve()
        cwd = Path.cwd().resolve()
        if not p.is_relative_to(cwd):
            raise ToolError(f"path {path!r} escapes working directory")
        if not p.is_file():
            raise ToolError(f"file not found or not a regular file: {path}")

        mime = _guess_mime(p)
        data = p.read_bytes()
        validate_media(mime, len(data))  # 白名单 + 大小上限(可抛 MediaUnsupportedError/MediaError)
        ref = store_blob(archive_dir, data, mime)
        part = FilePart(mime=mime, ref=ref, filename=p.name)
        summary = (
            f"已加载媒体文件 {p.name}({mime}, {len(data)} 字节),内容已送入视觉通路。"
        )
        return summary, [part]

    return read_media_file
