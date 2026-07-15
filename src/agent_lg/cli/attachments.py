"""CLI `@<path>` 附件解析：从输入行提取本地图/PDF 路径 → blob → FilePart。

纯文字输入（无 @token）零影响。设计见 spec §2.3。
"""
from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import store_blob
from agent_lg.transcript import FilePart

# 大小上限（align Anthropic）：图 ≤10MB、PDF ≤32MB（spec §4）。
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PDF_BYTES = 32 * 1024 * 1024
SUPPORTED_MIMES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"}
)
_AT_TOKEN = re.compile(r"@(\S+)")


def validate_media(mime: str, size: int) -> None:
    """校验 mime 在白名单 + size 不超上限。不合规抛 MediaUnsupportedError / MediaError。

    CLI 与 web 上传共用，保证大小上限单点不漂移。
    """
    if mime not in SUPPORTED_MIMES:
        raise MediaUnsupportedError(f"不支持的附件类型: {mime}")
    cap = MAX_PDF_BYTES if mime == "application/pdf" else MAX_IMAGE_BYTES
    if size > cap:
        raise MediaError(f"附件过大({size} 字节 > {cap})")


def _mime_for(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def parse_attachments(line: str, archive_dir: Path) -> tuple[str, list[FilePart]]:
    """从 line 提取 @<path> token，仅当路径指向真实存在的文件时才当附件。

    @后不是真实文件 → 当普通文字保留（不抛错），因 @ 在自然语言/代码里常见。
    真实文件但类型不支持 / 超大 → 抛 MediaUnsupportedError / MediaError
    （用户明显想传该文件，应给明确反馈）。
    返回 (剥掉已识别附件 token 的文本, FilePart 列表)。
    """
    parts: list[FilePart] = []

    def _sub(match: re.Match[str]) -> str:
        raw = match.group(1)
        path = Path(raw).expanduser()
        if not path.is_file():
            return match.group(0)  # 不是真实文件 → 原样保留（含 @）
        mime = _mime_for(path)
        data = path.read_bytes()
        validate_media(mime, len(data))  # 真实文件不合规才抛
        ref = store_blob(archive_dir, data, mime)
        parts.append(FilePart(mime=mime, ref=ref, filename=path.name))
        return ""  # 已识别为附件 → 从文字剥掉

    cleaned = _AT_TOKEN.sub(_sub, line).strip()
    return cleaned, parts
