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
    """从 line 提取 @<path> token → 读字节（校验大小+类型）→ store_blob → FilePart。

    返回 (去掉 @token 的文本, FilePart 列表)。
    路径不存在 / 读失败 → MediaError；类型不支持 → MediaUnsupportedError；
    超大 → MediaError。调用方兜底展示，不让 REPL 崩。
    """
    parts: list[FilePart] = []
    for match in _AT_TOKEN.finditer(line):
        raw = match.group(1)
        path = Path(raw).expanduser()
        if not path.is_file():
            raise MediaError(f"附件路径不存在: {raw}")
        mime = _mime_for(path)
        data = path.read_bytes()
        validate_media(mime, len(data))
        ref = store_blob(archive_dir, data, mime)
        parts.append(FilePart(mime=mime, ref=ref, filename=path.name))
    cleaned = _AT_TOKEN.sub("", line).strip()
    return cleaned, parts
