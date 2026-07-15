"""CLI `@<path>` 附件解析：从输入行提取本地图/PDF 路径 → blob → FilePart。

纯文字输入（无 @token）零影响。设计见 spec §2.3。

支持三种 @路径写法：
1. 引号包裹：@"path with space.png" 或 @'path with space.png'
2. 裸路径带空格（贪婪回退）：@截屏 2026.png 看看内容 → 从右逐词砍找最长真实文件前缀
3. 无空格裸路径：@a.png → 是情况 2 的退化，向后兼容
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

# 引号包裹：@"..." 或 @'...'
_QUOTED = re.compile(r'@(["\'])(.+?)\1')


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


def _attach(path: Path, archive_dir: Path, parts: list[FilePart]) -> None:
    """校验 + 存 blob + 追加 FilePart。真实文件不合规才抛。"""
    mime = _mime_for(path)
    data = path.read_bytes()
    validate_media(mime, len(data))
    ref = store_blob(archive_dir, data, mime)
    parts.append(FilePart(mime=mime, ref=ref, filename=path.name))


def _resolve_bare_path(
    candidate: str, archive_dir: Path, parts: list[FilePart]
) -> tuple[bool, str]:
    """candidate 是 @ 后到行尾/下个 @ 的整段（可能含空格+尾随文字）。

    从右往左按空白逐词砍，找最长的真实文件前缀。
    命中：存 blob + append FilePart，返回 (True, 剩余尾随文字)；
    没命中：返回 (False, "")  —— 调用方保留原样。
    """
    tokens = candidate.split()
    if not tokens:
        return False, ""
    # 从全部 token 往右砍：试 tokens[:n] 拼回（用单空格）是否真实文件
    for n in range(len(tokens), 0, -1):
        maybe = " ".join(tokens[:n])
        p = Path(maybe).expanduser()
        if p.is_file():
            _attach(p, archive_dir, parts)
            trailing = " ".join(tokens[n:])
            return True, trailing
    return False, ""


def parse_attachments(line: str, archive_dir: Path) -> tuple[str, list[FilePart]]:
    """从 line 提取 @<path> token，仅当路径指向真实存在的文件时才当附件。

    @后不是真实文件 → 当普通文字保留（不抛错），因 @ 在自然语言/代码里常见。
    真实文件但类型不支持 / 超大 → 抛 MediaUnsupportedError / MediaError
    （用户明显想传该文件，应给明确反馈）。
    返回 (剥掉已识别附件 token 的文本, FilePart 列表)。
    """
    parts: list[FilePart] = []
    out_chars: list[str] = []
    i = 0

    while i < len(line):
        if line[i] != "@":
            out_chars.append(line[i])
            i += 1
            continue

        # 尝试引号包裹：@"..." 或 @'...'
        m = _QUOTED.match(line, i)
        if m:
            raw_path = m.group(2)
            p = Path(raw_path).expanduser()
            if p.is_file():
                _attach(p, archive_dir, parts)
                i = m.end()
                # 吃掉紧跟的一个空格（分隔符），避免尾随文字前多一空格
                if i < len(line) and line[i] == " ":
                    i += 1
            else:
                # 引号包裹但路径不存在 → 保留原样
                out_chars.append(line[i])
                i += 1
            continue

        # 裸路径：取 @ 之后到行尾或下一个 @ 的段
        at_start = i
        i += 1  # 跳过 @
        # 找下一个 @ 的位置（只看 @ 字符，不用正则）
        next_at = line.find("@", i)
        if next_at == -1:
            segment = line[i:]
            segment_end = len(line)
        else:
            segment = line[i:next_at]
            segment_end = next_at

        segment_stripped = segment.strip()
        if not segment_stripped:
            # @ 后没有内容，原样保留
            out_chars.append("@")
            # i 已经是 next_at 或 len(line)，继续从 segment_end 开始
            # 但 segment 是空的，所以 i 不变继续处理 next_at
            i = segment_end
            continue

        matched, trailing = _resolve_bare_path(segment_stripped, archive_dir, parts)
        if matched:
            # 附件识别成功：trailing 是剩余文字，需要补回输出
            # 注意：segment 前可能有前导空格（来自 @ 前的空格已在 out_chars）
            # 这里只补 trailing（剩余文字）
            if trailing:
                out_chars.append(trailing)
            i = segment_end
        else:
            # 没识别成附件 → 原样保留 "@" + segment
            out_chars.append("@")
            out_chars.append(segment)
            i = segment_end

    cleaned = "".join(out_chars).strip()
    return cleaned, parts
