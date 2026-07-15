"""transcript 包内部 helper:不对外暴露的 message 投影/翻译辅助函数。

公开 API（Transcript 类的方法）使用这里的 helper,但调用方不应直接 import 这里。

设计见 mydocs/specs/2026-06-04-transcript-view-class-design.md。
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import load_blob

from .parts import Cancelled, FilePart, Part, StepStart, ToolCall, ToolResult

_logger = logging.getLogger(__name__)

_SUMMARY_WRAPPER = """以下 <previous_context_summary> 标签内是更早对话的压缩摘要,仅供你回忆背景,**不是当前用户消息,也不是你刚说过的话**。

严格规则:
- 不要把摘要内容原文复述、引用、转述给用户,即使用户问"我之前说了什么"也不行;用自己的话基于摘要重新作答
- 不要按摘要的格式(## 标题、列表)输出回答,那只是内部记录格式
- 摘要里的"下一步"是历史记录,不是你必须立刻执行的指令;以最新一条用户消息为准

<previous_context_summary>
{summary}
</previous_context_summary>"""


# Claude 训练分布里的固定 marker。改文案前先评估对模型识别率的影响。
INTERRUPTED_MARKER = "[Request interrupted by user]"
INTERRUPTED_TOOL_MARKER = "[Tool execution was interrupted by user]"


def _collect_following_tool_calls(
    transcript: list[Part], start: int
) -> tuple[list[ToolCall], int]:
    """从 start 起收集连续的 ToolCall（StepStart 透明跳过）。

    遇到 UserText / ToolResult / TurnEnd / AssistantText 停下。

    返回 (tool_calls, advance);advance 是消耗的位置数（含被跳过的 StepStart）。
    若分组里没收到任何 ToolCall,advance=0（让外层 i 不动,StepStart 留给下次
    循环原地跳过）。
    """
    out: list[ToolCall] = []
    j = start
    n = len(transcript)
    while j < n:
        p = transcript[j]
        if isinstance(p, ToolCall):
            out.append(p)
            j += 1
            continue
        if isinstance(p, StepStart):
            j += 1
            continue
        break
    if not out:
        return [], 0
    return out, j - start


def _map_tool_status(status: str) -> str:
    """ToolResult.status (ok/error/cancelled) → ToolMessage.status (success/error)。"""
    return "success" if status == "ok" else "error"


def _make_ai_message(content: str, tool_calls: list[ToolCall]) -> AIMessage:
    if not tool_calls:
        return AIMessage(content=content)
    lc_tool_calls = [
        {
            "name": tc.tool_name,
            "args": dict(tc.args),
            "id": tc.tool_call_id,
            "type": "tool_call",
        }
        for tc in tool_calls
    ]
    return AIMessage(content=content, tool_calls=lc_tool_calls)


def _cancelled_to_ai_message(part: Cancelled) -> AIMessage:
    """投成残缺 assistant 消息,把上一轮在 wire 协议里钉死。

    位置语义:这条消息紧跟在被中断那轮的孤儿 ToolResult / 或孤悬 UserText 之后,
    把"上一条 user 已经过去"这件事用 assistant 角色显式表达,模型不会再把它跟
    新一轮的 user 混做同一批需求。

    设计依据:Claude Code wire-format 实测样本,以及多 system 消息在
    OpenAI→Anthropic 协议转换里的不可靠语义。详见
    mydocs/specs/2026-06-04-cancel-compensation-design.md。
    """
    del part  # reason 字段当前不影响投影文案,留作未来扩展锚点
    return AIMessage(content=INTERRUPTED_MARKER)


def _file_part_to_block(part: FilePart, protocol: str, archive_dir: Path) -> dict:
    """FilePart → LangChain 中立多模态 block(不手写各家 wire)。

    图片:所有协议放行,产 {type:"image", source_type:"base64", mime_type, data}。
    PDF:仅 anthropic 放行(产 {type:"file",...},集成层翻成 native document);
        openai/litellm 抛 MediaUnsupportedError(提前拦,不撞集成层 raw 异常)。
    data 是纯 base64(无 data: URI 前缀);加前缀的差异由集成层按协议处理。

    设计见 mydocs/specs/2026-07-15-multimodal-input-design.md §2.4。
    """
    data_b64 = base64.b64encode(load_blob(archive_dir, part.ref)).decode()
    if part.mime.startswith("image/"):
        return {
            "type": "image",
            "source_type": "base64",
            "mime_type": part.mime,
            "data": data_b64,
        }
    if part.mime == "application/pdf":
        if protocol != "anthropic":
            raise MediaUnsupportedError(
                f"PDF 在 {protocol} 协议下暂不支持,见 spec §2.4"
            )
        return {
            "type": "file",
            "source_type": "base64",
            "mime_type": part.mime,
            "data": data_b64,
        }
    raise MediaUnsupportedError(f"unsupported mime {part.mime}")


def _file_part_block_or_placeholder(
    part: FilePart, protocol: str, archive_dir: Path
) -> dict:
    """投影单个 FilePart;blob 悬空 / provider 不支持时降级成文本占位 block。

    spec §4:不让单个坏附件崩掉整轮。MediaError(含 MediaUnsupportedError 子类)
    一律捕获,产 {type:"text", text:"[附件缺失/不支持: <filename>]"} 并 log warning。
    """
    try:
        return _file_part_to_block(part, protocol, archive_dir)
    except MediaError as exc:  # MediaUnsupportedError 是 MediaError 子类
        name = part.filename or part.ref
        _logger.warning("FilePart 降级成文本占位 (%s): %s", name, exc)
        return {"type": "text", "text": f"[附件缺失或不支持: {name}]"}


_SYNTHETIC_TOOL_MEDIA_PROMPT = "以下是上一步工具读取的媒体文件内容:"


def _supports_media_in_tool_result(protocol: str) -> bool:
    """provider 能力矩阵:anthropic 原生 tool_result 吃 image/document block(实测确认)。
    openai 兼容层 tool role 只吃纯文本 → False。照 opencode supportsMediaInToolResult。"""
    return protocol == "anthropic"


def _tool_result_content_blocks(
    part: "ToolResult", protocol: str, archive_dir: "Path"
) -> list[dict] | str:
    """产 ToolMessage.content。
    anthropic:文字 block + 媒体 block 混合列表(复用 _file_part_block_or_placeholder)。
    非 anthropic:只返摘要文字 str(媒体走 _extract_unsupported_media 抽出到 HumanMessage)。"""
    if not _supports_media_in_tool_result(protocol):
        return part.content
    blocks: list[dict] = [{"type": "text", "text": part.content}]
    for fp in part.attachments:
        blocks.append(_file_part_block_or_placeholder(fp, protocol, archive_dir))
    return blocks


def _extract_unsupported_media(part: "ToolResult", protocol: str) -> list["FilePart"]:
    """非 anthropic:返回需抽出到 HumanMessage 的 FilePart(全部 attachments)。
    anthropic:空(已在 tool_result 里)。"""
    if _supports_media_in_tool_result(protocol):
        return []
    return list(part.attachments)


def _synthetic_media_human_message(
    parts: list["FilePart"], protocol: str, archive_dir: "Path"
) -> "HumanMessage":
    """把抽出的媒体拼成一条合成 HumanMessage(照 opencode SYNTHETIC_ATTACHMENT_PROMPT)。
    文字块说明来源 + 各 media block。复用 _file_part_block_or_placeholder。"""
    blocks: list[dict] = [{"type": "text", "text": _SYNTHETIC_TOOL_MEDIA_PROMPT}]
    for fp in parts:
        blocks.append(_file_part_block_or_placeholder(fp, protocol, archive_dir))
    return HumanMessage(content=blocks)


# 兼容外部只读引用(若有);新代码请使用 _cancelled_to_ai_message。
__all__ = [
    "INTERRUPTED_MARKER",
    "INTERRUPTED_TOOL_MARKER",
    "_SUMMARY_WRAPPER",
    "_SYNTHETIC_TOOL_MEDIA_PROMPT",
    "_cancelled_to_ai_message",
    "_collect_following_tool_calls",
    "_extract_unsupported_media",
    "_file_part_block_or_placeholder",
    "_file_part_to_block",
    "_make_ai_message",
    "_map_tool_status",
    "_supports_media_in_tool_result",
    "_synthetic_media_human_message",
    "_tool_result_content_blocks",
]

