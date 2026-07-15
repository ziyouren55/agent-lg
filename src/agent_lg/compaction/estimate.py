"""字数 + token 估算。

estimate_chars: 累加 transcript 字符数,纯本地零依赖(不动)。
estimate_tokens: 字符 → token 估算,优先 tiktoken cl100k_base + 校准系数。
                 tiktoken 不可用退到 chars/4 兜底 + 启动一次 warning。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Literal

from agent_lg.transcript.parts import (
    AssistantText,
    Cancelled,
    Compaction,
    FilePart,
    Part,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

_logger = logging.getLogger(__name__)

# tiktoken 强依赖,但 import 失败时退到 chars/4 + 启动一次 warning。
# 模块级单例 _ENC: 进程生命周期复用,避免每次调用都重建编码器(get_encoding 有 IO)。
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except ImportError:
    _ENC = None
    _logger.warning(
        "tiktoken 未安装,token 估算退到 chars/4 兜底(中文场景误差可达 -60%%)。"
        "运行 `uv add tiktoken` 安装。"
    )


# 视觉 token 保守常量:tiktoken 估不了视觉 token(模型架构+分辨率决定),
# 且绝不能把 base64 喂 cl100k_base(会算出几万假 token)。宁高勿低防溢出。
# 精确视觉 token(Anthropic 宽×高/750、PDF 页数)记 Future(spec §2.5)。
_VISUAL_TOKENS_IMAGE = 1600
_VISUAL_TOKENS_PDF = 2000


def _visual_token_budget(transcript: list[Part]) -> int:
    """累加 transcript 里 FilePart 的保守视觉 token 预算(不经分词器)。
    含 ToolResult.attachments 里的嵌套 FilePart(工具读回的媒体)。"""
    total = 0

    def _add(fp: FilePart) -> None:
        nonlocal total
        total += _VISUAL_TOKENS_PDF if fp.mime == "application/pdf" else _VISUAL_TOKENS_IMAGE

    for p in transcript:
        if isinstance(p, FilePart):
            _add(p)
        elif isinstance(p, ToolResult):
            for fp in p.attachments:
                _add(fp)
    return total


def estimate_chars(transcript: list[Part]) -> int:
    """累加 transcript 里"喂给模型会变成 token 的可见文本"。

    StepStart/TurnEnd/Compaction/Cancelled 自身不计;其他 Part 计 content + name + args。
    """
    total = 0
    for part in transcript:
        if isinstance(part, (UserText, AssistantText)):
            total += len(part.content)
        elif isinstance(part, ToolCall):
            total += len(part.tool_name)
            total += len(json.dumps(part.args, ensure_ascii=False))
        elif isinstance(part, ToolResult):
            total += len(part.content)
        elif isinstance(part, (StepStart, TurnEnd, Compaction, Cancelled)):
            pass
        elif isinstance(part, FilePart):
            pass  # 媒体字节不算 chars(chars 语义对媒体不适用)
        else:
            raise TypeError(f"estimate_chars: unhandled Part type {type(part).__name__}")
    return total


@dataclass(frozen=True)
class TokenEstimate:
    """token 估算结果 + 精度元信息。

    tokens: 估算 token 数(已应用校准系数,chars 路径不应用)。
    precision:
        "tokenizer" — tiktoken cl100k_base 编码 + 校准系数,误差 ±10%
        "chars"     — chars/4 兜底,误差约 -60% (中文场景)
    """

    tokens: int
    precision: Literal["tokenizer", "chars"]


def estimate_tokens(
    transcript: list[Part],
    *,
    calibration: float = 1.0,
    tools_schema_text: str | None = None,
    system_prompt_text: str | None = None,
) -> TokenEstimate:
    """transcript (+ 可选 tools schema + 可选 system prompt) → token 估算。
    优先 tiktoken,兜底 chars/4。

    calibration: tiktoken (cl100k_base) → 真实 LLM token 的校准系数。
        默认 1.0 是中性起点(补齐 tools schema 后不再需要旧 1.4 的隐式补偿);
        纯英文 ≈ 1.0,纯中文 ≈ 1.4-1.8,CJK+代码建议实测重校。
        调用方应从 settings.token_estimate_calibration 透传。
        chars 兜底路径不应用 calibration (chars/4 与 calibration 量纲无关)。

    tools_schema_text: 图工厂启动时用 build_tools_schema_text(tools) 算出的
        OpenAI function-calling JSON schema 字符串; None 表示估算里不含 tools schema
        (原 spec 的行为,现在改成显式旁路)。非空时把它作为一段独立文本参与 tokenize,
        补齐 LLM 真实 input_tokens 中由 bind_tools 注入的那部分。

    system_prompt_text: 图工厂启动时用户 / 项目注入的 system prompt 字符串;
        None 表示估算里不含 system prompt(纯粹 conversation state 视角)。
        非空时把它作为一段独立文本参与 tokenize,补齐 LLM 真实 input_tokens 中
        由 client.call(system=...) 单独注入的那部分。生产链路里由
        build_react_graph 拿到 prompt_text 后单向透传。
    """
    if _ENC is None:
        chars_total = estimate_chars(transcript)
        if tools_schema_text:
            chars_total += len(tools_schema_text)
        if system_prompt_text:
            chars_total += len(system_prompt_text)
        return TokenEstimate(
            tokens=chars_total // 4 + _visual_token_budget(transcript),
            precision="chars",
        )
    parts_text: list[str] = []
    body = _serialize_for_tokenize(transcript)
    if body:
        parts_text.append(body)
    if tools_schema_text:
        parts_text.append(tools_schema_text)
    if system_prompt_text:
        parts_text.append(system_prompt_text)
    text = "\n".join(parts_text)
    raw = len(_ENC.encode(text)) if text else 0
    return TokenEstimate(
        tokens=int(raw * calibration) + _visual_token_budget(transcript),
        precision="tokenizer",
    )


def _serialize_for_tokenize(transcript: list[Part]) -> str:
    """把 transcript 拼成单一 string 给 tokenizer encode。

    跟 estimate_chars 算字符数的口径一致:
    - UserText / AssistantText → content
    - ToolCall → tool_name + args (json.dumps, ensure_ascii=False)
    - ToolResult → content
    - StepStart / TurnEnd / Compaction / Cancelled → 跳过

    用 \\n 拼接 (避免相邻 Part 内容黏成一个 token,例如 "hello"+"world"
    在 tokenizer 看来可能比 "hello\\nworld" 少 1 token,差异极小但保稳)。
    """
    parts: list[str] = []
    for p in transcript:
        if isinstance(p, (UserText, AssistantText)):
            parts.append(p.content)
        elif isinstance(p, ToolCall):
            parts.append(p.tool_name)
            parts.append(json.dumps(p.args, ensure_ascii=False))
        elif isinstance(p, ToolResult):
            parts.append(p.content)
        elif isinstance(p, (StepStart, TurnEnd, Compaction, Cancelled)):
            pass  # structural markers, no text content
        elif isinstance(p, FilePart):
            pass  # 绝不喂 base64 给 tokenizer(spec §2.5)
        else:
            raise TypeError(f"_serialize_for_tokenize: unhandled Part type {type(p).__name__}")
    return "\n".join(parts)


def build_tools_schema_text(tools: list[BaseTool] | None) -> str | None:
    """把 tools 列表转成 OpenAI function-calling JSON schema 文本,供 estimate_tokens 拼接。

    None / 空列表 → 返回 None(等价于"这个 agent 没绑 tools",估算里不加 tool schema 部分)。
    单个 tool 转换失败 → log warning,跳过该 tool,其余照常。

    图工厂和 REPL 都调它,保证 tokenize 输入的口径完全一致。
    """
    if not tools:
        return None
    schemas: list[dict[str, object]] = []
    for t in tools:
        try:
            schemas.append(convert_to_openai_tool(t))
        except Exception:  # noqa: BLE001 — 单 tool 转换失败不阻断整体
            name = getattr(t, "name", "<unknown>")
            _logger.warning(
                "convert_to_openai_tool failed for tool %r; skipping in schema estimate.",
                name,
            )
    if not schemas:
        return None
    return json.dumps(schemas, ensure_ascii=False)
