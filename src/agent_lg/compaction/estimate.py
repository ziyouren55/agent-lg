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
    Part,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)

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
    calibration: float = 1.4,
) -> TokenEstimate:
    """transcript → token 估算。优先 tiktoken,兜底 chars/4。

    calibration: tiktoken (cl100k_base) → 真实 LLM token 的校准系数。
        实测 CJK + 代码混合场景 ≈ 1.4-1.5。纯英文 ≈ 1.0,纯中文 ≈ 1.6-2.0。
        默认 1.4 与 settings.token_estimate_calibration default 一致;
        调用方应从 settings 透传以便用户覆写。
        chars 兜底路径不应用 calibration (chars/4 与 calibration 量纲无关)。
    """
    if _ENC is None:
        return TokenEstimate(
            tokens=estimate_chars(transcript) // 4,
            precision="chars",
        )
    text = _serialize_for_tokenize(transcript)
    raw = len(_ENC.encode(text))
    return TokenEstimate(
        tokens=int(raw * calibration),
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
        else:
            raise TypeError(f"_serialize_for_tokenize: unhandled Part type {type(p).__name__}")
    return "\n".join(parts)


def estimate_tokens_from_messages(
    messages: list,
    *,
    calibration: float = 1.4,
) -> TokenEstimate:
    """从 BaseMessage 列表(DefaultLLMClient.call 的 full)估算 token 数。

    输入是 `_last_call_snapshot`:经过 prepare_messages + system prepend 的完整
    prompt,包含 system prompt + compat 处理后的对话历史 + AIMessage.tool_calls args。

    ⚠️ 已知局限:tools schema(bind_tools 注入,不以 BaseMessage 形式存在)无法纳入估算。
    实测 7 个工具的场景下本函数估 ~1600 tokens,而 LLM 真实 input_tokens ~3900 tokens —
    差值 ~2300 tokens 正是 tools schema 的 token 数。因此本函数永远低估,
    仅适合验证"对话内容 + system prompt"部分的 tokenizer 精度,不适合验证绝对值。

    真正可信的 token 计数是 LLM 回报的 usage_metadata.input_tokens(last_input_tokens)。
    """
    parts: list[str] = []
    for m in messages:
        # content:str 或 list[block dict](Anthropic 形态)
        content = m.content
        if isinstance(content, str):
            if content:
                parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        parts.append(text)
        # tool_calls(AIMessage 的工具调用):name + args
        tool_calls = getattr(m, "tool_calls", None) or []
        for tc in tool_calls:
            name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
            args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
            if name:
                parts.append(name)
            if args:
                parts.append(json.dumps(args, ensure_ascii=False))

    text = "\n".join(parts)

    if _ENC is None:
        chars = sum(len(p) for p in parts)
        return TokenEstimate(tokens=chars // 4, precision="chars")

    raw = len(_ENC.encode(text))
    return TokenEstimate(tokens=int(raw * calibration), precision="tokenizer")
