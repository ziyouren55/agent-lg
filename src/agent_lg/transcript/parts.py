from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class _PartBase(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UserText(_PartBase):
    type: Literal["user_text"] = "user_text"
    content: str


class AssistantText(_PartBase):
    type: Literal["assistant_text"] = "assistant_text"
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolCall(_PartBase):
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]


class ToolResult(_PartBase):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    tool_name: str
    content: str
    status: Literal["ok", "error", "cancelled"] = "ok"
    attachments: list["FilePart"] = Field(default_factory=list)


class StepStart(_PartBase):
    type: Literal["step_start"] = "step_start"


class TurnEnd(_PartBase):
    """整轮终止信号,每个 turn 至多一次。

    历史命名是 StepFinish——按 step 边界命名,但实际语义是 turn 边界:
    LLM 一轮回话内可能有多个 step (多次工具调用 → 多次 LLM 调用),
    StepStart 每 step 一次,而本 Part 仅在 turn 真正结束时发一次。
    经过羽翼验证后于 2026-06-15 改名,纠正历史命名错误。

    写入位点:
    - graphs/react.py: 最后一次 LLM 文本回复后
    - graphs/reflection/node.py: reflection 强制结束
    - runtime/turn.py: recursion limit 兜底 / cancel 兜底
    """
    type: Literal["turn_end"] = "turn_end"
    reason: Literal["normal", "interrupted", "recursion_limit", "cancelled"] = "normal"


class Compaction(_PartBase):
    """上下文压缩锚点。压缩时往 transcript 末尾追加这条，
    `tail_start_id` 指向"保留尾部"的第一个 Part。filter_compacted 据此裁头。"""
    type: Literal["compaction"] = "compaction"
    tail_start_id: str
    trigger: Literal["auto", "manual"] = "auto"


class Cancelled(_PartBase):
    """异常终止的结构化标记。

    跟 TurnEnd 不同:TurnEnd 是整轮的"正常结束"事件,
    Cancelled 是"被外部信号中止"的事实标记,带 reason 字段说明终止原因。

    derive_for_llm 把它翻译成残缺 AIMessage(INTERRUPTED_MARKER),紧贴在被中断
    user 之后,把"上一轮已经过去"在 wire 协议里钉死,避免下一轮 LLM 把孤儿
    UserText 当未答问题继续做。固定字符串("[Request interrupted by user]")
    跟 Claude 训练分布对齐,模型识别率比中性中文 SystemMessage 更稳。

    设计见 mydocs/specs/2026-06-04-cancel-compensation-design.md。
    """
    type: Literal["cancelled"] = "cancelled"
    reason: str  # 开放字符串而非 Literal:未来 timeout/network_error 等扩展无需改 schema,derive 有 fallback


class FilePart(_PartBase):
    """用户输入里的媒体附件(图片/PDF)。中立表示,不绑 provider。

    字节不在这里 —— ref 指向 blob 层(<archive>/blobs/<hash>.<ext>)。
    图片和 PDF 同型,靠 mime 区分(照 opencode FilePart 思路)。
    设计见 mydocs/specs/2026-07-15-multimodal-input-design.md §2.1。
    """
    type: Literal["file"] = "file"
    mime: str                    # "image/png" | "image/jpeg" | "application/pdf" | ...
    ref: str                     # blob 引用: "blob:<sha256>"
    filename: str | None = None  # 原始文件名(展示 + PDF 部分 provider 需要)


Part = UserText | AssistantText | ToolCall | ToolResult | StepStart | TurnEnd | Compaction | Cancelled | FilePart
