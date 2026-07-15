"""ReAct 图的状态 schema。

字段：
- transcript: 协议无关的事实流（Part 序列），渲染 / 派生 / replay 的唯一数据源
- reflection_count: 同一轮 turn 内 reflect 节点已触发次数（防死循环）
- reflection_events: 跨节点累加的 reflect 事件历史（给渲染 / 日志 / replay 用）
- prune_events: 跨节点累加的 prune 统计事件（给 /debug 渲染 + 日志用）

详见 mydocs/specs/2026-05-30-reflection-design.md 与
mydocs/specs/2026-05-31-prune-context-design.md。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from agent_lg.context.prune import PruneStats
from agent_lg.graphs.reflection.schema import ReflectionEvent
from agent_lg.transcript import FilePart, Part, UserText


class ReactState(TypedDict):
    """ReAct 图的工作状态。

    transcript / reflection_events / prune_events / compact_events 走 operator.add
    append-only 累加。reflection_count / last_input_tokens 默认覆盖语义。

    last_input_tokens: 上一次 call_llm 的 usage_metadata.input_tokens,
    用于 should_compact 的 token-based 触发判定。语义:"进程性状态,
    跨 turn 保留最近一次真值"。

    reducer 用 `new if new > 0 else old`, 不是纯覆盖式。原因: 每 turn
    入口 initial_react_state 都会把本字段填 0 塞进 inputs (input
    schema 完整性), 纯覆盖 reducer 会把 checkpoint 里上 turn 的真值抹掉,
    导致 _route_compact 拿不到跨 turn 的真实 tokens → 已撞阈值仍不触发压缩
    (2026-07-06 bug 复盘: 默认阈值 108K 时永远撞不到, 用小窗口测试才显形)。
    新 reducer 把 0 语义化为 "本次无更新",与 call_llm 中 provider 不返
    usage 时降级到 0 的路径也自然一致 —— 那种情况下保留上次真值反而更正确。
    """

    transcript: Annotated[list[Part], operator.add]
    reflection_count: int
    reflection_events: Annotated[list[ReflectionEvent], operator.add]
    prune_events: Annotated[list[PruneStats], operator.add]
    compact_events: Annotated[list[dict[str, Any]], operator.add]
    last_input_tokens: Annotated[int, lambda old, new: new if new > 0 else old]
    # 方向 4: compact 连续失败计数; runner 写, _route_compact 读熔断
    compact_failure_streak: Annotated[int, lambda _old, new: new]


def initial_react_state(
    user_input: str,
    attachments: list[FilePart] | None = None,
) -> ReactState:
    """造一个 ReactState 初始字典。

    attachments: 可选媒体附件(图片/PDF FilePart)。None 时逐字等价原行为
    (纯文字路径零影响)。initial transcript = [UserText(user_input), *attachments]。

    所有调一轮 ReAct graph 的入口(CLI / runtime / Subagent)都该用这个。
    """
    transcript: list[Part] = [UserText(content=user_input)]
    if attachments:
        transcript.extend(attachments)
    return {
        "transcript": transcript,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
        "compact_events": [],
        "last_input_tokens": 0,
        "compact_failure_streak": 0,
    }
