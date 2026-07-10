"""生产者：驱动 run_turn，翻译事件推 channel（spec §2.5 一版薄 driver）。

两阶段边界显式化：driver（生产者）与 SSE 端点（消费者，routes.py）是两个
函数，经 channel 通信。一版 driver 生命周期绑 SSE 连接（断连 cancel token）。

一版复用 run_turn（非裸 run_agent_stream）：run_turn 外壳自带 archive 落盘
+ recursion/cancel 补偿，让 web 跑的 turn 也进 archive（兑现 Q9 web/CLI 共享
会话）。见 plan Task 6 决策。
"""

from __future__ import annotations

import logging

from agent_lg.runtime.cancellation import CancellationToken
from agent_lg.runtime.turn import run_turn
from agent_lg.web.deps import WebState
from agent_lg.web.frames import DoneFrame, ErrorFrame
from agent_lg.web.sse import SseTranslator

_logger = logging.getLogger(__name__)


async def drive_turn(
    *,
    web_state: WebState,
    session_id: str,
    text: str,
    token: CancellationToken,
) -> None:
    """跑一 turn，翻译事件推 channel。结束 publish done + close。"""
    channel = web_state.channels[session_id]
    translator = SseTranslator(session_id=session_id)
    seq_holder = {"seq": 0}  # driver 补发 done/error 时接续 seq
    try:
        async for ev in run_turn(
            web_state.app,
            text,
            thread_id=session_id,
            token=token,
        ):
            for frame in translator.translate(ev):
                seq_holder["seq"] = frame.seq + 1
                await channel.publish(frame)
        # driver 在 done 前调 flush_answer()，兑现 SseTranslator 契约
        for frame in translator.flush_answer():
            seq_holder["seq"] = frame.seq + 1
            await channel.publish(frame)
        await channel.publish(DoneFrame(session_id=session_id, seq=seq_holder["seq"]))
    except Exception as exc:  # noqa: BLE001
        # driver 层异常（channel/序列化等）→ error 帧，不静默死。kernel 内异常
        # run_turn 已消化（recursion/cancel 补偿），到这里的多是 driver 层问题。
        _logger.warning("web driver turn %s failed: %s", session_id, exc)
        await channel.publish(ErrorFrame(
            session_id=session_id, seq=seq_holder["seq"],
            error_type=type(exc).__name__, message=str(exc),
        ))
    finally:
        await channel.close()
