"""生产者：驱动 run_turn，翻译事件推 channel（spec §2.5 一版薄 driver）。

两阶段边界显式化：driver（生产者）与 SSE 端点（消费者，routes.py）是两个
函数，经 channel 通信。一版 driver 生命周期绑 SSE 连接（断连 cancel token）。

一版复用 run_turn（非裸 run_agent_stream）：run_turn 外壳自带 archive 落盘
+ recursion/cancel 补偿，让 web 跑的 turn 也进 archive（兑现 Q9 web/CLI 共享
会话）。见 plan Task 6 决策。
"""

from __future__ import annotations

import logging
from uuid import uuid4

from agent_lg.archive.sanitize import sanitize_transcript
from agent_lg.permissions.context import set_permission_context
from agent_lg.permissions.pending import get_pending
from agent_lg.permissions.rules import Ruleset
from agent_lg.runtime.cancellation import CancellationToken
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript.parts import Part
from agent_lg.transcript import FilePart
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
    attachments: list[FilePart] | None = None,
) -> None:
    """跑一 turn，翻译事件推 channel。结束 publish done + close。"""
    channel = web_state.channels[session_id]
    ruleset = web_state.rulesets.setdefault(session_id, Ruleset())
    set_permission_context(interactive=True, ruleset=ruleset)
    asked_ids: set[str] = set()
    translator = SseTranslator(session_id=session_id)
    seq_holder = {"seq": 0}  # driver 补发 done/error 时接续 seq
    try:
        # 每 turn 从 archive(磁盘唯一权威)重建全量历史。session_store.load 只读不加锁。
        history_parts: list[Part] = []
        try:
            transcript = web_state.session_store.load(session_id)
            full, _appended = sanitize_transcript(
                transcript.parts
            )  # 补孤儿 ToolResult,纯函数不落盘
            history_parts = full
        except FileNotFoundError:
            history_parts = []  # 全新 session(archive 还没有),历史为空

        # 每 turn 全新临时 checkpoint namespace(防 operator.add 翻倍);archive 用稳定 session_id
        checkpoint_tid = f"{session_id}::t{uuid4().hex[:8]}"

        async for ev in run_turn(
            web_state.app,
            text,
            thread_id=checkpoint_tid,
            archive_thread_id=session_id,
            history_parts=history_parts,
            token=token,
            attachments=attachments,
            session_store=web_state.session_store,
        ):
            if (
                ev.get("event") == "on_custom_event"
                and ev.get("name") == "permission_asked"
            ):
                _rid = (ev.get("data") or {}).get("request_id")
                if _rid:
                    asked_ids.add(_rid)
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
        await channel.publish(
            ErrorFrame(
                session_id=session_id,
                seq=seq_holder["seq"],
                error_type=type(exc).__name__,
                message=str(exc),
            )
        )
    finally:
        pend = get_pending()
        for _rid in asked_ids:
            pend.discard(_rid)  # 幂等;已 resolve 的无副作用,防 future 引用泄漏
        await channel.close()
