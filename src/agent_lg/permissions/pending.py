"""PendingApprovals：request_id → asyncio.Future 注册表（挂起/回填两端）。

gate 挂起端 create() 拿 future 并 await；壳层回填端 resolve() 填值。
进程内单例（get_pending）——web 未来复用同一注册表，只换 transport（发请求/收应答）。
竞速守卫：resolve 先查 future.done()，已完成静默丢弃（对齐 cc claim()）。

设计见 mydocs/specs/2026-07-19-tool-permission-design.md §4.2。
"""
from __future__ import annotations
import asyncio
import logging
from agent_lg.errors import AgentError
from agent_lg.permissions.models import ApprovalReply

_logger = logging.getLogger(__name__)

class ApprovalCancelled(AgentError):
    """turn 取消时 reject_all 用；await future 处冒出，穿透既有 cancel 补偿。"""

class PendingApprovals:
    def __init__(self) -> None:
        self._pending: dict[str, asyncio.Future[ApprovalReply]] = {}

    def create(self, request_id: str) -> asyncio.Future[ApprovalReply]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[ApprovalReply] = loop.create_future()
        self._pending[request_id] = fut
        return fut

    def resolve(self, request_id: str, reply: ApprovalReply) -> bool:
        fut = self._pending.get(request_id)
        if fut is None or fut.done():
            return False
        fut.set_result(reply)
        self._pending.pop(request_id, None)
        return True

    def discard(self, request_id: str) -> None:
        """gate finally 里清理（await 被 cancel 时）。幂等。"""
        self._pending.pop(request_id, None)

    def reject_all(self, reason: str) -> None:
        for rid, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_exception(ApprovalCancelled(reason))
        self._pending.clear()

_singleton = PendingApprovals()

def get_pending() -> PendingApprovals:
    return _singleton
