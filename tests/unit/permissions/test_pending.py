import asyncio
import pytest
from agent_lg.permissions.models import ApprovalReply
from agent_lg.permissions.pending import PendingApprovals, ApprovalCancelled

@pytest.mark.asyncio
async def test_create_and_resolve():
    p = PendingApprovals()
    fut = p.create("r1")
    assert not fut.done()
    ok = p.resolve("r1", ApprovalReply(decision="allow", scope="once"))
    assert ok is True
    reply = await fut
    assert reply.decision == "allow"

@pytest.mark.asyncio
async def test_double_resolve_race_guard():
    p = PendingApprovals()
    p.create("r1")
    assert p.resolve("r1", ApprovalReply(decision="allow")) is True
    # 二次 resolve 静默丢弃（对齐 cc claim()）
    assert p.resolve("r1", ApprovalReply(decision="deny")) is False

def test_resolve_unknown_id_returns_false():
    p = PendingApprovals()
    assert p.resolve("nope", ApprovalReply(decision="allow")) is False

@pytest.mark.asyncio
async def test_discard_is_idempotent():
    p = PendingApprovals()
    fut = p.create("r1")
    # discard 存在的 id → 从 _pending 移除
    p.discard("r1")
    assert "r1" not in p._pending
    # 再次 discard 同一 id → 不抛异常
    p.discard("r1")
    # discard 从未存在的 id → 也不抛异常
    p.discard("nonexistent")
    # 保持 future 不 done（discard 不 cancel/set_exception）
    assert not fut.done()

@pytest.mark.asyncio
async def test_reject_all_fails_pending():
    p = PendingApprovals()
    fut = p.create("r1")
    p.reject_all("turn_cancelled")
    with pytest.raises(ApprovalCancelled):
        await fut
    # reject 後注册表清空
    assert p.resolve("r1", ApprovalReply(decision="allow")) is False
