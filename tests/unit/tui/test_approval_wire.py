"""_run_turn 审批分支单测：permission_asked → 模态 → resolve；fail-safe；cancel 清理。

被测契约 = 审批分支的分派+resolve+清理。只 mock 上游 run_turn（事件源，
项目允许的边界），审批分支真跑；用真 get_pending() 单例验 future 被 resolve/discard。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_lg.archive.store import NullSessionStore
from agent_lg.config.settings import Settings
from agent_lg.media.blob import FileBlobStore
from agent_lg.permissions.models import ApprovalReply, ApprovalRequest
from agent_lg.permissions.pending import get_pending
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.approval_modal import ApprovalModal
from agent_lg.tui.runtime import TuiRuntime


def _fake_runtime() -> TuiRuntime:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from pathlib import Path

    settings = Settings(
        _env_file=None, llm_api_key="k", llm_model_id="fake",
        llm_api_provider="openai", mcp_enabled=False, archive_enabled=False,
    )
    return TuiRuntime(
        app=SimpleNamespace(), thread_id="tid-test", settings=settings,
        blob_store=FileBlobStore(Path("/tmp/agent-lg-test")),
        llm=FakeListChatModel(responses=["hi"]),
        session_store=NullSessionStore(),
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text="(test)", tools_schema_text=None,
    )


def _asked_event(rid: str, *, valid: bool = True) -> dict:
    data = {
        "request_id": rid, "tool_name": "run_shell",
        "args_summary": "command=x", "reason": "r",
        "options": ["once", "session", "deny"],
    }
    if not valid:
        del data["tool_name"]  # 字段缺失 → 构造 ApprovalRequest 失败
    return {"event": "on_custom_event", "name": "permission_asked", "data": data}


@pytest.mark.asyncio
async def test_permission_asked_pushes_modal_and_resolves(monkeypatch):
    rid = "rid-a"
    # gate 侧先 create future（模拟 gate 挂起）
    fut_holder = {}

    async def _fake_run_turn(app, text, **kwargs):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        get_pending()._pending[rid] = fut  # 直接注入（模拟 gate.create）
        fut_holder["fut"] = fut
        yield _asked_event(rid)
        # 等 future 被 resolve（模态应答）后再结束
        await fut

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"go")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ApprovalModal)
        await pilot.press("1")  # 允许一次
        await pilot.pause()
        fut = fut_holder["fut"]
        assert fut.done()
        assert fut.result() == ApprovalReply(decision="allow", scope="once")


@pytest.mark.asyncio
async def test_permission_asked_missing_field_failsafe_deny(monkeypatch):
    rid = "rid-b"
    fut_holder = {}

    async def _fake_run_turn(app, text, **kwargs):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        get_pending()._pending[rid] = fut
        fut_holder["fut"] = fut
        yield _asked_event(rid, valid=False)  # 字段缺失
        await fut

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"go")
        await pilot.press("enter")
        await pilot.pause()
        # 不弹模态
        assert not isinstance(app.screen, ApprovalModal)
        # fail-safe deny
        fut = fut_holder["fut"]
        assert fut.done()
        assert fut.result() == ApprovalReply(decision="deny")


@pytest.mark.asyncio
async def test_cancel_tears_down_modal_and_discards(monkeypatch):
    rid = "rid-c"

    async def _fake_run_turn(app, text, **kwargs):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        get_pending()._pending[rid] = fut
        yield _asked_event(rid)
        await fut  # 卡住直到 cancel

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"go")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ApprovalModal)
        # 模态开着——ESC 被模态吃掉=deny 当前工具，不取消 turn。
        # 要测 turn cancel 清理：直接 cancel worker（模拟 worker.cancel 硬中断路径）。
        app._turn_worker.cancel()
        await pilot.pause()
        await pilot.pause()
        # 模态被拆
        assert not isinstance(app.screen, ApprovalModal)
        # 未应答 rid 被 discard（pending 里查不到）
        assert rid not in get_pending()._pending


@pytest.mark.asyncio
async def test_concurrent_tool_calls_serialized_not_stacked(monkeypatch):
    """ToolNode 并发触发两个 permission_asked：一次只展示一个模态，串行应答。"""
    rid1, rid2 = "rid-conc-1", "rid-conc-2"
    futs: dict = {}

    async def _fake_run_turn(app, text, **kwargs):
        loop = asyncio.get_running_loop()
        fut1 = loop.create_future()
        fut2 = loop.create_future()
        get_pending()._pending[rid1] = fut1
        get_pending()._pending[rid2] = fut2
        futs["f1"] = fut1
        futs["f2"] = fut2
        # 模拟 ToolNode asyncio.gather → 两个事件背靠背到达
        yield _asked_event(rid1)
        yield _asked_event(rid2)
        # 等两个 future 都 resolve 后结束（模拟 gather 完成）
        await fut1
        await fut2

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"go")
        await pilot.press("enter")
        await pilot.pause()
        # 第一个模态展示，第二个在队列里，不堆叠
        assert isinstance(app.screen, ApprovalModal)
        assert len(app._approval_queue) == 1

        # 回答第一个（allow once）
        await pilot.press("1")
        await pilot.pause()
        # 第一个 future resolved
        assert futs["f1"].done()
        assert futs["f1"].result() == ApprovalReply(decision="allow", scope="once")
        # 第二个模态自动弹出
        assert isinstance(app.screen, ApprovalModal)
        assert len(app._approval_queue) == 0

        # 回答第二个（deny）
        await pilot.press("3")
        await pilot.pause()
        assert futs["f2"].done()
        assert futs["f2"].result() == ApprovalReply(decision="deny")
        # 队列空，无模态
        assert not isinstance(app.screen, ApprovalModal)
        assert len(app._approval_queue) == 0


@pytest.mark.asyncio
async def test_cancel_with_two_pending_clears_all(monkeypatch):
    """两个并发请求（一个展示、一个入队），cancel → 两个模态全拆、两个 rid 全 discard。"""
    rid1, rid2 = "rid-multi-1", "rid-multi-2"

    async def _fake_run_turn(app, text, **kwargs):
        loop = asyncio.get_running_loop()
        fut1 = loop.create_future()
        fut2 = loop.create_future()
        get_pending()._pending[rid1] = fut1
        get_pending()._pending[rid2] = fut2
        yield _asked_event(rid1)
        yield _asked_event(rid2)
        await asyncio.gather(fut1, fut2)  # 卡住直到 cancel

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"go")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ApprovalModal)
        assert len(app._approval_queue) == 1

        app._turn_worker.cancel()
        await pilot.pause()
        await pilot.pause()
        # 无模态残留
        assert not isinstance(app.screen, ApprovalModal)
        # 两个 rid 全部 discard
        assert rid1 not in get_pending()._pending
        assert rid2 not in get_pending()._pending
        # 队列清空
        assert len(app._approval_queue) == 0
