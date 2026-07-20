"""driver 审批接线集成测试:真 run_turn + 真 gate + 真工具 + fake 人类应答。

红线:不 mock check_permission/gate/wrap;fake 仅"后台 responder resolve"。
用真工具名 run_shell(默认档 ask)命中真实默认档。
"""
from __future__ import annotations

import asyncio

import pytest

from agent_lg.permissions.models import ApprovalReply
from agent_lg.permissions.pending import get_pending
from agent_lg.web.frames import PermissionAskedFrame, ToolResultFrame


@pytest.fixture(autouse=True)
def _clean_pending() -> None:
    get_pending()._pending.clear()
    yield
    get_pending()._pending.clear()


@pytest.mark.e2e
@pytest.mark.xfail(strict=True, reason="需真 LLM 触发工具调用")
@pytest.mark.asyncio
async def test_drive_turn_emits_asked_frame_and_resolves(web_state_factory) -> None:
    """危险工具 → asked 帧从 channel 流出 → responder allow → 工具执行 → 有 tool_result。

    web_state_factory 见 conftest(真 graph + 真工具装配 + JsonlSessionStore tmp)。
    """
    from agent_lg.web.driver import drive_turn
    from agent_lg.runtime.cancellation import CancellationToken

    web_state = web_state_factory()
    session_id = "sess-perm-1"
    web_state.channels[session_id] = _CollectChannel()
    token = CancellationToken()

    async def responder() -> None:
        for _ in range(200):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        rid = next(iter(get_pending()._pending))
        get_pending().resolve(rid, ApprovalReply(decision="allow", scope="once"))

    resp_task = asyncio.create_task(responder())
    await drive_turn(
        web_state=web_state, session_id=session_id,
        text="用 run_shell 执行 echo hi_from_web",  # 引导 LLM 调 run_shell
        token=token,
    )
    await resp_task

    frames = web_state.channels[session_id].collected
    assert any(isinstance(f, PermissionAskedFrame) for f in frames), "应有审批帧"
    assert any(isinstance(f, ToolResultFrame) for f in frames), "allow 后工具应执行"


@pytest.mark.asyncio
async def test_drive_turn_sets_interactive_context(monkeypatch, web_state_factory) -> None:
    """driver 跑 turn 前设 interactive=True + per-session ruleset。

    用假 run_turn(不经真图/LLM)捕获上下文——但**不 mock 被测的 driver 逻辑本身**,
    只替换 run_turn 这个外部协作者(它非本 task 契约;本 task 契约是 driver 的
    上下文设置)。捕获点:假 run_turn 内部读 is_interactive()/current_ruleset()。
    """
    from agent_lg.web import driver as driver_mod
    from agent_lg.permissions.context import is_interactive, current_ruleset

    captured: dict = {}

    async def fake_run_turn(*args, **kwargs):
        captured["interactive"] = is_interactive()
        captured["ruleset"] = current_ruleset()
        return
        yield  # 使其成为 async generator

    monkeypatch.setattr(driver_mod, "run_turn", fake_run_turn)

    web_state = web_state_factory()
    session_id = "sess-ctx"
    web_state.channels[session_id] = _CollectChannel()
    from agent_lg.runtime.cancellation import CancellationToken

    await driver_mod.drive_turn(
        web_state=web_state, session_id=session_id, text="hi",
        token=CancellationToken(),
    )
    assert captured["interactive"] is True
    # ruleset 应是 WebState 里为该 session 存的那个实例(跨 turn 复用)
    assert captured["ruleset"] is web_state.rulesets[session_id]


@pytest.mark.asyncio
async def test_drive_turn_reuses_ruleset_across_turns(monkeypatch, web_state_factory) -> None:
    """同 session 两 turn 复用同一 ruleset 实例(Allow session 跨 turn 生效前提)。"""
    from agent_lg.web import driver as driver_mod

    async def fake_run_turn(*args, **kwargs):
        return
        yield

    monkeypatch.setattr(driver_mod, "run_turn", fake_run_turn)
    web_state = web_state_factory()
    sid = "sess-reuse"
    web_state.channels[sid] = _CollectChannel()
    from agent_lg.runtime.cancellation import CancellationToken

    await driver_mod.drive_turn(web_state=web_state, session_id=sid, text="a", token=CancellationToken())
    rs1 = web_state.rulesets[sid]
    web_state.channels[sid] = _CollectChannel()  # 新 channel(新 turn)
    await driver_mod.drive_turn(web_state=web_state, session_id=sid, text="b", token=CancellationToken())
    assert web_state.rulesets[sid] is rs1


class _CollectChannel:
    """收集 publish 的帧、支持 close 的极简 fake channel(替传输,非被测契约)。"""
    def __init__(self) -> None:
        self.collected: list = []
    async def publish(self, frame) -> None:
        self.collected.append(frame)
    async def close(self) -> None:
        pass
