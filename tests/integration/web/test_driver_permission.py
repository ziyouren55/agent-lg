"""driver 审批接线集成测试：真 run_turn + 真 gate + 真 wrap + fake LLM + fake 人类应答。

红线遵守：
① 不 mock 被测契约：check_permission/gate/wrap/drive_turn 走真实路径。
② fake 只在两层：(a) fake LLM（外部协作者，强制发 run_shell tool_call）；
   (b) 后台 responder 直接 get_pending().resolve()（模拟人类应答层）。
③ 集成测无 @pytest.mark.e2e：默认 `uv run pytest` 可跑，无需真 LLM/网络。
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.permissions.models import ApprovalReply
from agent_lg.permissions.pending import get_pending
from agent_lg.tools.shell import run_shell
from agent_lg.tools.wrap import wrap_tool
from agent_lg.runtime.cancellation import CancellationToken
from agent_lg.web.deps import WebState
from agent_lg.web.frames import PermissionAskedFrame, ToolResultFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _ShellCallLLM(FakeMessagesListChatModel):
    """每次 _generate 都强制发一次 run_shell tool_call，然后 END 回复。

    两阶段：第一次调用发 tool_call；第二次（工具结果回来后）发最终文本回复。
    tool_call_id 每次生成唯一，满足 ToolNode 的 id 唯一性要求。
    """

    _call_count: int = 0

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(responses=[AIMessage(content="placeholder")], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        type(self)._call_count += 1
        count = type(self)._call_count
        if count == 1:
            # 第一次调用：发 run_shell tool_call
            reply = AIMessage(
                content="",
                tool_calls=[{
                    "id": f"call_shell_{count:04d}",
                    "name": "run_shell",
                    "args": {"command": "echo hello_from_perm_test"},
                }],
            )
        else:
            # 第二次调用（tool_result 回来后）：发最终文本
            reply = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


class _CollectChannel:
    """收集 publish 的帧、支持 close 的极简 fake channel（替传输，非被测契约）。"""

    def __init__(self) -> None:
        self.collected: list = []

    async def publish(self, frame) -> None:
        self.collected.append(frame)

    async def close(self) -> None:
        pass


def _make_web_state_with_real_graph() -> WebState:
    """构造含真实图（真 run_shell 工具 wrap + InMemorySaver）的 WebState。"""
    from agent_lg.archive.store import NullSessionStore
    from agent_lg.config.settings import Settings

    settings = Settings(
        _env_file=None,
        LLM_API_KEY="sk-test",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="m",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
        permission_enabled=True,
    )

    _ShellCallLLM._call_count = 0
    llm = _ShellCallLLM()
    wrapped = [wrap_tool(run_shell, timeout=10.0)]
    app = build_react_graph(
        llm=llm,
        tools=wrapped,
        checkpointer=InMemorySaver(),
    )
    return WebState(
        app=app,
        blob_store=None,  # type: ignore[arg-type]  # 测试不用 blob
        session_store=NullSessionStore(),
        settings=settings,
    )


# ---------------------------------------------------------------------------
# 全局 fixture：每测试前后清 PendingApprovals，防跨测污染
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_pending() -> None:
    get_pending()._pending.clear()
    yield
    get_pending()._pending.clear()


# ---------------------------------------------------------------------------
# 测试 1：真图 + fake LLM + 真 gate/wrap → PermissionAskedFrame 流出
#          + resolve allow → ToolResultFrame 出现（默认可跑，非 e2e）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_graph_permission_ask_allow(monkeypatch) -> None:
    """危险工具 run_shell → gate ask → PermissionAskedFrame 从 channel 流出
    → responder resolve allow → 工具真执行 → ToolResultFrame 出现。

    不 mock gate/wrap/check_permission（红线①）；fake 只在 fake LLM + 后台
    responder.resolve 两层。默认可跑：无 @pytest.mark.e2e，无真 LLM/网络。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.web.driver import drive_turn

    web_state = _make_web_state_with_real_graph()
    session_id = "sess-perm-allow"
    web_state.channels[session_id] = _CollectChannel()
    token = CancellationToken()

    async def responder() -> None:
        # 等 gate 注册 pending future
        for _ in range(500):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        assert get_pending()._pending, "gate 应注册了挂起审批"
        rid = next(iter(get_pending()._pending))
        get_pending().resolve(rid, ApprovalReply(decision="allow", scope="once"))

    resp_task = asyncio.create_task(responder())
    await drive_turn(
        web_state=web_state,
        session_id=session_id,
        text="echo something",
        token=token,
    )
    await resp_task

    frames = web_state.channels[session_id].collected
    assert any(isinstance(f, PermissionAskedFrame) for f in frames), (
        f"应有 PermissionAskedFrame，实际帧: {[type(f).__name__ for f in frames]}"
    )
    assert any(isinstance(f, ToolResultFrame) for f in frames), (
        "allow 后工具应真执行并产生 ToolResultFrame"
    )


@pytest.mark.asyncio
async def test_real_graph_permission_ask_deny(monkeypatch) -> None:
    """gate ask → responder resolve deny → 工具被拒，无 ToolResultFrame（ToolError
    走 on_tool_error 路径，SSE translator 不产 ToolResultFrame）；LLM 得到错误消息
    后给出最终应答，有 AnswerEndFrame。

    核心断言：deny 后 NO ToolResultFrame（工具未执行），有 PermissionAskedFrame。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.web.driver import drive_turn
    from agent_lg.web.frames import AnswerEndFrame

    web_state = _make_web_state_with_real_graph()
    session_id = "sess-perm-deny"
    web_state.channels[session_id] = _CollectChannel()
    token = CancellationToken()

    async def responder() -> None:
        for _ in range(500):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        rid = next(iter(get_pending()._pending))
        get_pending().resolve(rid, ApprovalReply(decision="deny"))

    resp_task = asyncio.create_task(responder())
    await drive_turn(
        web_state=web_state,
        session_id=session_id,
        text="echo something",
        token=token,
    )
    await resp_task

    frames = web_state.channels[session_id].collected
    assert any(isinstance(f, PermissionAskedFrame) for f in frames), "应有审批帧"
    # deny 走 ToolError → on_tool_error 路径，SSE translator 不产 ToolResultFrame
    tool_results = [f for f in frames if isinstance(f, ToolResultFrame)]
    assert not tool_results, (
        "deny 后工具未执行，不应有 ToolResultFrame（ToolError 走 on_tool_error 路径）"
    )
    # LLM 收到错误消息后给出应答
    assert any(isinstance(f, AnswerEndFrame) for f in frames), (
        "deny 后 LLM 应给出最终应答（AnswerEndFrame）"
    )


# ---------------------------------------------------------------------------
# 测试 2：per-session ruleset 隔离测
#   session A resolve allow_session → 其 ruleset 加规则；session B 无该规则
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_per_session_ruleset_isolation(monkeypatch) -> None:
    """两 session 各自持有独立 Ruleset 实例，session A 加 allow_session 规则
    不影响 session B 的 ruleset（正确隔离）。

    用 driver 层的真实 set_permission_context 路径验证——drive_turn 会
    setdefault 为 session 创建/复用 ruleset，两 session 实例不同。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.web.driver import drive_turn

    # 两个独立的 web_state（各自独立 rulesets dict）
    ws_a = _make_web_state_with_real_graph()
    ws_b = _make_web_state_with_real_graph()

    sid_a, sid_b = "sess-iso-a", "sess-iso-b"
    ws_a.channels[sid_a] = _CollectChannel()
    ws_b.channels[sid_b] = _CollectChannel()

    tok_a = CancellationToken()
    tok_b = CancellationToken()

    # Session A：responder resolve allow session（添加 session 规则）
    async def responder_a() -> None:
        for _ in range(500):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        rid = next(iter(get_pending()._pending))
        get_pending().resolve(rid, ApprovalReply(decision="allow", scope="session"))

    resp_a = asyncio.create_task(responder_a())
    await drive_turn(web_state=ws_a, session_id=sid_a, text="echo a", token=tok_a)
    await resp_a

    # Session B：独立跑（不 resolve，用 deny 快速结束）
    async def responder_b() -> None:
        for _ in range(500):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        if get_pending()._pending:
            rid = next(iter(get_pending()._pending))
            get_pending().resolve(rid, ApprovalReply(decision="deny"))

    resp_b = asyncio.create_task(responder_b())
    await drive_turn(web_state=ws_b, session_id=sid_b, text="echo b", token=tok_b)
    await resp_b

    # Session A 的 ruleset 应有 run_shell allow 规则（scope=session 写入）
    rs_a = ws_a.rulesets[sid_a]
    assert rs_a.by_tool("run_shell", "allow"), (
        "scope=session resolve 后 session A 的 ruleset 应含 run_shell allow 规则"
    )

    # Session B 的 ruleset 不应有该规则（完全独立实例）
    rs_b = ws_b.rulesets[sid_b]
    assert not rs_b.by_tool("run_shell", "allow"), (
        "session A 的 allow_session 不应影响 session B 的 ruleset"
    )


# ---------------------------------------------------------------------------
# 测试 3：断连清理测（同时验证修复 1 生效）
#   审批挂起时 cancel driver task → 挂起 future 被清
#   + 另一 session 的 pending 不受影响（不被误清）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_disconnect_clears_pending_only_for_this_session(monkeypatch) -> None:
    """审批挂起时 cancel driver task（模拟断连）→
    本 session 的挂起 future 被清（get_pending() 里没了）；
    另一 session 注册的 pending 不受影响（不被误清）。

    此测恰好验证修复 1（routes.py producer.cancel）的核心契约：
    若 producer.cancel 未接对，task.cancel 不会击穿 gate 的 `await fut`，
    本 session 的 future 不会被清，第一个 assert 会失败。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.web.driver import drive_turn

    ws = _make_web_state_with_real_graph()
    sid = "sess-disconnect"
    ws.channels[sid] = _CollectChannel()
    token = CancellationToken()

    # 提前注册"另一 session"的 pending，验证 cancel 不会误清它
    other_fut = asyncio.get_event_loop().create_future()
    get_pending()._pending["other-session-rid"] = other_fut

    # 启动 driver task
    driver_task = asyncio.create_task(
        drive_turn(web_state=ws, session_id=sid, text="echo disconnect", token=token)
    )

    # 等本 session 的 gate 注册 pending future（区分于 other-session-rid）
    for _ in range(500):
        this_session_keys = [k for k in get_pending()._pending if k != "other-session-rid"]
        if this_session_keys:
            break
        await asyncio.sleep(0.01)

    this_session_keys = [k for k in get_pending()._pending if k != "other-session-rid"]
    assert this_session_keys, "本 session 的 gate 应已注册挂起审批"

    # 模拟断连：routes.py finally 里做的事（token.cancel + producer.cancel）
    token.cancel()
    driver_task.cancel()

    # 等 task 结束（CancelledError 或 driver 内部消化）
    try:
        await asyncio.wait_for(driver_task, timeout=5.0)
    except (asyncio.CancelledError, Exception):
        pass

    # 本 session 的 pending 应已被清（gate finally discard）
    remaining = [k for k in get_pending()._pending if k != "other-session-rid"]
    assert not remaining, (
        f"断连后本 session 的 pending 应已清空，仍剩: {remaining}。"
        "这说明 producer.cancel() 没能击穿 gate 的 await fut（修复 1 未生效）。"
    )

    # 另一 session 的 pending 不受影响
    assert "other-session-rid" in get_pending()._pending, (
        "cancel 不应误清其他 session 的 pending future"
    )

    # 清理 other future
    get_pending()._pending.pop("other-session-rid", None)


# ---------------------------------------------------------------------------
# 已有测试（保留）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drive_turn_sets_interactive_context(monkeypatch, web_state_factory) -> None:
    """driver 跑 turn 前设 interactive=True + per-session ruleset。

    用假 run_turn（不经真图/LLM）捕获上下文——但**不 mock 被测的 driver 逻辑本身**，
    只替换 run_turn 这个外部协作者（它非本 task 契约；本 task 契约是 driver 的
    上下文设置）。捕获点：假 run_turn 内部读 is_interactive()/current_ruleset()。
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

    await driver_mod.drive_turn(
        web_state=web_state, session_id=session_id, text="hi",
        token=CancellationToken(),
    )
    assert captured["interactive"] is True
    # ruleset 应是 WebState 里为该 session 存的那个实例（跨 turn 复用）
    assert captured["ruleset"] is web_state.rulesets[session_id]


@pytest.mark.asyncio
async def test_drive_turn_reuses_ruleset_across_turns(monkeypatch, web_state_factory) -> None:
    """同 session 两 turn 复用同一 ruleset 实例（Allow session 跨 turn 生效前提）。"""
    from agent_lg.web import driver as driver_mod

    async def fake_run_turn(*args, **kwargs):
        return
        yield

    monkeypatch.setattr(driver_mod, "run_turn", fake_run_turn)
    web_state = web_state_factory()
    sid = "sess-reuse"
    web_state.channels[sid] = _CollectChannel()

    await driver_mod.drive_turn(web_state=web_state, session_id=sid, text="a", token=CancellationToken())
    rs1 = web_state.rulesets[sid]
    web_state.channels[sid] = _CollectChannel()  # 新 channel（新 turn）
    await driver_mod.drive_turn(web_state=web_state, session_id=sid, text="b", token=CancellationToken())
    assert web_state.rulesets[sid] is rs1
