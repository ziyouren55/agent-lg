"""審批集成：真 gate + 真 pending + fake LLM + 真 App，验挂起→模态→resolve 整链。

穿真 gate（不 mock check_permission）——被测契约是
"gate 挂起 → ApprovalModal → 按键 → resolve → gate 放行/拒绝"整链。

fake LLM 吐一个命中 is_sensitive 的 run_shell 调用（tests 1 & 2）：
  command="rm -rf <unique> && touch <unique>"
  → defaults.is_sensitive 命中 "rm -rf" → evaluate 返回 "ask"（safety 路径）
  → gate suspend → permission_asked event → _handle_permission_asked → ApprovalModal
  → allow：touch 真执行，marker_path 存在（文件系统证据）
  → deny：touch 不执行，marker_path 不存在（文件系统证据）

装配模式：参照 test_tui_turn.py 的真 build_react_graph + wrap_tool 路径
（build_tui_runtime 走 build_agent_runtime → assemble_tools → wrap_tools，
 含真 run_shell；为测试聚焦 + 快速执行，直接用 build_react_graph + wrap_tool 小装配）。

红线遵守：
① 不 mock check_permission / gate / pending / ApprovalModal。
② fake 只在两层：(a) fake LLM（外部协作者，脚本化发 run_shell tool_call）；
   (b) Textual pilot.press 模拟键盘（真实用户操作路径）。
③ 无 @pytest.mark.e2e，无真 LLM / 真网络，默认 uv run pytest 可跑。
"""

from __future__ import annotations

import asyncio
import tempfile
import os
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langgraph.checkpoint.memory import MemorySaver

from agent_lg.config.settings import Settings
from agent_lg.graphs.react import build_react_graph
from agent_lg.media.blob import FileBlobStore
from agent_lg.permissions.context import set_permission_context
from agent_lg.permissions.pending import get_pending
from agent_lg.permissions.rules import Ruleset
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.archive.store import NullSessionStore
from agent_lg.tools.shell import run_shell
from agent_lg.tools.wrap import wrap_tool
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.approval_modal import ApprovalModal
from agent_lg.tui.runtime import TuiRuntime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
        permission_enabled=True,
    )


class _ShellCallLLM(FakeMessagesListChatModel):
    """两阶段 fake LLM：第一次 → run_shell tool_call，第二次 → 最终文本。

    command 由调用方传入；含 "rm -rf" 时 is_sensitive 命中 → gate ask → 挂起。
    tool_call_id 每次生成唯一，避免 ToolNode id 碰撞。
    """

    _call_idx: int = 0

    def __init__(self, command: str, **kwargs: Any) -> None:
        super().__init__(responses=[AIMessage(content="placeholder")], **kwargs)
        object.__setattr__(self, "_command", command)
        object.__setattr__(self, "_call_idx", 0)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        idx = object.__getattribute__(self, "_call_idx")
        object.__setattr__(self, "_call_idx", idx + 1)
        command = object.__getattribute__(self, "_command")
        if idx == 0:
            reply = AIMessage(
                content="",
                tool_calls=[{
                    "id": f"call_shell_{uuid4().hex[:8]}",
                    "name": "run_shell",
                    "args": {"command": command},
                }],
            )
        else:
            reply = AIMessage(content="完成。")
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, *args: Any, **kwargs: Any) -> "_ShellCallLLM":  # type: ignore[override]
        return self


def _build_tui_runtime(llm: _ShellCallLLM, tmp_dir: str) -> TuiRuntime:
    """最小装配：真 run_shell + wrap_tool(真 gate) + InMemorySaver + fake LLM。"""
    settings = _settings()
    wrapped = [wrap_tool(run_shell, timeout=10.0)]
    graph = build_react_graph(
        llm,
        wrapped,
        checkpointer=MemorySaver(serde=make_repl_serde()),
    )
    return TuiRuntime(
        app=graph,
        thread_id=uuid4().hex,
        settings=settings,
        blob_store=FileBlobStore(os.path.join(tmp_dir, "blobs")),
        llm=llm,
        session_store=NullSessionStore(),
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text="",
        tools_schema_text=None,
    )


async def _wait_for_modal(app: AgentTuiApp, pilot, *, timeout: float = 5.0) -> bool:
    """等待 app.screen 变成 ApprovalModal；返回 True 表示出现，False 表示超时。"""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        await pilot.pause(0.05)
        if isinstance(app.screen, ApprovalModal):
            return True
    return False


async def _wait_for_turn_done(app: AgentTuiApp, pilot, *, timeout: float = 10.0) -> bool:
    """等待 _run_turn worker 结束（_token 变 None）。"""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        await pilot.pause(0.05)
        if app._token is None:
            return True
    return False


# ---------------------------------------------------------------------------
# 全局 fixture：每测试前后清 PendingApprovals，防跨测污染
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_pending():
    get_pending()._pending.clear()
    yield
    get_pending()._pending.clear()


# ---------------------------------------------------------------------------
# 测试 1：按 1 → gate allow → 工具执行
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_approve_once_lets_tool_run(monkeypatch) -> None:
    """interactive=True + run_shell(rm -rf ... && touch ...) → ApprovalModal 出现 →
    按 1 → gate allow → 工具真执行 → 文件系统 marker 被创建。

    命令设计：`rm -rf <unique> && touch <unique>`
      - "rm -rf" 触发 is_sensitive → gate ask → 弹模态（safety 路径）。
      - 若允许执行，touch 在 marker_path 留下可观测的文件。
      - 若被拒/未执行，marker_path 不存在。

    断言：
      - app.screen 在 turn 进行中变成 ApprovalModal（gate 挂起了）。
      - 按 1 后 modal 消失（dismiss → resolve allow）。
      - turn 结束（_token=None）且没有残留 pending。
      - marker_path 存在（工具真执行的文件系统证据）。
    """
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_API_PROVIDER", "openai")

    ruleset = Ruleset()
    set_permission_context(interactive=True, ruleset=ruleset)

    marker_path = f"/tmp/agent-lg-approve-test-{uuid4().hex[:12]}"
    # command 含 "rm -rf" → is_sensitive 命中；touch 创建 marker（若执行）
    marker_command = f"rm -rf {marker_path} && touch {marker_path}"

    try:
        with tempfile.TemporaryDirectory() as tmp:
            llm = _ShellCallLLM(command=marker_command)
            rt = _build_tui_runtime(llm, tmp)
            app = AgentTuiApp(rt)

            async with app.run_test(size=(120, 40)) as pilot:
                # 提交一轮（触发 fake LLM → run_shell tool_call → gate ask → 挂起）
                app.query_one("#prompt").value = "run something dangerous"
                await pilot.press("enter")

                # 等 ApprovalModal 出现
                appeared = await _wait_for_modal(app, pilot, timeout=5.0)
                assert appeared, (
                    "ApprovalModal 应在 interactive=True 下因 rm -rf 命中 is_sensitive 而出现，"
                    f"实际 screen: {type(app.screen).__name__}"
                )
                assert isinstance(app.screen, ApprovalModal)

                # 按 1 → 允许一次
                await pilot.press("1")
                await pilot.pause(0.1)

                # modal 应已 dismiss（screen 恢复到主 screen）
                assert not isinstance(app.screen, ApprovalModal), (
                    "按 1 后 ApprovalModal 应已 dismiss"
                )

                # 等 turn 结束
                done = await _wait_for_turn_done(app, pilot, timeout=10.0)
                assert done, "turn worker 应在 allow 后正常结束"

                # gate 已 resolve，无残留 pending
                assert not get_pending()._pending, (
                    f"turn 结束后不应有残留 pending，仍有: {list(get_pending()._pending)}"
                )

                # 文件系统证据：allow → 工具真执行 → touch 创建了 marker_path
                assert os.path.exists(marker_path), (
                    f"allow 后工具应真执行，marker_path={marker_path!r} 应被 touch 创建，"
                    "但文件不存在（工具可能未执行）"
                )
    finally:
        # 清理 marker（无论测试通过/失败）
        if os.path.exists(marker_path):
            os.remove(marker_path)


# ---------------------------------------------------------------------------
# 测试 2：按 3 → gate deny → 工具不执行
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deny_blocks_tool(monkeypatch) -> None:
    """interactive=True + run_shell(rm -rf ... && touch ...) → ApprovalModal →
    按 3 → gate deny → wrap._runner raise ToolError → 工具未执行。

    命令设计：`rm -rf <unique> && touch <unique>`
      - "rm -rf" 触发 is_sensitive → gate ask → 弹模态（safety 路径）。
      - 若拒绝执行，touch 不会运行，marker_path 不存在。
      - 若（错误地）允许执行，marker_path 会存在，断言失败。

    断言：
      - ApprovalModal 出现。
      - 按 3 后 modal 消失（dismiss → resolve deny）。
      - turn 结束后无残留 pending。
      - marker_path 不存在（工具未执行的文件系统证据）。
      - ruleset 没有 allow 规则（deny 不写规则）。
    """
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_API_PROVIDER", "openai")

    ruleset = Ruleset()
    set_permission_context(interactive=True, ruleset=ruleset)

    marker_path = f"/tmp/agent-lg-deny-test-{uuid4().hex[:12]}"
    marker_command = f"rm -rf {marker_path} && touch {marker_path}"

    try:
        with tempfile.TemporaryDirectory() as tmp:
            llm = _ShellCallLLM(command=marker_command)
            rt = _build_tui_runtime(llm, tmp)
            app = AgentTuiApp(rt)

            async with app.run_test(size=(120, 40)) as pilot:
                app.query_one("#prompt").value = "run something dangerous"
                await pilot.press("enter")

                appeared = await _wait_for_modal(app, pilot, timeout=5.0)
                assert appeared, (
                    "ApprovalModal 应出现，"
                    f"实际 screen: {type(app.screen).__name__}"
                )

                # 按 3 → 拒绝
                await pilot.press("3")
                await pilot.pause(0.1)

                assert not isinstance(app.screen, ApprovalModal), (
                    "按 3 后 ApprovalModal 应已 dismiss"
                )

                done = await _wait_for_turn_done(app, pilot, timeout=10.0)
                assert done, "turn worker 应在 deny 后正常结束"

                assert not get_pending()._pending, (
                    f"turn 结束后不应有残留 pending，仍有: {list(get_pending()._pending)}"
                )

                # 文件系统证据：deny → 工具未执行 → touch 未运行 → marker_path 不存在
                assert not os.path.exists(marker_path), (
                    f"deny 后工具不应执行，marker_path={marker_path!r} 不应存在，"
                    "但文件已存在（工具被错误地执行了）"
                )

                # deny 不向 ruleset 写 allow 规则
                assert not ruleset.by_tool("run_shell", "allow"), (
                    "deny 不应向 ruleset 写 allow 规则"
                )
    finally:
        # 清理 marker（防御性清理，deny 路径下通常不存在）
        if os.path.exists(marker_path):
            os.remove(marker_path)


# ---------------------------------------------------------------------------
# 测试 3：按 2 → session-always → 第二次同工具不弹模态
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_always_skips_second_modal(monkeypatch) -> None:
    """interactive=True → 第一次 run_shell(rm -rf) → ApprovalModal → 按 2 →
    Ruleset 加 session allow 规则 → 同 session 第二次同工具不弹模态。

    关键：两 turn 共享同一 Ruleset 实例（session 级），第一 turn 按 2 写入
    allow 规则后，第二 turn gate evaluate 步骤 5（by_tool allow）直接放行——
    但 is_sensitive 优先级最高（步骤 1），会再次强制 ask：
      evaluate 顺序：1.safety → 5.session_allow
      safety_fn 命中 → 返回 "ask"（不可绕过）

    注意：is_sensitive 里 safety 优先于 session_allow（evaluate 步骤 1 > 步骤 5）。
    因此 "rm -rf" 命令即使有 session allow 规则，仍然会被 safety 拦截并再次 ask。

    所以测试 3 改用不含敏感子串的 run_shell 命令（"echo session_ok"）：
      - 第一次：默认档 run_shell → _DEFAULT_ASK → ask → 弹模态 → 按 2 → session allow
      - 第二次：session_allow 规则存在 → evaluate 步骤 5 allow → 不弹模态
    这样才能真正测出 session-always 绕过默认 ask 的语义。
    """
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_API_PROVIDER", "openai")

    # 两 turn 共享同一 Ruleset（模拟同一会话）
    ruleset = Ruleset()
    set_permission_context(interactive=True, ruleset=ruleset)

    # 使用不触发 is_sensitive 的命令：只经过 _DEFAULT_ASK 路径
    safe_command = "echo session_ok"

    with tempfile.TemporaryDirectory() as tmp:
        # ── Turn 1：弹模态 → 按 2 ──────────────────────────────────────────
        llm1 = _ShellCallLLM(command=safe_command)
        rt1 = _build_tui_runtime(llm1, tmp)
        app1 = AgentTuiApp(rt1)

        async with app1.run_test(size=(120, 40)) as pilot1:
            app1.query_one("#prompt").value = "turn 1"
            await pilot1.press("enter")

            appeared = await _wait_for_modal(app1, pilot1, timeout=5.0)
            assert appeared, (
                "第一 turn：ApprovalModal 应出现（run_shell 走 _DEFAULT_ASK）"
                f"实际 screen: {type(app1.screen).__name__}"
            )

            # 按 2 → 本会话允许 → gate 加 allow 规则到 ruleset
            await pilot1.press("2")
            await pilot1.pause(0.1)

            assert not isinstance(app1.screen, ApprovalModal), (
                "按 2 后 ApprovalModal 应已 dismiss"
            )

            done1 = await _wait_for_turn_done(app1, pilot1, timeout=10.0)
            assert done1, "turn 1 worker 应正常结束"

        # 断言 ruleset 已加 allow 规则
        assert ruleset.by_tool("run_shell", "allow"), (
            "按 2（session allow）后 ruleset 应含 run_shell allow 规则"
        )

        # ── Turn 2：同会话同工具，session allow 规则存在 → 不弹模态 ──────────
        # 新 App + 新 LLM（reset _call_idx）。session-always の语义由共享 Ruleset
        # 实例承载（ContextVar 里同一对象），与 graph thread_id / checkpointer 无关。
        llm2 = _ShellCallLLM(command=safe_command)
        rt2 = _build_tui_runtime(llm2, tmp)
        # 重新 set_permission_context 以确保新 App 的 worker 拿到同一 ruleset 实例
        set_permission_context(interactive=True, ruleset=ruleset)

        app2 = AgentTuiApp(rt2)

        async with app2.run_test(size=(120, 40)) as pilot2:
            app2.query_one("#prompt").value = "turn 2"
            await pilot2.press("enter")

            # 给足够时间让 turn 跑（若弹模态会挂在 gate，turn 不会结束）
            done2 = await _wait_for_turn_done(app2, pilot2, timeout=10.0)
            assert done2, (
                "turn 2 worker 应正常结束（session allow 规则存在，gate 直接放行）"
            )

            # turn 2 期间不应弹出 ApprovalModal
            # 若 gate 挂起，_token 不会变 None（turn 不结束），done2 断言已捕获。
            # 这里额外确认当前 screen 不是 ApprovalModal。
            assert not isinstance(app2.screen, ApprovalModal), (
                "session allow 规则已存在，turn 2 不应再弹 ApprovalModal"
            )

            # turn 2 的 LLM 也被调用了 2 次（tool_call + 最终回复），说明工具真执行
            call_count2 = object.__getattribute__(llm2, "_call_idx")
            assert call_count2 == 2, (
                f"session allow 放行后工具应真执行，LLM 应被调用 2 次，实际: {call_count2}"
            )
