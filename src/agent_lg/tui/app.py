"""AgentTuiApp：Textual 全屏应用 + run_tui 入口。

Textual 事件驱动取代 Repl.run() 主循环：Input.Submitted 起 turn worker，
worker 调 run_turn 喂 TuiEventSink。键盘：Ctrl+C 退出 / ESC 中止 / 回车发送。
"""

from __future__ import annotations

import asyncio
import argparse
import logging
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Footer, Input, Static
from textual.worker import Worker

from textual_autocomplete import AutoCompleteList

from agent_lg.cli.context_status import ContextStatus
from agent_lg.errors import AgentError
from agent_lg.runtime import CancellationToken, run_turn
from agent_lg.tui.completion import TuiAutoComplete, make_tui_candidates
from agent_lg.tui.event_sink import TuiEventSink
from agent_lg.tui.runtime import TuiRuntime, build_tui_runtime
from agent_lg.tui.slash_bridge import _TuiSlashConsole
from agent_lg.tui.widgets import UserMessage

_logger = logging.getLogger(__name__)


class AgentTuiApp(App):
    """agent-lg tui 全屏应用。满足 SlashContext Protocol。"""

    BINDINGS = [
        Binding("ctrl+c", "quit", "退出", priority=True),
        Binding("escape", "abort_turn", "中止"),
        Binding("up", "history_prev", "上条历史", show=False),
        Binding("down", "history_next", "下条历史", show=False),
    ]

    def __init__(self, runtime: TuiRuntime, autocomplete_root: Path | None = None) -> None:
        super().__init__()
        self._runtime = runtime
        self._autocomplete_root: Path = autocomplete_root if autocomplete_root is not None else Path.cwd()
        self._sink: TuiEventSink | None = None
        self._turn_worker: Worker | None = None
        self._token: CancellationToken | None = None
        # 本轮已发未应答的审批 request_id（cancel 清理用）。
        # ToolNode 并发工具调用可在同一 AI 消息里触发多个 permission_asked 事件；
        # _approval_queue 序列化展示（一次只显示一个模态），rid 仍全部进 set。
        self._pending_approval_ids: set[str] = set()
        # 待展示的审批请求队列（当前已有模态展示时后续入队，dismiss 后逐个弹出）。
        self._approval_queue: list = []  # list[ApprovalRequest]

        # ── 输入历史 ─────────────────────────────────────────────────────────
        self._history: list[str] = []
        self._history_idx: int | None = None

        # ── SlashContext 字段 ────────────────────────────────────────────────
        self.thread_id: str = runtime.thread_id
        self.settings = runtime.settings
        # NOTE: Textual.App already has an `app` property (returns self).
        # Store the CompiledStateGraph as _agent_app; expose via the `app`
        # property override below so that SlashContext sees `ctx.app` as the graph.
        self._agent_app = runtime.app
        self.recursion_config = runtime.recursion_config
        self.session_store = runtime.session_store
        self.llm = runtime.llm
        self._mcp_manager = runtime.mcp_manager
        self._skill_registry = runtime.skill_registry
        self._system_prompt_text: str = runtime.system_prompt_text
        self._tools_schema_text: str | None = runtime.tools_schema_text
        # 运行期可变快照字段
        self._last_input_tokens: int = 0
        self._last_transcript: list = []
        self._last_call_snapshot = None
        self._last_reply_snapshot = None
        self._resume_lock_stack = None
        # _resuming：apply_and_swap 运行期间置 True，防止新 turn 在 thread_id 切换前
        # 读到旧值写入错误 checkpoint slot（run_worker 并发执行 vs 同步 repl await 的差异）。
        self._resuming: bool = False
        # resume banner：run_tui 在 App 构造后设置（若 resume_loaded is not None）。
        # on_mount 检测到后打印到会话区。
        self._resume_banner: str | None = None
        # console 在 on_mount 里赋值（需要 DOM 里的 #log widget）。
        # 注意：不要在 __init__ 里 self.console = None — Textual 的 App.__init__
        # 已把 self.console 设成 rich Console；覆写会破坏 Textual 内部渲染。
        self._tui_console: _TuiSlashConsole | None = None

    # ── console property：桥接 Textual 内部 rich Console 和 SlashContext 要求 ────
    # Textual.App.__init__ 会 self.console = Console(...)，通过 setter 截获存为
    # _textual_console，不碰 Textual 内部渲染。on_mount 后 _tui_console 就绪，
    # getter 返回 _tui_console（SlashContext），渲染期间 Textual 也通过同一
    # 入口 ← _tui_console 代理到 _textual_console（见 slash_bridge.py 的
    # __getattr__），保证 .legacy_windows/.options/.render 等正常工作。

    @property  # type: ignore[override]
    def console(self):  # type: ignore[override]
        tc = self.__dict__.get("_tui_console")
        if tc is not None:
            return tc
        return self.__dict__.get("_textual_console")

    @console.setter
    def console(self, value) -> None:  # type: ignore[override]
        # Called by Textual App.__init__ with the rich Console.
        # Store separately so on_mount can later wire the tui proxy.
        self.__dict__["_textual_console"] = value

    # ── 属性映射 ──────────────────────────────────────────────────────────────
    # NOTE: Textual.App defines `app` as a property (returns active app from
    # context var). We do NOT override it — that would break Textual internals.
    # SlashContext requires `ctx.app` to be the CompiledStateGraph; the only
    # handler that accesses `repl.app` directly is _cmd_resume (Task 9, not yet
    # routed). All current routable handlers use repl._run_compact_now() or
    # other fields. Internal graph access uses self._agent_app directly.

    @property
    def _config(self) -> dict:
        """LangGraph thread config（_run_compact_now 需要）。"""
        return {"configurable": {"thread_id": self.thread_id}}

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield Input(id="prompt", placeholder="输入消息，回车发送")
        yield TuiAutoComplete(
            target="#prompt",
            candidates=make_tui_candidates(
                self._autocomplete_root, skill_registry=self._skill_registry
            ),
            prevent_default_enter=False,  # Enter 始终提交 Input；Tab 用于选补全项
        )
        yield Static("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        log = self.query_one("#log", VerticalScroll)
        self._sink = TuiEventSink(log)
        # Wire the slash console.  After this, self.console (via property) returns
        # _tui_console, which proxies unknown attrs to _textual_console so Textual's
        # rendering code (.legacy_windows/.options/.render etc.) keeps working.
        self._tui_console = _TuiSlashConsole(log, rich_console=self._textual_console)
        self.query_one("#prompt", Input).focus()
        # resume banner：run_tui 在启动时 resume 时设置，on_mount 后打印到会话区。
        if self._resume_banner is not None:
            assert self.console is not None
            self.console.print(self._resume_banner)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # 防重入：turn 忙时忽略新提交（slash dispatch 不受此限制，turn 是轻量 async）
        text = event.value.strip()
        if not text:
            return
        event.input.value = ""

        # ── 历史记录：所有输入（slash + 普通）都追加，重置 idx ────────────────
        self._history.append(text)
        self._history_idx = None

        # ── slash 路径 ────────────────────────────────────────────────────────
        if text.startswith("/"):
            # /debug：tui 无 renderer，拦截自理（含 /debug on / /debug off）
            if text.split()[0] == "/debug":
                assert self.console is not None
                parts = text.split()
                arg = parts[1] if len(parts) > 1 else None
                if arg == "on":
                    new = True
                elif arg == "off":
                    new = False
                elif arg is None:
                    new = not (self._sink._debug if self._sink else False)
                else:
                    self.console.print(
                        f"[red]/debug 参数无效：{arg}[/red]（用法：/debug [on|off]）"
                    )
                    return
                if self._sink is not None:
                    self._sink.set_debug(new)
                self.console.print(f"[dim]（debug = {'on' if new else 'off'}）[/dim]")
                return
            # /clear：tui 专属清理（通用 slash._cmd_clear 会访问 renderer_factory）
            if text.split()[0] == "/clear":
                self._handle_clear()
                return
            # /resume：弹 ResumeModal 选会话 → 热切 checkpointer + thread_id。
            if text.split()[0] == "/resume":
                self._handle_resume()
                return
            # skill 直触发：/<skillname> [args] 等价 /skill <name> args。
            # 内置命令优先（first in command_names() 时不当 skill）。
            from agent_lg.cli.slash import command_names
            first = text[1:].split()[0] if text[1:].split() else ""
            reg = self._skill_registry
            if (
                first
                and first not in command_names()
                and reg is not None
                and reg.has_user_invocable(first)
            ):
                # 忙/resume 中：拒绝，防止覆盖 _turn_worker 或写错 checkpoint slot。
                # 镜像普通 turn 路径的两个守卫（lines ~218-224）。
                if self._turn_worker is not None and self._turn_worker.is_running:
                    return
                if self._resuming:
                    assert self.console is not None
                    self.console.print("[dim]（resume 进行中，请稍候）[/dim]")
                    return
                from agent_lg.cli.slash_skill import build_skill_injection
                rest = text[1 + len(first):].strip()
                injected = build_skill_injection(reg.get(first), rest or None)
                # 镜像普通 turn 路径：不回显 skill body（太长），直接起 turn worker。
                self._turn_worker = self._run_turn(injected)
                return
            # 其余 slash 命令走 dispatch worker
            self._dispatch_slash(text)
            return

        # ── 普通 turn 路径 ────────────────────────────────────────────────────
        if self._turn_worker is not None and self._turn_worker.is_running:
            return
        # resume 进行中：apply_and_swap 尚未提交新 thread_id，拒绝新 turn 防止写错 slot。
        if self._resuming:
            assert self.console is not None
            self.console.print("[dim]（resume 进行中，请稍候）[/dim]")
            return
        log = self.query_one("#log", VerticalScroll)
        log.mount(UserMessage(text))
        log.anchor()
        self._turn_worker = self._run_turn(text)

    # ── /clear 拦截 ───────────────────────────────────────────────────────────

    def _handle_clear(self) -> None:
        log = self.query_one("#log", VerticalScroll)
        log.remove_children()
        self.thread_id = uuid4().hex
        assert self.console is not None
        self.console.print("[dim]（已清空对话）[/dim]")

    # ── /resume 处理 ──────────────────────────────────────────────────────────

    def _handle_resume(self) -> None:
        """/resume：archive 未开显 notice；否则弹 ResumeModal 选会话。"""
        from agent_lg.archive.store import NullSessionStore
        from agent_lg.tui.resume_modal import ResumeModal

        store = self.session_store
        if isinstance(store, NullSessionStore) or not self.settings.archive_enabled:
            assert self.console is not None
            self.console.print("[yellow]archive 未开，/resume 不可用[/yellow]")
            return
        entries = [e for e in store.list_sessions() if e.thread_id != self.thread_id]
        entries.sort(key=lambda e: e.updated_at, reverse=True)
        self.push_screen(ResumeModal(entries), callback=self._on_resume_pick)

    def _on_resume_pick(self, thread_id: str | None) -> None:
        """ResumeModal 回调：选中 thread_id → 热切（复用 repl _cmd_resume 异常安全序列）。

        _on_resume_pick 是同步回调（push_screen callback），但 apply_to_checkpointer
        是 async——用 self.run_worker(coro) 在 Textual 事件循环里跑。
        """
        if thread_id is None:
            return
        from agent_lg.archive.loader import load_for_resume
        from agent_lg.archive.paths import resolve_archive_dir
        from agent_lg.cli.resume import apply_to_checkpointer, format_resume_banner

        assert self.console is not None
        try:
            loaded = load_for_resume(resolve_archive_dir(self.settings), thread_id)
        except Exception as exc:  # noqa: BLE001
            self.console.print(f"[red]resume 失败:[/red] {exc}")
            return

        loaded_config = {"configurable": {"thread_id": loaded.thread_id}}

        # apply 是 async；在同步回调里用 run_worker 在 Textual 事件循环内跑。
        # Textual 8.2.8 run_worker 接受 coroutine（awaitable）。
        # _resuming 置 True 后在 finally 里无条件清零——防止 turn 在 thread_id
        # 切换完成前读旧值写入错误 checkpoint slot。
        async def _apply_and_swap() -> None:
            try:
                try:
                    await apply_to_checkpointer(self._agent_app, loaded, loaded_config)
                except Exception as exc:  # noqa: BLE001
                    # apply 失败：释放新锁，repl 状态不变（逐字对齐 repl _cmd_resume Step 2）
                    try:
                        loaded.lock_stack.close()
                    except Exception:
                        _logger.warning("release new resume lock failed on apply error", exc_info=True)
                    self.console.print(f"[red]resume 失败:[/red] {exc}")
                    return
                # 全部成功 → 锁切换 + 状态更新（逐字对齐 repl _cmd_resume Step 3）
                old = self._resume_lock_stack
                self._resume_lock_stack = loaded.lock_stack
                self.thread_id = loaded.thread_id
                # banner：单独 try/except，避免格式化异常让 flag 泄漏或状态无提示
                try:
                    self.console.print(format_resume_banner(loaded))
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("format_resume_banner 失败（已完成切换）", exc_info=True)
                    self.console.print(
                        f"[green]已切换到 {loaded.thread_id[:8]}[/green]"
                        f" [dim](banner 格式化失败: {exc})[/dim]"
                    )
                # 释放旧锁放最后（确保新状态已稳定）
                if old is not None:
                    try:
                        old.close()
                    except Exception:
                        _logger.warning("release old resume lock failed", exc_info=True)
            finally:
                self._resuming = False

        self._resuming = True
        self.run_worker(_apply_and_swap(), exclusive=False)

    # ── slash dispatch worker ─────────────────────────────────────────────────

    @work(exclusive=False, exit_on_error=False)
    async def _dispatch_slash(self, text: str) -> None:
        """在 Textual worker 里 await slash.dispatch(text, self)。"""
        from agent_lg.cli.slash import dispatch

        assert self.console is not None
        try:
            should_exit = await dispatch(text, self)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            _logger.exception("slash dispatch 异常")
            self.console.print(f"[red]slash 错误：{type(exc).__name__}: {exc}[/red]")
            return
        if should_exit:
            self.exit()

    # ── SlashContext.run_turn_text (/skill 桥) ─────────────────────────────────

    async def run_turn_text(self, text: str) -> None:
        """/skill 桥：把 text 作为一轮用户输入起 turn worker。

        dispatch 在 worker 里跑，不能再 await @work 方法（会死锁），
        所以直接 call_from_thread 确保 Textual 在 UI 线程里起 worker。
        实际上 dispatch 已经在 Textual worker（asyncio event loop）里运行，
        直接调用 _run_turn 即可——它是 @work 装饰的 async 方法，同步返回 Worker。
        """
        log = self.query_one("#log", VerticalScroll)
        log.mount(UserMessage(text))
        log.anchor()
        self._turn_worker = self._run_turn(text)

    # ── SlashContext._run_compact_now ─────────────────────────────────────────

    async def _run_compact_now(self) -> None:
        """手动触发上下文压缩（镜像 repl.py:_run_compact_now）。"""
        from agent_lg.compaction import compact_transcript
        from agent_lg.llm.client import DefaultLLMClient
        from agent_lg.llm.factory import resolve_client_protocol

        assert self.console is not None

        if self.llm is None:
            self.console.print("[red]压缩失败：llm 未初始化[/red]")
            return
        if self.settings is None:
            self.console.print("[red]压缩失败：settings 未初始化[/red]")
            return

        state = await self._agent_app.aget_state(self._config)
        transcript = state.values.get("transcript", [])
        if not transcript:
            self.console.print("[dim]transcript 为空，跳过压缩[/dim]")
            return

        self.console.print("[dim]正在压缩上下文…[/dim]")
        client = DefaultLLMClient(self.llm, provider=resolve_client_protocol(self.settings))
        try:
            new_parts, stats = await compact_transcript(
                transcript=transcript,
                client=client,
                tail_budget_tokens=self.settings.effective_tail_budget(),
                compact_threshold_tokens=self.settings.compact_threshold_tokens(),
                failure_streak_max=self.settings.compact_failure_streak_max,
                prior_streak=0,
                tail_candidate_turns=self.settings.tail_candidate_turns,
                summary_max_chars=self.settings.compact_summary_max_chars,
                tool_output_max_chars_for_llm=self.settings.tool_output_max_chars_for_llm,
                protected_tools_for_llm=frozenset(self.settings.protected_tools_for_llm),
                calibration=self.settings.token_estimate_calibration,
                trigger="manual",
            )
        except Exception as e:  # noqa: BLE001
            _logger.exception("compact_transcript 失败 (manual /compact, tui)")
            self.console.print(f"[red]压缩失败：{e}[/red]")
            return

        await self._agent_app.aupdate_state(
            self._config,
            {
                "transcript": new_parts,
                "compact_events": [stats.model_dump()],
                "compact_failure_streak": stats.streak_after,
            },
        )

        if stats.breaker_tripped:
            self.console.print(
                f"[red]Compact 已熔断 (连续失败 {stats.streak_after} 次)[/red]"
            )
        elif stats.noop and stats.noop_reason == "head_empty":
            self.console.print("[yellow]待压缩内容不足 (head_empty)，已跳过[/yellow]")
        elif stats.noop and stats.noop_reason == "tail_too_large":
            self.console.print("[yellow]末步超 budget (tail_too_large)，已跳过[/yellow]")
        else:
            self.console.print(
                f"[green]压缩完成：{stats.tokens_before:,} → {stats.tokens_after:,} tokens[/green]"
            )

    # ── Turn worker ───────────────────────────────────────────────────────────

    @work(exclusive=True, exit_on_error=False)
    async def _run_turn(self, text: str) -> None:
        assert self._sink is not None
        # ── 附件解析：@图/PDF → FilePart 列表，清理后文本 ────────────────────
        from agent_lg.cli.attachments import parse_attachments
        from agent_lg.errors import MediaError
        attachments: list = []
        try:
            text, attachments = parse_attachments(text, self._runtime.blob_store)
        except MediaError as exc:
            await self._mount_error(f"附件错误：{type(exc).__name__}: {exc}")
            return
        self._pending_approval_ids.clear()
        self._approval_queue.clear()
        self._token = CancellationToken()
        try:
            async for ev in run_turn(
                self._agent_app,
                text,
                thread_id=self.thread_id,
                token=self._token,
                attachments=attachments or None,
                session_store=self._runtime.session_store,
            ):
                if (
                    ev.get("event") == "on_custom_event"
                    and ev.get("name") == "permission_asked"
                ):
                    self._handle_permission_asked(ev)
                    continue
                await self._sink.handle(ev)
        except AgentError as exc:
            await self._mount_error(f"错误：{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 — 前端兜底，不崩 App
            _logger.exception("tui turn worker 异常")
            await self._mount_error(f"意外错误：{type(exc).__name__}: {exc}")
        finally:
            # 前端拥有流清理: 无论正常结束/异常/被 cancel(worker.cancel 硬中断),
            # 都停掉可能残留的 MarkdownStream(避免后台任务泄漏)。事件驱动的
            # _stop_stream 在 GeneratorExit/worker-cancel 路径拿不到
            # on_chat_model_end/on_cancelled, 所以清理不能只靠事件。
            # shield 保证 close_stream 即使在 CancelledError 传播中也能跑完。
            if self._sink is not None:
                try:
                    await asyncio.shield(self._sink.close_stream())
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            self._token = None
            # 刷新状态栏。用 BaseException 兜底：ESC-cancel 路径下 aget_state
            # 可抛 CancelledError（BaseException 子类，except Exception 漏捕），
            # 不能让它从 finally 逃出去（会掩盖原始异常上下文）。
            try:
                await self._refresh_status()
            except BaseException:  # noqa: BLE001 — CancelledError must not escape finally
                pass
            # 审批清理：turn 结束/被 cancel 时清未应答 pending + 拆孤儿模态 Screen。
            # discard 幂等（已 resolve 的无副作用）。gate 的 await fut finally 也会
            # discard（双保险）；tui 侧独有职责是拆 Screen（gate 不知道 tui 有 Screen）。
            # 队列里的 rid 已在收到事件时加入 _pending_approval_ids，随集合一同清理。
            from agent_lg.permissions.pending import get_pending
            for _rid in list(self._pending_approval_ids):
                get_pending().discard(_rid)
            self._pending_approval_ids.clear()
            self._approval_queue.clear()
            from agent_lg.tui.approval_modal import ApprovalModal
            while isinstance(self.screen, ApprovalModal):
                try:
                    self.pop_screen()
                except Exception:  # noqa: BLE001 — screen stack 边缘态容忍
                    break

    async def _mount_error(self, msg: str) -> None:
        log = self.query_one("#log", VerticalScroll)
        # msg 含动态异常文本（工具报错含文件内容/正则/代码 → 可能有 [ ] 等 rich
        # markup 元字符），escape 后再嵌进 [red] 装饰，避免 MarkupError 崩渲染。
        from rich.markup import escape as _esc
        await log.mount(Static(f"[red]{_esc(msg)}[/red]"))
        log.anchor()

    def _on_approval_reply(self, request_id: str, reply: object) -> None:
        """模态 dismiss 回调：resolve gate 的 Future（幂等由 pending 守卫）。

        reply 是 ApprovalReply（模态 dismiss 传出）。resolve 已有 future.done()
        守卫，重复/已 cancel 的静默丢弃。discard 无条件执行（无论 resolve 是否成功）。
        dismiss 后从队列弹出下一个待审批请求（序列化展示，防止模态堆叠）。
        """
        from agent_lg.permissions.models import ApprovalReply
        from agent_lg.permissions.pending import get_pending
        from agent_lg.tui.approval_modal import ApprovalModal
        if isinstance(reply, ApprovalReply):
            get_pending().resolve(request_id, reply)
        self._pending_approval_ids.discard(request_id)
        # 队列里还有待展示的请求 → 弹出并推屏（dismiss 已完成，screen stack 腾出）。
        if self._approval_queue:
            next_req = self._approval_queue.pop(0)

            def _next_cb(next_reply: object) -> None:
                self._on_approval_reply(next_req.request_id, next_reply)

            self.push_screen(ApprovalModal(next_req), callback=_next_cb)

    def _handle_permission_asked(self, ev: dict) -> None:
        """permission_asked 事件 → 弹审批模态；字段缺失则 fail-safe deny。

        ToolNode 并发工具调用可在同一 AI 消息里触发多个 permission_asked 事件。
        若当前已有模态展示，新请求入队而非二次 push_screen（防止模态堆叠）。
        dismiss 回调 _on_approval_reply 负责逐个弹出队列。
        """
        from agent_lg.permissions.models import ApprovalReply, ApprovalRequest
        from agent_lg.permissions.pending import get_pending
        from agent_lg.tui.approval_modal import ApprovalModal

        data = ev.get("data") or {}
        try:
            req = ApprovalRequest(**data)
        except Exception:  # noqa: BLE001 — 字段缺失/类型错 → fail-safe deny
            rid = data.get("request_id")
            if rid:
                get_pending().resolve(rid, ApprovalReply(decision="deny"))
            _logger.warning("permission_asked 字段缺失,fail-safe deny: %s", data)
            return

        self._pending_approval_ids.add(req.request_id)

        if isinstance(self.screen, ApprovalModal):
            # 已有模态展示 → 入队，等当前模态 dismiss 后由 _on_approval_reply 弹出。
            self._approval_queue.append(req)
            return

        def _cb(reply: object) -> None:
            self._on_approval_reply(req.request_id, reply)

        self.push_screen(ApprovalModal(req), callback=_cb)

    def action_abort_turn(self) -> None:
        """ESC：中止当前 turn（不退出 App）。"""
        if self._token is not None:
            self._token.cancel()
        if self._turn_worker is not None and self._turn_worker.is_running:
            self._turn_worker.cancel()

    def _is_autocomplete_open(self) -> bool:
        """AutoCompleteList overlay 是否正在展开（显示候选）。

        判定机制（已实测验证）：
          AutoCompleteList 内部用 is_on_screen 表示 overlay 是否可见——
          dropdown 关闭时 region.size == (0,0)、is_on_screen == False；
          dropdown 展开时 is_on_screen == True。
          display/visible 属性始终为 True（DOMNode 继承），不可用作判断。
        """
        acl_list = self.query(AutoCompleteList)
        if not acl_list:
            return False
        return acl_list.first().is_on_screen

    def action_history_prev(self) -> None:
        """Up 键：overlay 关闭时翻向旧历史。"""
        if self._is_autocomplete_open():
            # 让 textual-autocomplete 自己的 binding 处理 up（导航候选）
            return
        if not self._history:
            return
        prompt = self.query_one("#prompt", Input)
        if self._history_idx is None:
            self._history_idx = len(self._history) - 1
        elif self._history_idx > 0:
            self._history_idx -= 1
        prompt.value = self._history[self._history_idx]
        prompt.cursor_position = len(prompt.value)

    def action_history_next(self) -> None:
        """Down 键：overlay 关闭时翻向新历史；超出末端清空输入框。"""
        if self._is_autocomplete_open():
            return
        if self._history_idx is None:
            return
        prompt = self.query_one("#prompt", Input)
        if self._history_idx < len(self._history) - 1:
            self._history_idx += 1
            prompt.value = self._history[self._history_idx]
            prompt.cursor_position = len(prompt.value)
        else:
            # 超出末端 → 空输入，重置 idx
            self._history_idx = None
            prompt.value = ""

    async def _refresh_status(self) -> None:
        """从 graph state 读 last_input_tokens，更新底部状态栏。

        失败兜底：state 没准备好 → 保持旧文本，不抛（UI 刷新失败不崩 App）。
        """
        try:
            state = await self._agent_app.aget_state(self._config)
            used = state.values.get("last_input_tokens", 0)
            if not isinstance(used, int) or used < 0:
                used = 0
            total = self.settings.effective_context_window()
            threshold = self.settings.compact_threshold_tokens()
            cs = ContextStatus(
                used_tokens=used,
                total_tokens=total,
                threshold_tokens=threshold,
                precision="real" if used > 0 else "chars",
            )
            pct = cs.percent
            status_text = f"{pct:.1f}% ({used:,} / {total:,})"
            self.query_one("#status", Static).update(status_text)
        except Exception:  # noqa: BLE001 — UI 刷新失败容忍
            _logger.debug("_refresh_status 失败（忽略）")


async def run_tui(args: argparse.Namespace) -> None:
    """tui 入口协程：装配 runtime + 起 Textual App。

    生命周期顺序（镜像 repl.py）：
      1. MCP manager 构造 + start（build_tui_runtime 前）
      2. resume flag 解析（resolve_by_* 只做 I/O，不依赖 graph）
      3. build_tui_runtime（传入已 start 的 mcp_manager）
      4. apply_to_checkpointer（resume 灌 checkpointer）
      5. App.run_async（Textual 事件循环）
      6. finally: mcp_manager.stop
    """
    load_dotenv()
    from agent_lg.config.settings import get_settings
    from agent_lg.mcp import McpManager
    from agent_lg.permissions.context import set_permission_context

    settings = get_settings()
    # 审批 UI 已就绪（ApprovalModal）：交互式权限上下文，敏感工具挂起弹模态等人。
    # 会话 Ruleset 走 context.py 惰性 current_ruleset()（对齐 repl，不显式传）。
    set_permission_context(interactive=True)

    # ── MCP 生命周期：构造 + start（在 build_tui_runtime 之前）─────────────
    mcp_manager: McpManager | None = None
    mcp_disabled = getattr(args, "no_mcp", False) or not settings.mcp_enabled
    if not mcp_disabled:
        cli_path = getattr(args, "mcp_config", None)
        mcp_manager = McpManager(settings=settings, cli_config_path=cli_path)
        await mcp_manager.start()

    try:
        # ── resume flag 解析（在 build 前跑，只做 archive I/O）────────────
        from agent_lg.cli.resume import (
            apply_to_checkpointer,
            format_resume_banner,
            resolve_by_picker,
            resolve_by_prefix,
            resolve_latest,
        )
        from agent_lg.errors import ResumeError, SessionLockError
        from agent_lg.tui.runtime import _build_session_store
        from rich.console import Console as RichConsole

        _want_resume = getattr(args, "resume", None) is not None or getattr(
            args, "continue_last", False
        )
        resume_loaded = None
        # 用临时 rich console 在 Textual 启动前输出警告（Textual App 还没起）
        _boot_console = RichConsole()
        if _want_resume and not settings.archive_enabled:
            _boot_console.print(
                "[yellow]archive disabled (AGENT_LG_ARCHIVE_ENABLED=false),"
                " resume unavailable — starting new session[/yellow]"
            )
        elif _want_resume:
            session_store = _build_session_store(settings)
            try:
                if getattr(args, "resume", None) is not None:
                    if args.resume == "":
                        resume_loaded = await resolve_by_picker(session_store, _boot_console)
                    else:
                        resume_loaded = resolve_by_prefix(session_store, args.resume)
                elif getattr(args, "continue_last", False):
                    resume_loaded = resolve_latest(session_store)
                    if resume_loaded is None:
                        _boot_console.print("[dim]no previous session, starting new[/dim]")
            except (ResumeError, SessionLockError, FileNotFoundError) as exc:
                _boot_console.print(f"[red]resume 失败:[/red] {exc}")
                import sys
                sys.exit(1)

        # ── 装配 runtime（传入已 start 的 mcp_manager）──────────────────────
        # holder 模式：与 repl 对称——app 在下面才构造，snapshot sink 需在
        # build_tui_runtime 时注入。闭包读 app_holder，App 赋值后自然生效。
        app_holder: dict[str, "AgentTuiApp | None"] = {"app": None}

        def _call_snapshot_sink(msgs: list) -> None:
            a = app_holder["app"]
            if a is not None:
                a._last_call_snapshot = list(msgs)

        def _reply_snapshot_sink(reply: object) -> None:
            a = app_holder["app"]
            if a is not None:
                a._last_reply_snapshot = reply

        runtime = await build_tui_runtime(
            settings,
            mcp_manager=mcp_manager,
            on_call_snapshot=_call_snapshot_sink,
            on_reply_snapshot=_reply_snapshot_sink,
        )

        # ── resume 灌 checkpointer（runtime.app 已装配）─────────────────────
        if resume_loaded is not None:
            resume_config = {"configurable": {"thread_id": resume_loaded.thread_id}}
            await apply_to_checkpointer(runtime.app, resume_loaded, resume_config)
            # 让 thread_id 和 runtime 对齐（App 将从 TuiRuntime.thread_id 初始化）
            import dataclasses
            runtime = dataclasses.replace(runtime, thread_id=resume_loaded.thread_id)

        app = AgentTuiApp(runtime)
        # holder 指向已构造的 App，使 snapshot sink 闭包写入正确实例
        app_holder["app"] = app

        # ── resume banner：App 起来后在会话区展示 ───────────────────────────
        # Textual on_mount 里显示 resume banner（via _resume_banner 字段）
        if resume_loaded is not None:
            app._resume_banner = format_resume_banner(resume_loaded)

        await app.run_async()
    finally:
        if mcp_manager is not None:
            await mcp_manager.stop()
