# src/agent_lg/cli/repl.py
"""REPL 模式：跨轮记忆走 LangGraph InMemorySaver + thread_id (UUID)。

输入与取消信号都从 InputSource Protocol 拿，REPL 主循环不再直接关心
prompt_toolkit / SIGINT —— 这些细节都封在 StdinInputSource 里。

Ctrl+C 处理（StdinInputSource 实现里）：
- 任务执行期：sigint handler set source.cancel_event，REPL 主循环 await
  到后调 _request_cancel 集中点（同时 cancel token + task）
- 空闲提示符：sigint handler 走默认 KI，prompt_async 抛出后走 1 秒双击
  窗口；单击只提示，防误触
- Ctrl+D：显式 EOFError，直接 bye
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.panel import Panel

from agent_lg.cli.completion import ReplCompleter
from agent_lg.cli.context_status import ContextStatus, format_toolbar
from agent_lg.cli.input_source import InputSource
from agent_lg.cli.render import Renderer, RendererFactory, default_renderer_factory
from agent_lg.cli.slash import dispatch
from agent_lg.cli.stdin_source import StdinInputSource
from agent_lg.cli.subagent_assembly import assemble_subagent_tool
from agent_lg.config.settings import Settings
from agent_lg.errors import AgentError
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.llm.client import DefaultLLMClient
from agent_lg.llm.factory import resolve_client_protocol
from agent_lg.runtime import CancellationToken, run_turn
from agent_lg.mcp import McpManager
from agent_lg.tools.assembly import assemble_tools
from agent_lg.compaction import compact_transcript
from agent_lg.compaction.estimate import build_tools_schema_text, estimate_tokens
from langchain_core.tools import BaseTool
from agent_lg.transcript import ToolResult, Transcript
from agent_lg.utils.event_log import EventLogSink, open_session
from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT
from agent_lg.archive.loader import LoadedSession
from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.archive.store import JsonlSessionStore, NullSessionStore, SessionStore
from agent_lg.media.blob import BlobStore, FileBlobStore

if TYPE_CHECKING:
    from agent_lg.skills import SkillRegistry  # 注解用，运行时不 import 避免循环
    from agent_lg.memory.assembly import MemoryComponents

_logger = logging.getLogger(__name__)

DOUBLE_INTERRUPT_WINDOW_SEC = 1.0


def _build_session_store(settings: Any) -> SessionStore:
    """按 archive_enabled 选实现: enabled → Jsonl(resolve_archive_dir), 否则 Null。"""
    if getattr(settings, "archive_enabled", False):
        return JsonlSessionStore(resolve_archive_dir(settings))
    return NullSessionStore()


class Repl:
    def __init__(
        self,
        app: CompiledStateGraph,
        console: Console,
        renderer_factory: RendererFactory,
        source: InputSource,
        *,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        mcp_manager: McpManager | None = None,
        resume_from: LoadedSession | None = None,       # resume: 从已有 session 恢复
        session_store: SessionStore | None = None,      # /resume slash 命令需要在 REPL 内查 archive
        blob_store: BlobStore | None = None,            # 媒体 blob 存储, _run_turn parse_attachments 用
        skill_registry: SkillRegistry | None = None,   # /skill slash 命令复用，避免二次 discover
        memory_components: MemoryComponents | None = None,  # B6: 记忆子系统四件套（可选）
    ) -> None:
        self._mcp_manager = mcp_manager
        self._skill_registry = skill_registry
        self._memory_components = memory_components  # B6: None → no-op, flags-off
        self.app = app
        self.console = console
        self.renderer_factory = renderer_factory
        self.renderer: Renderer = renderer_factory()
        self.source = source
        self.llm = llm
        self.settings = settings
        # resume: 恢复会话时复用已有 thread_id，否则生成新 uuid
        if resume_from is not None:
            self.thread_id = resume_from.thread_id
            self._resume_pending: LoadedSession | None = resume_from
            self._resume_lock_stack: ExitStack | None = resume_from.lock_stack
        else:
            self.thread_id = uuid4().hex
            self._resume_pending = None
            self._resume_lock_stack = None
        # /resume slash 命令需要在 REPL 内查 archive
        self.session_store: SessionStore = session_store if session_store is not None else NullSessionStore()
        # 媒体 blob 存储: 装配层构造并注入, _run_turn 的 parse_attachments 用。
        # 单一实例贯穿装配/图/附件解析, 避免多份实例 (若 FileBlobStore 将来加缓存则一致)。
        self.blob_store: BlobStore | None = blob_store
        # spec §4.1: REPL 运行时态, /clear 不重置, REPL 重启回 .env
        from agent_lg.runtime.recursion import PRESETS, RuntimeRecursionConfig
        if settings is not None:
            self.recursion_config = RuntimeRecursionConfig.from_settings(settings)
        else:
            # 测试场景兜底:settings=None 时给 default preset
            self.recursion_config = RuntimeRecursionConfig(**PRESETS["default"])
        self._last_interrupt_at = 0.0
        # 双击 Ctrl+C 退出走 flag + return 路径,不 raise SystemExit。
        # 历史原因:SystemExit 从 Repl.run 冒到 asyncio 顶层时会激活外层
        # cancel scope,让 run_repl 的 `finally: await mcp_manager.stop()`
        # 内部 AsyncExitStack.aclose() 撞 anyio task-affinity 契约
        # ("cancel scope that isn't the current tasks's current cancel scope")。
        # 改成 flag: _handle_idle_interrupt 双击时置 True,主循环检测后 return
        # —— 与 Ctrl+D / /exit 已在用的正常 return 路径对齐,asyncio 无 cancel
        # 传播,stop() 里 anyio scope 关得干净。
        # (2026-07-14 更新:形态① lifecycle task 落地后 stop() 的 aclose 已在各
        #  _lifecycle task 内、与外层 cancel 隔离,不再撞 anyio scope;此处仍保留
        #  flag 路径,因它同时保证 renderer 收尾等干净 return 语义。)
        self._should_exit = False
        # 启动时建 sink，整个 session 共享（一次启动一个日志文件）
        if settings is not None:
            self._sink: EventLogSink = open_session(
                log_dir=settings.log_dir,
                enabled=settings.log_enabled,
                max_files=settings.log_max_files,
            )
        else:
            self._sink = EventLogSink(enabled=False)
        # 当前 turn 的 task。方案三(2026-07-07)前 sigint handler 通过
        # has_current_turn closure 读它区分空闲/任务期;方案三后 handler
        # 一律 set cancel_event,该字段现在只给 _request_cancel 与 bottom_toolbar
        # (读 context_status 那条链)用。
        self._current_turn_task: asyncio.Task[Any] | None = None
        self._current_token: CancellationToken | None = None
        # bottom_toolbar 数据快照: 每个 turn 结束后从 state 读 last_input_tokens
        # 写进来; toolbar callable 同步读这个字段 (pt bottom_toolbar 是 sync 协议).
        # 首轮显 0 占比 (用户决策),所以默认 0 不要 None.
        self._last_input_tokens: int = 0
        # 同时缓存 transcript 列表,在 last_input_tokens=0 (provider 不返 usage)
        # 时走 estimate_tokens(transcript, calibration=...) 降级估算,精度由 tiktoken 路径决定,
        # 避免 toolbar 骗人地显 0%.
        # list 浅引用就够 — _refresh_context_status 每次重新指过去, REPL
        # 主循环不会同时改 state.
        self._last_transcript: list[Any] = []
        # /context 命令用:DefaultLLMClient.call 把真实发出的 full messages 回调到这里。
        # 这是经过 prune → derive_for_llm → prepare_messages → prepend system 的完整视图。
        # None 表示本 session 还没有发过任何 call。
        self._last_call_snapshot: list[Any] | None = None
        # /context 命令用:DefaultLLMClient.call 在 ainvoke 之后把 LLM 回复 AIMessage 回调到这里。
        # 与 _last_call_snapshot 配对 — 前者拍"即将发出",后者拍"刚收到",拼起来 = 完整来回。
        # 单独存一份是因为快照在 call_llm 节点入口拍,reply 在节点出口才有,
        # 同一个 turn 内最后一次 call_llm 的 reply 永远来不及进 transcript 喂给下次拍照。
        self._last_reply_snapshot: Any | None = None
        # 与图工厂用同一份 build_tools_schema_text —— 保证 context_status 里的
        # 估算口径与压缩链路一致。tools=None 时 text=None,行为等同"不含 tools schema"。
        self._tools_schema_text: str | None = build_tools_schema_text(tools)
        # 缓存 system prompt 文本——与图工厂走相同的 fallback 逻辑。
        # None → DEFAULT_REACT_SYSTEM_PROMPT(与 build_react_graph 的 prompt_text 口径一致)。
        self._system_prompt_text: str = system_prompt or DEFAULT_REACT_SYSTEM_PROMPT

    @property
    def config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    def context_status(self) -> ContextStatus:
        """REPL bottom_toolbar 数据源 — 同步读最近一轮的 token 快照。

        三档 precision:
        - 'real'      — last_input_tokens > 0,直接用真值 (LLM 回报)
        - 'tokenizer' — last_input_tokens=0 + transcript 非空,走 estimate_tokens
                        (含 tools_schema_text) 的 tiktoken 路径
        - 'chars'     — 同上但 tiktoken 不可用,走 chars/4 兜底
        - 首轮 (无 transcript) → precision='real', used=0 (诚实)

        settings.debug_force_tokenizer_estimate=True 时跳过 real 路径,强制走
        estimate_tokens,用于验证 tokenizer 估算精度 vs LLM 真值。此时估算里
        已经含 tools_schema_text(build_tools_schema_text(tools)),口径与 LLM
        真实 input_tokens 贴近。
        """
        if self.settings is None:
            return ContextStatus(used_tokens=0, total_tokens=0, threshold_tokens=0)
        total = self.settings.effective_context_window()
        threshold = self.settings.compact_threshold_tokens()
        if self._last_input_tokens > 0 and not self.settings.debug_force_tokenizer_estimate:
            return ContextStatus(
                used_tokens=self._last_input_tokens,
                total_tokens=total,
                threshold_tokens=threshold,
                precision="real",
            )
        if self._last_transcript:
            result = estimate_tokens(
                self._last_transcript,
                calibration=self.settings.token_estimate_calibration,
                tools_schema_text=self._tools_schema_text,
                system_prompt_text=self._system_prompt_text,
            )
            return ContextStatus(
                used_tokens=result.tokens,
                total_tokens=total,
                threshold_tokens=threshold,
                precision=result.precision,
            )
        return ContextStatus(
            used_tokens=0,
            total_tokens=total,
            threshold_tokens=threshold,
            precision="real",
        )

    async def _refresh_context_status(self) -> None:
        """从 graph state 读 last_input_tokens + transcript 写进缓存,
        turn 结束后调用一次。

        transcript 同步缓存让 context_status() 能在 last_input_tokens=0
        时走 estimate_tokens(transcript, calibration=...) 降级估算,精度由 tiktoken 路径决定,
        而不是骗人地显 0%。

        失败兜底: state 没准备好 / KeyError → 保持上一次值,不抛 (toolbar
        刷新失败不该让 REPL 崩)。
        """
        try:
            state = await self.app.aget_state(self.config)
            tokens = state.values.get("last_input_tokens", 0)
            if isinstance(tokens, int) and tokens >= 0:
                self._last_input_tokens = tokens
            transcript = state.values.get("transcript", [])
            if isinstance(transcript, list):
                self._last_transcript = transcript
        except Exception:  # noqa: BLE001 — UI 刷新失败容忍
            _logger.exception("刷新 context_status 失败 (toolbar 用旧值)")

    async def run(self) -> None:
        # Plan B: MCP 生命周期由 caller(run_repl)拥有：manager 在 run_repl 里
        # start()（必须在 assemble_tools 前），在 finally 里 stop()。
        # Repl.run() 接收已启动的 manager，不重复 start()。
        # banner 打印在 Task 10 补。
        self._print_banner()

        try:
            # resume: 首轮进入前灌 checkpointer + 打 banner（在 try 内保证 apply 抛异常时 finally 释锁）
            if self._resume_pending is not None:
                from agent_lg.cli.resume import (
                    apply_to_checkpointer,
                    format_resume_banner,
                )
                await apply_to_checkpointer(self.app, self._resume_pending, self.config)
                self.console.print(format_resume_banner(self._resume_pending))
                self._resume_pending = None  # 用完清引用,不影响 lock_stack 生命周期

            while True:
                try:
                    line = await self.source.read_line()
                except EOFError:
                    # Ctrl+D：显式 EOF，直接 bye（无误触风险）
                    self.console.print("\nbye")
                    return
                except KeyboardInterrupt:
                    # 空闲提示符按 Ctrl+C：避免误触，走双击窗口才真退出，
                    # 第一次只提示
                    self._handle_idle_interrupt()
                    if self._should_exit:
                        # 双击窗口触发 —— 走 return 路径 (等价 Ctrl+D / /exit),
                        # 让 asyncio 无 cancel 传播地走到 run_repl finally
                        return
                    continue

                if not line.strip():
                    continue
                if line.startswith("/"):
                    should_exit = await dispatch(line, self)
                    if should_exit:
                        return
                    continue

                # 每轮开 token + 清 cancel_event（REPL 负责 clear，前端只 set）
                self._current_token = CancellationToken()
                self.source.cancel_event.clear()
                self._current_turn_task = asyncio.create_task(
                    self._run_turn(line, self._current_token),
                    name="repl-turn",
                )
                cancel_waiter = asyncio.create_task(
                    self.source.cancel_event.wait(),
                    name="cancel-waiter",
                )
                done, _ = await asyncio.wait(
                    [self._current_turn_task, cancel_waiter],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_waiter in done and not self._current_turn_task.done():
                    # 取消事件先到：调集中点同时 cancel token + task
                    self._request_cancel()
                else:
                    # turn 先到，cancel_waiter 不再需要
                    cancel_waiter.cancel()

                # 等 turn 真正结束（无论是 cancel 后清理还是正常完成）
                try:
                    await self._current_turn_task
                    # 一轮正常跑完，清空空闲提示符的双击窗口（用户明显在用）
                    self._last_interrupt_at = 0.0
                except (KeyboardInterrupt, asyncio.CancelledError):
                    # 任务执行期 Ctrl+C：单击就够，取消任务回到提示符。
                    # SIGINT 在 asyncio.run 下到协程是 CancelledError，不是 KI；
                    # 两种都接才覆盖真实路径。
                    try:
                        self._cancel_current_turn()
                    except Exception as e:
                        self.console.print(
                            f"[yellow]（清理状态时出错：{type(e).__name__}: {e}）[/yellow]"
                        )
                    self.console.print("[yellow]任务已取消。[/yellow]")
                    # 不进双击窗口：用户在跑任务时按 Ctrl+C 是明确的"取消任务"
                    # 意图，不该把它算作"想退出 CLI 的第一击"
                    self._last_interrupt_at = 0.0
                finally:
                    self._current_turn_task = None
                    self._current_token = None
                    # 无论 turn 正常完成 / 取消 / 异常,都刷新 toolbar 上下文用量。
                    # 取消路径下 LLM 可能已写过 last_input_tokens,也可能没写;
                    # 这里读一次 state 拿到当前最新值,toolbar 下次 redraw 就准了。
                    await self._refresh_context_status()
        finally:
            await self.source.close()
            self._sink.close()
            # resume 锁释放（与其他 finally 步骤独立，单独 try 兜）
            if self._resume_lock_stack is not None:
                try:
                    self._resume_lock_stack.close()
                except Exception:
                    _logger.warning("release resume lock failed", exc_info=True)
                self._resume_lock_stack = None

    async def _run_turn(self, prompt: str, token: CancellationToken) -> None:
        attachments = []
        if self.settings is not None:
            from agent_lg.cli.attachments import parse_attachments
            from agent_lg.errors import MediaError
            # blob_store 由装配层注入; 兜底 (直接构造 Repl 的测试路径) 现造一个。
            blob_store = self.blob_store or FileBlobStore(resolve_archive_dir(self.settings))
            try:
                prompt, attachments = parse_attachments(prompt, blob_store)
            except MediaError as exc:
                self.console.print(Panel(
                    f"{type(exc).__name__}: {exc}",
                    title="附件错误",
                    border_style="red",
                ))
                await self.renderer.finalize()
                return
        # 回显用户消息（整行底色，翻历史时快速定位）。放在附件解析后：
        # 显示的是实际发给 agent 的纯文本 + 附件数提示。
        from agent_lg.cli.render import render_user_message
        self.console.print(render_user_message(prompt, len(attachments)))
        try:
            # B6: 若有 memory_components，更新 remember 工具的 thread_id holder，
            # 然后走 run_turn_with_memory（含 recall prefetch + post-turn extraction）。
            # 无 memory_components 时回退 run_turn，行为逐字等价。
            if self._memory_components is not None:
                from agent_lg.memory.assembly import run_turn_with_memory
                # Update thread_id in the remember tool so it stamps the right session
                holder = getattr(self._memory_components.remember_tool, "_thread_id_holder", None)
                if holder is not None:
                    holder["thread_id"] = self.thread_id
                turn_gen = run_turn_with_memory(
                    self.app, prompt,
                    thread_id=self.thread_id,
                    token=token,
                    sink=self._sink,
                    recursion_config=self.recursion_config,
                    attachments=attachments or None,
                    session_store=self.session_store,
                    memory_components=self._memory_components,
                )
            else:
                turn_gen = run_turn(
                    self.app, prompt,
                    thread_id=self.thread_id,
                    token=token,
                    sink=self._sink,
                    recursion_config=self.recursion_config,
                    attachments=attachments or None,
                    session_store=self.session_store,
                )
            await self.renderer.render(turn_gen)
        except AgentError as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}",
                title="错误",
                border_style="red",
            ))
        except Exception as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}",
                title="意外错误",
                border_style="red",
            ))
        finally:
            # 无论 render 正常返回 / 抛 AgentError / 抛其他异常 / 被
            # CancelledError 击穿，都要让 renderer 跑视觉收尾（折叠
            # task_write 面板 + 打分隔线），保证用户看到干净的回合边界。
            await self.renderer.finalize()

    def _handle_idle_interrupt(self) -> None:
        """空闲提示符按 Ctrl+C：双击窗口内退出，否则只提示。

        防误触：单次 Ctrl+C 不应让用户丢掉 REPL 会话和跨轮记忆。

        双击退出走 self._should_exit flag,不 raise SystemExit —— SystemExit
        冒到 asyncio 顶层会触发 cancel scope 传播,让 run_repl 的
        finally: await mcp_manager.stop() 里的 AsyncExitStack.aclose() 撞
        anyio task-affinity 契约。走 flag 后主循环 return,与 Ctrl+D / /exit
        对齐,stop() 内 anyio scope 关得干净。
        (2026-07-14:形态① 后 stop() 不再撞 anyio scope;flag 路径保留是为
        renderer 收尾等干净 return 语义。)
        """
        now = time.monotonic()
        if (
            self._last_interrupt_at != 0.0
            and (now - self._last_interrupt_at) < DOUBLE_INTERRUPT_WINDOW_SEC
        ):
            self.console.print("[bold red]bye[/bold red]")
            self._last_interrupt_at = 0.0
            self._should_exit = True
            return
        self._last_interrupt_at = now
        self.console.print(
            "[yellow]再按一次 Ctrl+C 退出（或输入 /exit）。[/yellow]"
        )

    def _request_cancel(self) -> None:
        """取消请求集中点：先 set token flag、再 cancel task。

        token.cancel() 让协作式工具立刻看见取消标记，task.cancel() 在 await
        边界硬中断。token.cancel() 是同步的、不阻塞。

        前端取消信号（StdinInputSource sigint handler / Web 取消按钮）经
        cancel_event 派回 REPL 主循环，主循环再调这一个入口。

        Phase 2B 起 subagent 后这里加"级联 cancel 所有 child token"。
        """
        if self._current_token is not None:
            self._current_token.cancel()
        if self._current_turn_task is not None and not self._current_turn_task.done():
            self._current_turn_task.cancel()
        # 修 (2026-07-08 手测): 清 cancel_event,让下一次空闲期 Ctrl+C 能触发
        # pt binding 的完整路径。否则 signal handler 上次 set 的 event 状态残留,
        # pt binding 的 `if is_set(): return` 幂等哨会误吞后续 Ctrl+C,双击退出
        # 无法触发。与主循环每轮开头的 cancel_event.clear() 对称。
        self.source.cancel_event.clear()

    # Step 8.2：合成 ToolResult Parts 修圆 transcript
    def _cancel_current_turn(self) -> None:
        """Ctrl+C 后修圆 graph 状态（transcript 路径）。

        扫 transcript 找未配对的 ToolCall（孤儿），给每个补一条
        [CANCELLED] ToolResult Part，避免下一轮 derive_for_llm 派出的
        messages 违反 contract-1（tool_call 必须有对应 tool_result）。
        """
        config = {"configurable": {"thread_id": self.thread_id}}
        snap = self.app.get_state(config)
        transcript = snap.values.get("transcript", [])
        if not transcript:
            return

        orphans = Transcript.from_parts(transcript).orphan_tool_calls()
        if not orphans:
            return

        synthetic = [
            ToolResult(
                tool_call_id=tc.tool_call_id,
                tool_name=tc.tool_name,
                content="[CANCELLED] User pressed Ctrl+C. This tool call was not executed.",
                status="error",
            )
            for tc in orphans
        ]
        self.app.update_state(config, {"transcript": synthetic})

    async def _run_compact_now(self) -> None:
        """手动触发上下文压缩。失败只打 panel，不抛。

        spec §4.5 reset 语义: 用户手动 = prior_streak=0; 绕过 streak 熔断检查。
        """
        if self.llm is None:
            self.console.print("[red]压缩失败：llm 未初始化[/red]")
            return
        if self.settings is None:
            self.console.print("[red]压缩失败：settings 未初始化[/red]")
            return

        state = await self.app.aget_state(self.config)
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
        except Exception as e:
            # 两类失败合并处理:
            #   - CompactionError: runner 自报的结构性失败 (空 summary 等)
            #   - 其他 Exception: LLM client / network / 上游不可控错误
            # 对用户都呈现"这次压缩没成功",所以打 panel + 跳过 aupdate_state
            # (不脏 state) + 不传播。_logger.exception 留 traceback 给
            # 开发者排查 (不只是 e.__str__,免得后续配置 / wiring bug 被静默吞掉)。
            _logger.exception("compact_transcript 失败 (manual /compact)")
            self.console.print(f"[red]压缩失败：{e}[/red]")
            return

        await self.app.aupdate_state(
            self.config,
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

    def _print_banner(self) -> None:
        self.console.print(
            "[bold]agent-lg REPL[/bold]  "
            "(输入 /help 看命令；任务执行中 Ctrl+C 取消，空闲时连按两次 Ctrl+C 退出)"
        )


async def run_repl(args: argparse.Namespace) -> None:
    load_dotenv()
    console = Console()
    # serde 白名单单一来源：runtime.checkpoint.make_repl_serde()。
    # 详见该模块 docstring——白名单缺类型 = 跨轮 transcript 静默丢失。
    from agent_lg.config.settings import get_settings
    from agent_lg.runtime.checkpoint import make_repl_serde

    settings = get_settings()

    # Plan B: CLI flag 覆盖 Settings(仅本 session 生效,不写回 .env)
    if getattr(args, "mcp_debug", False):
        settings.mcp_debug = True

    # 构造 McpManager(除非 --no-mcp 或 MCP_ENABLED=false)
    mcp_disabled = getattr(args, "no_mcp", False) or not settings.mcp_enabled
    mcp_manager: McpManager | None = None
    if not mcp_disabled:
        cli_path = getattr(args, "mcp_config", None)
        mcp_manager = McpManager(settings=settings, cli_config_path=cli_path)

    llm = create_chat_model()

    # ===== resume flag 路由 =====
    # resolve_* 只做 archive I/O + acquire lock，不依赖 app，可安全在 build 前跑。
    from agent_lg.cli.resume import (
        resolve_by_picker,
        resolve_by_prefix,
        resolve_latest,
    )
    from agent_lg.errors import ResumeError, SessionLockError

    session_store = _build_session_store(settings)
    resume_loaded: LoadedSession | None = None

    # Finding 3 guard: archive 禁用时 resume 无效（ArchiveWriter 未写任何数据，
    # 强行 resume 会读旧磁盘数据 + 写 synthetic，但后续 turn 不再持久化，半状态不一致）。
    _want_resume = getattr(args, "resume", None) is not None or getattr(
        args, "continue_last", False
    )
    if _want_resume and not settings.archive_enabled:
        console.print(
            "[yellow]archive disabled (AGENT_LG_ARCHIVE_ENABLED=false),"
            " resume unavailable — starting new session[/yellow]"
        )
    elif _want_resume:
        try:
            if getattr(args, "resume", None) is not None:
                if args.resume == "":
                    resume_loaded = await resolve_by_picker(session_store, console)
                else:
                    resume_loaded = resolve_by_prefix(session_store, args.resume)
            elif getattr(args, "continue_last", False):
                resume_loaded = resolve_latest(session_store)
                if resume_loaded is None:
                    console.print("[dim]no previous session, starting new[/dim]")
        except (ResumeError, SessionLockError, FileNotFoundError) as exc:
            console.print(f"[red]resume 失败:[/red] {exc}")
            sys.exit(1)

    try:
        # MCP 服务器必须在 assemble_tools 之前 start（Option A）：
        # McpSource.load() 调用 manager.list_tools()，若 manager 未连接则返回
        # []，导致 graph 以空 MCP 工具集冻结，LLM 看不到任何 mcp__* 工具。
        # Repl 接收已启动的 manager，Repl.run() 不再重复 start()。
        # Plan B Task 10: 走 banner，逐 server Rich Live tick。
        if mcp_manager is not None:
            from agent_lg.cli.banner import print_mcp_banner
            await print_mcp_banner(console, mcp_manager, debug=settings.mcp_debug)

        # blob_store 单一实例: 贯穿 assemble_tools / build_react_graph / Repl (parse_attachments)。
        # 媒体 blob 是多模态功能存储, 不受 archive_enabled 管, 始终 FileBlobStore。
        blob_store = FileBlobStore(resolve_archive_dir(settings))

        # B6: 记忆子系统四件套 — 单一构造点。
        # memory_enabled=False → None (全路径 no-op，逐字等价原行为)。
        from agent_lg.memory.assembly import build_memory_components
        from agent_lg.tools.wrap import wrap_tool as _wrap_tool
        memory_components = build_memory_components(settings, llm=llm)

        # 走 assemble_tools（保持模块级名字可 monkeypatch）。
        # 注意:remember 必须在 assemble_subagent_tool 之后追加——
        # spec §2.9 + CC 对齐:subagent 不蒸馏记忆，不得收到 remember 工具。
        # assemble_subagent_tool 的 main_tools 参数是"装配前列表"，
        # 必须不含 remember，否则 executor 的 child_tools 过滤会把 remember
        # 漏给子 agent。
        tools, registry, skill_registry = await assemble_tools(settings, blob_store, mcp_manager=mcp_manager)
        console.print(
            f"[dim]loaded {len(tools)} tools from {len(registry)} sources[/dim]"
        )

        # ===== 装配 subagent (Phase 2B, 与 oneshot.py 同款) =====
        # 装配契约(spec §2.9):assemble_subagent_tool 收到的 main_tools 是
        # assemble_tools 的装配前列表(不含 spawn_subagent, 不含 remember),
        # 共享实现见 src/agent_lg/cli/subagent_assembly.py。
        tools_with_spawn = assemble_subagent_tool(settings, tools, llm, timeout=settings.subagent_timeout_default_sec)

        # remember 追加在 subagent 装配之后：只注入到主 agent，subagent 看不到。
        # memory_remember_tool_enabled=False → 主 agent 不拿 remember(路1 消失)，
        # 但路2 后台提炼独立于工具表照跑(用于隔离测路2 / 只想后台自动记的生产姿态)。
        tools_for_main_agent = tools_with_spawn
        if (
            memory_components is not None
            and settings.memory_enabled
            and settings.memory_remember_tool_enabled
        ):
            tools_for_main_agent = tools_with_spawn + [_wrap_tool(
                memory_components.remember_tool,
                timeout=settings.tool_timeout_default_sec,
            )]

        # forward reference: repl 在下面才构造,但 snapshot sink 需要在 build_react_graph
        # 时注入。用 dict 占位,sink lambda 闭包读 repl_holder,REPL 赋值后自然生效。
        repl_holder: dict[str, "Repl | None"] = {"repl": None}

        def _call_snapshot_sink(msgs: list[Any]) -> None:
            repl = repl_holder["repl"]
            if repl is not None:
                repl._last_call_snapshot = list(msgs)

        def _reply_snapshot_sink(reply: Any) -> None:
            repl = repl_holder["repl"]
            if repl is not None:
                repl._last_reply_snapshot = reply

        app = build_react_graph(
            llm=llm,
            tools=tools_for_main_agent,
            checkpointer=InMemorySaver(serde=make_repl_serde()),
            blob_store=blob_store,
            on_call_snapshot=_call_snapshot_sink,
            on_reply_snapshot=_reply_snapshot_sink,
            # B6 (A5): memory_components 非 None 时注入 system_prompt_provider。
            # graphs/ 不直接 import memory/；通过 Callable 解耦。
            system_prompt_provider=(
                memory_components.system_prompt_provider
                if memory_components is not None else None
            ),
            # A6 修复:召回正文走投影层动态注入(不进 transcript/archive)。
            # run_turn_with_memory turn 前写 holder,recall_provider 每 call_llm 读它。
            recall_provider=(
                memory_components.recall_provider
                if memory_components is not None else None
            ),
        )
        loop = asyncio.get_running_loop()

        def bottom_toolbar() -> list[tuple[str, str]]:
            # pt 同步协议: 每次 redraw 调一次. repl 还没装好 (启动初的窄窗口) →
            # 返空 list, pt 显示空底栏不报错. 装好后读 repl.context_status() +
            # format_toolbar 走 commit 1 的纯函数.
            repl = repl_holder["repl"]
            if repl is None:
                return []
            return format_toolbar(repl.context_status())

        source = StdinInputSource(
            loop=loop,
            bottom_toolbar=bottom_toolbar,
            completer=ReplCompleter(Path.cwd()),
        )
        repl = Repl(
            app=app,
            console=console,
            renderer_factory=default_renderer_factory(console, debug=args.debug, cancel_event=source.cancel_event),
            source=source,
            llm=llm,
            settings=settings,
            tools=tools_for_main_agent,
            mcp_manager=mcp_manager,
            resume_from=resume_loaded,      # resume: 首轮灌 checkpointer + 打 banner
            session_store=session_store,    # /resume slash 命令查 archive 需要
            blob_store=blob_store,          # _run_turn parse_attachments 复用同一实例
            skill_registry=skill_registry,  # /skill slash 命令复用，避免二次 discover
            memory_components=memory_components,  # B6: 记忆四件套（None=disabled）
        )
        repl_holder["repl"] = repl
        # 权限上下文：REPL 模式 interactive=True，审批挂起等人
        from agent_lg.permissions.context import set_permission_context
        set_permission_context(interactive=True)
        await repl.run()
    finally:
        if mcp_manager is not None:
            # 形态① lifecycle task:每个 MCP 连接由专属 _lifecycle task 托管,
            # enter/exit 同 task,shutdown 时 aclose 与外层 cancel 传播隔离 ——
            # 不再撞 anyio scope,直接 await stop 即可,无需 shield。
            await mcp_manager.stop()
