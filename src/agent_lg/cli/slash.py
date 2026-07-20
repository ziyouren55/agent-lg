"""斜杠命令注册表 + dispatch。

新增命令零侵入：写一个被 @_register("name", help) 装饰的函数即可。
命令签名：async (repl: Repl, args: list[str]) -> bool —— 返回 True 让 REPL 退出。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Awaitable, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl

logger = logging.getLogger(__name__)


_SlashCommand = Callable[["Repl", list[str]], Awaitable[bool]]
_COMMANDS: dict[str, _SlashCommand] = {}
_HELP_TEXT: dict[str, str] = {}


def _register(name: str, help_text: str) -> Callable[[_SlashCommand], _SlashCommand]:
    def deco(fn: _SlashCommand) -> _SlashCommand:
        _COMMANDS[name] = fn
        _HELP_TEXT[name] = help_text
        return fn

    return deco


def command_names() -> list[str]:
    """所有已注册 slash 命令名(排序)。供补全下拉读取,不暴露内部 dict。"""
    return sorted(_COMMANDS)


def help_for(name: str) -> str:
    """命令的说明文本;未知命令返回空串。"""
    return _HELP_TEXT.get(name, "")


@_register("exit", "退出 REPL")
async def _cmd_exit(repl: "Repl", args: list[str]) -> bool:
    repl.console.print("bye")
    return True


@_register("clear", "清空对话上下文（开新 thread）")
async def _cmd_clear(repl: "Repl", args: list[str]) -> bool:
    repl.thread_id = uuid4().hex
    repl.renderer = repl.renderer_factory()
    repl.console.print("[dim]（已清空对话）[/dim]")
    return False


@_register("help", "显示可用命令列表")
async def _cmd_help(repl: "Repl", args: list[str]) -> bool:
    lines = [f"  /{name}  —— {desc}" for name, desc in _HELP_TEXT.items()]
    repl.console.print("可用命令：\n" + "\n".join(lines))
    return False


@_register("debug", "切换调试模式（展开 thinking 等内部细节）；用法：/debug [on|off]")
async def _cmd_debug(repl: "Repl", args: list[str]) -> bool:
    if not hasattr(repl.renderer, "debug"):
        repl.console.print("[yellow]当前 renderer 不支持 debug 切换[/yellow]")
        return False

    arg = args[0].lower() if args else ""
    if arg == "on":
        new_value = True
    elif arg == "off":
        new_value = False
    elif arg == "":
        new_value = not repl.renderer.debug
    else:
        repl.console.print(
            f"[red]/debug 参数无效：{arg}[/red]（用法：/debug [on|off]）"
        )
        return False

    repl.renderer.debug = new_value
    repl.console.print(
        f"[dim]（debug = {'on' if new_value else 'off'}）[/dim]"
    )
    return False


@_register("compact", "手动触发上下文压缩（不走图，直接调 runner）")
async def _cmd_compact(repl: "Repl", args: list[str]) -> bool:
    await repl._run_compact_now()
    return False


@_register("context", "展示当前上下文统计，并把完整内容写入 logs/context/")
async def _cmd_context(repl: "Repl", args: list[str]) -> bool:
    """展示真实发送给 LLM 的上下文统计，并 dump 完整内容到文件。

    优先使用 DefaultLLMClient.call 的真实快照（经过 prune + derive + compat 的完整视图）。
    本 session 还没有发过任何 call 时 fallback 提示用户先发一条消息。
    """
    import datetime
    import json
    from pathlib import Path

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from agent_lg.cli.render import _extract_text

    # 优先用真实快照
    snapshot = getattr(repl, "_last_call_snapshot", None)
    if snapshot is None:
        repl.console.print(
            "[yellow]本 session 尚未发出任何 LLM call，快照为空。"
            "请先发一条消息再执行 /context。[/yellow]"
        )
        return False

    # 把上次 ainvoke 拿到的 reply 拼到 messages 末尾,让 dump 包含 LLM 输出。
    # 没有 reply (理论上不会出现 — 有 call 就会有 reply,除非 ainvoke 抛了),
    # 也不影响主流程,只是 dump 缺最后一条 AI 回复。
    reply = getattr(repl, "_last_reply_snapshot", None)
    messages = list(snapshot)
    if reply is not None:
        messages.append(reply)

    def _message_full_chars(m: object) -> int:
        content_str = _extract_text(m.content)  # type: ignore[union-attr]
        c = len(content_str)
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                c += len(json.dumps(tc.get("args", {}), ensure_ascii=False))
                c += len(tc.get("name", ""))
        return c

    counts: dict[str, int] = {"system": 0, "human": 0, "ai": 0, "tool": 0, "other": 0}
    chars_by_type: dict[str, int] = dict(counts)
    total_chars = 0

    for m in messages:
        c = _message_full_chars(m)
        total_chars += c
        if isinstance(m, SystemMessage):
            counts["system"] += 1; chars_by_type["system"] += c
        elif isinstance(m, HumanMessage):
            counts["human"] += 1; chars_by_type["human"] += c
        elif isinstance(m, AIMessage):
            counts["ai"] += 1; chars_by_type["ai"] += c
        elif isinstance(m, ToolMessage):
            counts["tool"] += 1; chars_by_type["tool"] += c
        else:
            counts["other"] += 1; chars_by_type["other"] += c

    est_tokens = total_chars // 4
    last_tokens = repl._last_input_tokens

    # 估算精度信息 — 走统一的 estimate_tokens(含 tools_schema_text + system_prompt_text),
    # 口径与 REPL toolbar context_status() 一致,与 LLM 真实 input_tokens 贴近。
    # 输入用 repl._last_transcript(Part 列表, _refresh_context_status 每 turn 结束后
    # 更新), 而不是本函数上面派生的 messages —— 因为 estimate_tokens 的定义域是 Part。
    from agent_lg.compaction.estimate import estimate_tokens  # noqa: PLC0415
    settings = repl.settings
    calibration = settings.token_estimate_calibration if settings else 1.0
    if repl._last_transcript:
        result = estimate_tokens(
            repl._last_transcript,
            calibration=calibration,
            tools_schema_text=repl._tools_schema_text,
            system_prompt_text=repl._system_prompt_text,
        )
        precision_tokens = result.tokens
        precision_label = (
            f"tiktoken, calibration={calibration}"
            if result.precision == "tokenizer"
            else "粗估 (chars/4, tiktoken 未安装)"
        )
    else:
        # transcript 缓存为空(极端情况,首轮尚未 refresh): 退回粗估
        precision_tokens = total_chars // 4
        precision_label = "粗估 (chars/4, transcript 缓存尚未初始化)"

    # 打印统计到 console
    repl.console.print()
    repl.console.print("[bold]上下文统计（上次 LLM call 真实发送内容）[/bold]")
    repl.console.print(f"  messages: {len(messages)} 条")
    repl.console.print(f"  system:   {counts['system']} 条  ({chars_by_type['system']:,} chars)")
    repl.console.print(f"  human:    {counts['human']} 条  ({chars_by_type['human']:,} chars)")
    repl.console.print(f"  ai:       {counts['ai']} 条  ({chars_by_type['ai']:,} chars)")
    repl.console.print(f"  tool:     {counts['tool']} 条  ({chars_by_type['tool']:,} chars)")
    repl.console.print(f"  总字符:   {total_chars:,}  (~{est_tokens:,} tokens 估算)")
    repl.console.print(f"  精度:     ~{precision_tokens:,} tokens ({precision_label})")
    if last_tokens > 0:
        repl.console.print(f"  上次 LLM 真实 input_tokens: {last_tokens:,}")
    repl.console.print()

    # dump 完整内容到 logs/context/
    log_dir = Path(settings.log_dir if settings else "logs") / "context"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
    out_path = log_dir / f"context_{ts}.txt"

    lines: list[str] = []
    lines.append(f"=== context dump {datetime.datetime.now().isoformat()} ===")
    lines.append(f"thread_id: {repl.thread_id}")
    lines.append(
        "source: real snapshot from DefaultLLMClient.call"
        + (" (含上次 LLM 回复)" if reply is not None else " (尚无回复快照)")
    )
    lines.append(f"messages: {len(messages)}  total_chars: {total_chars}  est_tokens: {est_tokens}")
    lines.append(f"precision: ~{precision_tokens:,} tokens ({precision_label})")
    if last_tokens > 0:
        lines.append(f"last_input_tokens (real): {last_tokens}")
    lines.append("")

    for i, m in enumerate(messages):
        if isinstance(m, SystemMessage):
            label = "SYSTEM"
        elif isinstance(m, HumanMessage):
            label = "HUMAN"
        elif isinstance(m, AIMessage):
            label = "AI" + (f" [tool_calls={len(m.tool_calls)}]" if m.tool_calls else "")
        elif isinstance(m, ToolMessage):
            label = f"TOOL [{getattr(m, 'name', '?')}]"
        else:
            label = type(m).__name__.upper()

        content_str = _extract_text(m.content)
        if isinstance(m, AIMessage) and m.tool_calls:
            tc_lines = []
            for tc in m.tool_calls:
                args_str = json.dumps(tc.get("args", {}), ensure_ascii=False)
                tc_lines.append(f"  tool_call: {tc.get('name', '?')}({args_str})")
            extra = "\n".join(tc_lines)
            content_str = (content_str + "\n" + extra).strip() if content_str else extra

        lines.append(f"── [{i+1}] {label} ({len(content_str):,} chars) ──")
        lines.append(content_str)
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    repl.console.print(f"[dim]完整上下文已写入：{out_path}[/dim]")
    return False


@_register(
    "rag-build",
    "构建/更新本地文档向量索引；用法：/rag-build <source>... [--rebuild]",
)
async def _cmd_rag_build(repl: "Repl", args: list[str]) -> bool:
    import asyncio
    from pathlib import Path

    rebuild = "--rebuild" in args
    sources = [Path(a) for a in args if not a.startswith("--")]
    if not sources:
        repl.console.print(
            "[red]/rag-build 需要至少一个 source 目录[/red]"
            "（用法：/rag-build <source>... [--rebuild]）"
        )
        return False
    bad = [s for s in sources if not s.is_dir()]
    if bad:
        repl.console.print(
            "[red]这些路径不是目录：[/red]" + ", ".join(str(s) for s in bad)
        )
        return False

    try:
        from agent_lg.rag.indexer import build_index
        from agent_lg.rag.settings import RagSettings
    except ImportError as exc:
        repl.console.print(f"[red]RAG 模块不可用：{exc}[/red]")
        return False

    try:
        settings = RagSettings()
    except Exception as exc:  # noqa: BLE001
        repl.console.print(
            f"[red]RagSettings 初始化失败：{exc}[/red]"
            "（检查 .env 里 RAG_EMBEDDING_BASE_URL / RAG_EMBEDDING_API_KEY）"
        )
        return False

    repl.console.print(
        f"[dim]📦 索引：{settings.chroma_path}　"
        f"📄 source：{', '.join(str(s) for s in sources)}　"
        f"🔄 {'全量重建' if rebuild else '增量更新'}[/dim]"
    )

    # build_index 同步阻塞 + embedding API 慢，丢 default executor 别堵事件循环。
    # 失败 traceback 不吞——直接打到 console，便于排查 proxy / 凭证问题。
    try:
        stats = await asyncio.to_thread(
            build_index, sources, settings=settings, rebuild=rebuild
        )
    except Exception:  # noqa: BLE001
        repl.console.print_exception()
        return False

    repl.console.print(
        f"[green]✅ 完成：+{stats.added} 新增, "
        f"-{stats.deleted} 删除, ={stats.unchanged} 未变[/green]"
    )
    return False


@_register(
    "recursion",
    "查看/调整 recursion 配置;用法:/recursion [show | set <field> <int> | preset <name>]",
)
async def _cmd_recursion(repl: "Repl", args: list[str]) -> bool:
    from dataclasses import replace

    from agent_lg.errors.types import ConfigError
    from agent_lg.runtime.recursion import PRESETS, RuntimeRecursionConfig

    cfg = repl.recursion_config
    sub = args[0] if args else "show"

    if sub == "show":
        repl.console.print(
            "[bold]recursion config[/bold]（REPL 进程态）：\n"
            f"  soft_limit:        {cfg.soft_limit}\n"
            f"  extension_grants:  {cfg.extension_grants}\n"
            f"  extension_size:    {cfg.extension_size}\n"
            f"  hard_ceiling:      {cfg.hard_ceiling}\n"
            f"  本轮已用 grants:    {cfg.grants_used} / {cfg.extension_grants}"
        )
        return False

    if sub == "set":
        if len(args) < 3:
            repl.console.print(
                "[red]/recursion set 用法：/recursion set <field> <int>[/red]"
            )
            return False
        field, raw_value = args[1], args[2]
        valid_fields = {"soft_limit", "extension_grants", "extension_size", "hard_ceiling"}
        if field not in valid_fields:
            repl.console.print(
                f"[red]未知字段：{field}[/red]（可选：{sorted(valid_fields)}）"
            )
            return False
        try:
            value = int(raw_value)
        except ValueError:
            repl.console.print(f"[red]值必须是整数：{raw_value}[/red]")
            return False
        new_cfg = replace(cfg, **{field: value})
        try:
            new_cfg.validate()
        except ConfigError as exc:
            repl.console.print(f"[red]ConfigError：{exc}[/red]")
            return False
        repl.recursion_config = new_cfg
        repl.console.print(f"[green]已更新 {field} = {value}[/green]")
        return False

    if sub == "preset":
        if len(args) < 2:
            repl.console.print(
                f"[red]/recursion preset 需要名字[/red]（可选：{sorted(PRESETS)}）"
            )
            return False
        name = args[1]
        if name not in PRESETS:
            repl.console.print(
                f"[red]未知 preset：{name}[/red]（可选：{sorted(PRESETS)}）"
            )
            return False
        repl.recursion_config = RuntimeRecursionConfig(**PRESETS[name])
        repl.console.print(f"[green]已切换到 preset：{name}[/green]")
        return False

    repl.console.print(
        f"[red]未知子命令：{sub}[/red]（可选：show | set | preset）"
    )
    return False


# ---------------------------------------------------------------------------
# /resume + /sessions 命令：复用 cli/resume 模块的公共函数
# ---------------------------------------------------------------------------
from agent_lg.cli.prompts import confirm  # noqa: E402
from agent_lg.cli.resume import (  # noqa: E402
    apply_to_checkpointer,
    format_resume_banner,
    list_sessions_command,
    resolve_by_picker,
)
from agent_lg.archive.store import NullSessionStore  # noqa: E402


@_register("resume", "切换到另一个 session(先二次确认再弹 picker)")
async def _cmd_resume(repl: "Repl", args: list[str]) -> bool:
    """决策 Q6:先二次确认再弹 picker,避免用户误抛当前 session。

    二次确认用通用 confirm 原语(自带 [y/N] 后缀 + 健壮取消处理)。

    锁切换顺序:先 acquire 新(load_for_resume 已在 picker 后同步 acquire)→ 再
    release 旧,防止旧锁释放后新锁 acquire 失败留中间态。

    异常安全设计(三步，各自独立 try):
      1. resolve_by_picker —— 失败(SessionLockError/FileNotFoundError)时啥都没改,
         直接 return False。
      2. 锁切换 + apply_to_checkpointer —— 若 apply 抛 InvalidUpdateError,
         需把 loaded.lock_stack close 掉(泄漏防护),并且不切 thread_id/lock_stack,
         保持 repl 状态不变。
         具体顺序:①先把 loaded.lock_stack 保到局部变量;②apply 成功后才做锁切换
         和 thread_id 更新;③apply 失败则 close 新锁,什么都不改。
    """
    from agent_lg.errors import ResumeError, SessionLockError

    if isinstance(repl.session_store, NullSessionStore):
        repl.console.print("[yellow]archive not enabled, /resume unavailable[/yellow]")
        return False

    # 使用通用 confirm 原语做二次确认，自带 [y/N] 后缀
    if not await confirm("切换到其他 session？当前会话已落盘,可随时切回。继续?"):
        repl.console.print("[dim]取消[/dim]")
        return False

    # --- Step 1: resolve (repl 状态不变, 失败直接 return) ---
    # 排除当前 session, 避免选中自己触发 SessionLockError(同进程二次 acquire).
    try:
        loaded = await resolve_by_picker(
            repl.session_store,
            repl.console,
            exclude_thread_ids={repl.thread_id},
        )
    except (SessionLockError, FileNotFoundError, ResumeError) as exc:
        repl.console.print(f"[red]resume 失败:[/red] {exc}")
        return False
    if loaded is None:
        return False

    # --- Step 2: apply checkpointer (先 apply, 成功才做锁切换+状态更新) ---
    # apply 失败时 loaded.lock_stack 尚未接管, 直接 close 即可, repl 状态不变.
    # 关键: 必须用 loaded.thread_id 构造 config 灌 checkpointer, 不能用 repl.config
    # —— 此刻 repl.thread_id 还是旧值(Step 3 才切), repl.config 会把历史灌进旧 slot,
    # 导致切到新 thread_id 后新 slot 为空、上下文全丢。
    loaded_config = {"configurable": {"thread_id": loaded.thread_id}}
    try:
        await apply_to_checkpointer(repl.app, loaded, loaded_config)
    except Exception as exc:  # noqa: BLE001
        # apply 失败无论什么原因（典型 InvalidUpdateError:切回本进程已 populate
        # 的 checkpoint slot;或其他 checkpointer 内部错误）都不该崩 REPL。
        # 新锁未接管，close 以释放文件锁，不改 repl 任何状态
        try:
            loaded.lock_stack.close()
        except Exception:
            logger.warning("release new resume lock failed on apply error", exc_info=True)
        repl.console.print(f"[red]resume 失败:[/red] {exc}")
        return False

    # --- Step 3: 全部成功 — 锁切换 + 状态更新（原子地整批更新）---
    old_stack = repl._resume_lock_stack
    repl._resume_lock_stack = loaded.lock_stack
    repl.thread_id = loaded.thread_id
    repl.renderer = repl.renderer_factory()
    repl.console.print(format_resume_banner(loaded))
    # 释放旧锁放最后（确保新状态已稳定）
    if old_stack is not None:
        try:
            old_stack.close()
        except Exception:
            logger.warning("release old resume lock failed", exc_info=True)
    return False


@_register("sessions", "列出本目录所有 session")
async def _cmd_sessions(repl: "Repl", args: list[str]) -> bool:
    """打表:TTY 走 rich.Table,非 TTY 走 TSV。复用 CLI 入口的同一函数。"""
    if isinstance(repl.session_store, NullSessionStore):
        repl.console.print("[yellow]archive not enabled[/yellow]")
        return False
    list_sessions_command(repl.session_store, repl.console)
    return False


# 触发 slash_mcp 里的 @_register 副作用(装饰器往 _COMMANDS 塞项)
# 放在最后是为了保证前面 slash.py 自身的命令注册先完成。
import agent_lg.cli.slash_mcp  # noqa: F401
import agent_lg.cli.slash_skill  # noqa: E402,F401  末尾 import 触发 @_register 副作用


async def dispatch(line: str, repl: "Repl") -> bool:
    """解析 `/name [args...]` 并调用注册的命令。

    Returns:
        True 表示让 REPL run() 退出；False 表示继续下一轮输入。
    """
    parts = line[1:].strip().split()
    name = parts[0] if parts else ""
    args = parts[1:]
    cmd = _COMMANDS.get(name)
    if cmd is None:
        repl.console.print(f"[red]未知命令：/{name}[/red]（输入 /help 看可用命令）")
        return False
    return await cmd(repl, args)

