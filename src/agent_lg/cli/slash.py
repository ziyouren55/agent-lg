"""斜杠命令注册表 + dispatch。

新增命令零侵入：写一个被 @_register("name", help) 装饰的函数即可。
命令签名：async (repl: Repl, args: list[str]) -> bool —— 返回 True 让 REPL 退出。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Awaitable, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl


_SlashCommand = Callable[["Repl", list[str]], Awaitable[bool]]
_COMMANDS: dict[str, _SlashCommand] = {}
_HELP_TEXT: dict[str, str] = {}


def _register(name: str, help_text: str) -> Callable[[_SlashCommand], _SlashCommand]:
    def deco(fn: _SlashCommand) -> _SlashCommand:
        _COMMANDS[name] = fn
        _HELP_TEXT[name] = help_text
        return fn

    return deco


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
    """展示 prune 后实际将发送给 LLM 的上下文统计，并 dump 完整内容到文件。"""
    import datetime
    import os
    from pathlib import Path

    import json

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from agent_lg.compaction.estimate import estimate_chars
    from agent_lg.context.prune import prune_parts_for_llm
    from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT
    from agent_lg.transcript import Transcript

    # 1. 读取当前 transcript
    try:
        state = await repl.app.aget_state(repl.config)
        transcript = state.values.get("transcript", [])
    except Exception as exc:
        repl.console.print(f"[red]读取 state 失败：{exc}[/red]")
        return False

    if not transcript:
        repl.console.print("[dim]transcript 为空，尚无上下文。[/dim]")
        return False

    # 2. prune — 模拟下一次 call_llm 前的截断
    settings = repl.settings
    if settings is not None:
        keep_turns = settings.prune_keep_turns
        max_chars = settings.tool_output_max_chars_for_llm
        protected = frozenset(settings.protected_tools_for_llm)
    else:
        keep_turns, max_chars, protected = 2, 2000, frozenset({"task_write"})

    pruned_parts, prune_stats = prune_parts_for_llm(
        transcript,
        keep_turns=keep_turns,
        tool_output_max_chars=max_chars,
        protected_tools=protected,
    )

    # 3. derive_for_llm — 得到实际 messages(不含 system prompt,system 在 client 层 prepend)
    messages = Transcript.from_parts(pruned_parts).derive_for_llm()

    def _message_full_chars(m: object) -> int:
        """计算一条 message 的有效字符数,AI message 包含 tool_calls args。"""
        content_str = m.content if isinstance(m.content, str) else str(m.content)  # type: ignore[union-attr]
        c = len(content_str)
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                c += len(json.dumps(tc.get("args", {}), ensure_ascii=False))
                c += len(tc.get("name", ""))
        return c

    # 4. 统计各类型 message 数量和字符数(含 system prompt)
    system_prompt_chars = len(DEFAULT_REACT_SYSTEM_PROMPT)
    counts: dict[str, int] = {"system": 1, "human": 0, "ai": 0, "tool": 0, "other": 0}
    chars_by_type: dict[str, int] = {"system": system_prompt_chars, "human": 0, "ai": 0, "tool": 0, "other": 0}
    total_chars = system_prompt_chars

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

    # 5. 打印统计到 console
    repl.console.print()
    repl.console.print("[bold]上下文统计（prune 后，即将发送给 LLM）[/bold]")
    repl.console.print(f"  messages: {len(messages)} 条")
    repl.console.print(f"  system:   {counts['system']} 条  ({chars_by_type['system']:,} chars)")
    repl.console.print(f"  human:    {counts['human']} 条  ({chars_by_type['human']:,} chars)")
    repl.console.print(f"  ai:       {counts['ai']} 条  ({chars_by_type['ai']:,} chars)")
    repl.console.print(f"  tool:     {counts['tool']} 条  ({chars_by_type['tool']:,} chars)")
    repl.console.print(f"  总字符:   {total_chars:,}  (~{est_tokens:,} tokens 估算)")
    if last_tokens > 0:
        repl.console.print(f"  上次 LLM 真实 input_tokens: {last_tokens:,}")
    if prune_stats.changed:
        repl.console.print(
            f"  [dim]prune 截断了 {prune_stats.truncated_tool_messages} 条 ToolResult"
            f"（节省 {prune_stats.chars_saved:,} chars）[/dim]"
        )
    repl.console.print()

    # 6. dump 完整内容到 logs/context/
    log_dir = Path(settings.log_dir if settings else "logs") / "context"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
    out_path = log_dir / f"context_{ts}.txt"

    lines: list[str] = []
    lines.append(f"=== context dump {datetime.datetime.now().isoformat()} ===")
    lines.append(f"thread_id: {repl.thread_id}")
    lines.append(f"messages: {len(messages) + 1}  total_chars: {total_chars}  est_tokens: {est_tokens}")
    lines.append(f"  (含 system prompt {system_prompt_chars:,} chars + {len(messages)} 条对话 messages)")
    if last_tokens > 0:
        lines.append(f"last_input_tokens (real): {last_tokens}")
    lines.append("")

    # [0] system prompt(由 DefaultLLMClient.call 在 call 时 prepend,不在 transcript 里)
    lines.append(f"── [0] SYSTEM (prompt, {system_prompt_chars:,} chars) ──")
    lines.append(DEFAULT_REACT_SYSTEM_PROMPT)
    lines.append("")

    for i, m in enumerate(messages):
        if isinstance(m, SystemMessage):
            label = "SYSTEM"
        elif isinstance(m, HumanMessage):
            label = "HUMAN"
        elif isinstance(m, AIMessage):
            label = f"AI" + (f" [tool_calls={len(m.tool_calls)}]" if m.tool_calls else "")
        elif isinstance(m, ToolMessage):
            label = f"TOOL [{getattr(m, 'name', '?')}]"
        else:
            label = type(m).__name__.upper()

        content_str = m.content if isinstance(m.content, str) else str(m.content)
        # AIMessage 可能 content="" 但 tool_calls 非空,补上工具调用信息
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

