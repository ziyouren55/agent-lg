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
    return True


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
            "[bold]recursion config[/bold] (REPL 进程态):\n"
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
                "[red]/recursion set 用法:/recursion set <field> <int>[/red]"
            )
            return False
        field, raw_value = args[1], args[2]
        valid_fields = {"soft_limit", "extension_grants", "extension_size", "hard_ceiling"}
        if field not in valid_fields:
            repl.console.print(
                f"[red]未知字段:{field}[/red] (可选:{sorted(valid_fields)})"
            )
            return False
        try:
            value = int(raw_value)
        except ValueError:
            repl.console.print(f"[red]值必须是整数:{raw_value}[/red]")
            return False
        new_cfg = replace(cfg, **{field: value})
        try:
            new_cfg.validate()
        except ConfigError as exc:
            repl.console.print(f"[red]ConfigError:{exc}[/red]")
            return False
        # 保留 grants_used(set 不重置)
        new_cfg.grants_used = cfg.grants_used
        repl.recursion_config = new_cfg
        repl.console.print(f"[green]已更新 {field} = {value}[/green]")
        return False

    if sub == "preset":
        if len(args) < 2:
            repl.console.print(
                f"[red]/recursion preset 需要名字[/red] (可选:{sorted(PRESETS)})"
            )
            return False
        name = args[1]
        if name not in PRESETS:
            repl.console.print(
                f"[red]未知 preset:{name}[/red] (可选:{sorted(PRESETS)})"
            )
            return False
        repl.recursion_config = RuntimeRecursionConfig(**PRESETS[name])
        repl.console.print(f"[green]已切换到 preset:{name}[/green]")
        return False

    repl.console.print(
        f"[red]未知子命令:{sub}[/red] (可选:show | set | preset)"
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

