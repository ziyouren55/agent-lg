"""最小 REPL 子进程驱动，用于真 SIGINT e2e 测试。

不拉 langgraph / langchain：构造一个 _NoOpApp stub 喂给 Repl，让 prompt_toolkit
在 stdin 等输入。这样子进程 < 1s 启动，可发真 SIGINT 验证：
- 第 1 次 SIGINT：空闲提示符 → 抛 KI → run() catch → "bye" + return → 进程退出
- 第 2 次 SIGINT（如适用）：进程应已结束，不该有 threading traceback

用法：tests/e2e/test_repl_sigint.py 用 subprocess.Popen 起这个文件，
然后 os.kill(pid, SIGINT)。
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from rich.console import Console

from agent_lg.cli.render import default_renderer_factory
from agent_lg.cli.repl import Repl
from agent_lg.cli.stdin_source import StdinInputSource


class _NoOpApp:
    """最小 LangGraph CompiledStateGraph stub。

    本 e2e 测的是输入侧（prompt_async + SIGINT），不会触发 astream_events
    和状态相关方法——但提供 stub 以防 /clear 之类的副路径走到。
    """

    def astream_events(
        self, inputs: dict, *, config: dict, version: str
    ) -> AsyncIterator[dict]:
        async def gen() -> AsyncIterator[dict]:
            return
            yield  # 让 gen 成为 async generator

        return gen()

    def get_state(self, config: dict) -> Any:
        snap = type("S", (), {})()
        snap.values = {"transcript": []}
        return snap

    def update_state(self, config: dict, values: dict) -> None:
        return None


class _FakeSlowApp:
    """astream_events 内 sleep 2s，模拟可被 cancel 的长任务。

    其余 protocol 方法照抄 _NoOpApp。
    """

    async def astream_events(self, *_args, **_kwargs):
        await asyncio.sleep(2)
        # 让 generator 协议成立，永远到不了这里（任务期 Ctrl+C 会先 cancel）
        if False:  # pragma: no cover
            yield None

    def get_state(self, *_args, **_kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(values={"transcript": []})

    def update_state(self, *_args, **_kwargs):
        return None


async def _main() -> None:
    import os as _os

    console = Console()
    if _os.environ.get("AGENT_LG_DRIVER_SLOW") == "1":
        app = _FakeSlowApp()
    else:
        app = _NoOpApp()

    loop = asyncio.get_running_loop()

    # forward reference：StdinInputSource 构造时要 has_current_turn callable，
    # 但 has_current_turn 要读 repl._current_turn_task。用 closure + dict
    # 占位解决（与 run_repl 工厂同构）。
    repl_holder: dict[str, "Repl | None"] = {"repl": None}

    def has_current_turn() -> bool:
        r = repl_holder["repl"]
        return (
            r is not None
            and r._current_turn_task is not None
            and not r._current_turn_task.done()
        )

    source = StdinInputSource(loop=loop, has_current_turn=has_current_turn)
    repl = Repl(
        app=app,  # type: ignore[arg-type]
        console=console,
        renderer_factory=default_renderer_factory(console),
        source=source,
    )
    repl_holder["repl"] = repl
    await repl.run()


if __name__ == "__main__":
    asyncio.run(_main())
