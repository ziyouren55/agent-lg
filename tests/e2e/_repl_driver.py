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

    async def aget_state(self, config: dict) -> Any:
        # repl.py::_refresh_context_status 读 aget_state (async 版本),
        # 与 get_state 保持同构返回。
        return self.get_state(config)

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

    async def aget_state(self, *_args, **_kwargs):
        # 与 get_state 同构;repl.py::_refresh_context_status 读 async 版本。
        return self.get_state(*_args, **_kwargs)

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

    # 方案三(2026-07-07)后:StdinInputSource 不再需要 has_current_turn。
    # driver 与生产代码 run_repl 签名保持一致,不再构造 forward-reference
    # 闭包。
    source = StdinInputSource(loop=loop)
    repl = Repl(
        app=app,  # type: ignore[arg-type]
        console=console,
        renderer_factory=default_renderer_factory(console),
        source=source,
    )
    await repl.run()


if __name__ == "__main__":
    asyncio.run(_main())
