"""oneshot 流程测试：用 FakeApp 替代真 graph + FakeRenderer 替代 PanelRenderer，
验证流程串联正确、异常自然冒泡。
"""

from __future__ import annotations

from argparse import Namespace
from typing import AsyncIterator, NoReturn

import pytest

from agent_lg.cli import oneshot as oneshot_mod
from agent_lg.errors import ConfigError


class _FakeRenderer:
    """记录 render() 是否被调以及消费了多少事件。"""

    def __init__(self) -> None:
        self.consumed: list[dict] = []
        self.finalize_calls = 0

    async def render(self, events: AsyncIterator[dict]) -> None:
        async for ev in events:
            self.consumed.append(ev)

    async def finalize(self) -> None:
        self.finalize_calls += 1


class _FakeApp:
    def __init__(self, events: list[dict] | None = None, *, raise_exc: Exception | None = None) -> None:
        self._events = events or []
        self._raise = raise_exc

    def astream_events(self, inputs: dict, *, version: str = "v2") -> AsyncIterator[dict]:
        events = self._events
        raise_exc = self._raise

        async def gen() -> AsyncIterator[dict]:
            if raise_exc:
                raise raise_exc
            for ev in events:
                yield ev

        return gen()


async def test_oneshot_runs_to_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_app = _FakeApp(events=[{"event": "on_chat_model_end", "data": {"output": None}}])
    fake_renderer = _FakeRenderer()
    monkeypatch.setattr(oneshot_mod, "_build_oneshot_app", lambda: fake_app)
    monkeypatch.setattr(oneshot_mod, "_build_oneshot_renderer", lambda console, debug: fake_renderer)
    monkeypatch.setattr(oneshot_mod, "load_dotenv", lambda: None)

    await oneshot_mod.run_oneshot(Namespace(prompt="hello", debug=False))

    assert len(fake_renderer.consumed) == 1


async def test_oneshot_propagates_agent_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """决策 #12：单次模式不 catch 任何异常。ConfigError 必须冒泡。"""

    def _boom() -> NoReturn:
        raise ConfigError("missing LLM_API_KEY")

    monkeypatch.setattr(oneshot_mod, "_build_oneshot_app", _boom)
    monkeypatch.setattr(oneshot_mod, "load_dotenv", lambda: None)

    with pytest.raises(ConfigError, match="missing LLM_API_KEY"):
        await oneshot_mod.run_oneshot(Namespace(prompt="hello", debug=False))
