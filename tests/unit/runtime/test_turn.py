"""run_turn 行为测试：用 _FakeApp 替代真 graph，验证：
- 事件流原样透传
- inputs 正确拼装（包含 reflection_count=0 / reflection_events=[]）
- thread_id 正确进入 config
- 不传 thread_id 时 config 为 None
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from agent_lg.runtime import run_turn


class _FakeApp:
    """记录 astream_events 收到的 inputs / config，回放预设事件。"""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.received_inputs: dict[str, Any] | None = None
        self.received_config: dict[str, Any] | None = None
        self._events = events

    def astream_events(
        self,
        inputs: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        version: str = "v2",
    ):
        self.received_inputs = inputs
        self.received_config = config

        async def gen():
            for ev in self._events:
                yield ev

        return gen()


async def test_run_turn_yields_events_from_app() -> None:
    app = _FakeApp(events=[{"event": "on_chat_model_end"}])
    out = [ev async for ev in run_turn(app, "hi")]  # type: ignore[arg-type]
    assert out == [{"event": "on_chat_model_end"}]


async def test_run_turn_uses_initial_react_state() -> None:
    app = _FakeApp(events=[])
    [ev async for ev in run_turn(app, "hi")]  # type: ignore[arg-type]
    assert app.received_inputs is not None
    assert app.received_inputs["reflection_count"] == 0
    assert app.received_inputs["reflection_events"] == []
    msgs = app.received_inputs["messages"]
    assert len(msgs) == 1
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "hi"


async def test_run_turn_threads_thread_id_into_config() -> None:
    app = _FakeApp(events=[])
    [ev async for ev in run_turn(app, "hi", thread_id="abc")]  # type: ignore[arg-type]
    assert app.received_config == {"configurable": {"thread_id": "abc"}}


async def test_run_turn_no_thread_id_passes_none_config() -> None:
    app = _FakeApp(events=[])
    [ev async for ev in run_turn(app, "hi")]  # type: ignore[arg-type]
    assert app.received_config is None
