"""run_turn 续杯路径测试。

_ExtendingApp 是 fake graph: astream_events 第 N 次调用前抛 GraphRecursionError,
之后正常 yield 一组完成事件。aget_state 返回 metadata.step。
"""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest

from langgraph.errors import GraphRecursionError

from agent_lg.runtime import run_turn
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.transcript import (
    AssistantText,
    StepFinish,
    ToolCall,
    ToolResult,
    UserText,
)


class _ExtendingApp:
    """续杯路径 fake。

    Args:
        raise_on_calls: 哪几次 astream_events 调用要 raise(1-based)
        final_events: 最后一次成功调用 yield 的事件
        snapshot_step: 每次 aget_state 返回的 metadata.step(模拟 checkpoint 步数)
        snapshot_transcript: 每次 aget_state 返回的 transcript
    """

    def __init__(
        self,
        *,
        raise_on_calls: list[int],
        final_events: list[dict] | None = None,
        snapshot_step: int = 50,
        snapshot_transcript: list[Any] | None = None,
    ) -> None:
        self._raise_on_calls = set(raise_on_calls)
        self._final_events = final_events or [{"event": "on_chat_model_end"}]
        self._snapshot_step = snapshot_step
        self._snapshot_transcript = snapshot_transcript or [UserText(content="hi")]
        self.call_count = 0
        self.received_configs: list[dict] = []
        self.received_inputs: list[Any] = []
        self.update_state_calls: list[tuple[Any, Any]] = []

    def astream_events(
        self,
        inputs: Any,
        *,
        config: dict[str, Any] | None = None,
        version: str = "v2",
    ):
        self.call_count += 1
        self.received_configs.append(copy.deepcopy(config) if config else {})
        self.received_inputs.append(inputs)
        should_raise = self.call_count in self._raise_on_calls
        events = list(self._final_events)

        async def gen():
            if should_raise:
                if False:
                    yield  # type: ignore[unreachable]
                raise GraphRecursionError(f"limit reached call={self.call_count}")
            for ev in events:
                yield ev

        return gen()

    async def aget_state(self, config: Any) -> Any:
        class _Snap:
            def __init__(self, step: int, transcript: list[Any]) -> None:
                self.values = {"transcript": list(transcript)}
                self.metadata = {"step": step}

        return _Snap(self._snapshot_step, self._snapshot_transcript)

    async def aupdate_state(self, config: Any, values: Any) -> None:
        self.update_state_calls.append((config, values))


async def test_extension_grants_one_then_succeeds(monkeypatch) -> None:
    """soft=10/grants=2/size=10: 第一次 raise, 续杯, 第二次成功。
    断言: 1 次 on_extension_granted, 0 次 on_recursion_limit, 0 次补偿写入。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=10, hard_ceiling=100
    )
    app = _ExtendingApp(raise_on_calls=[1], snapshot_step=10)

    events = [
        ev async for ev in run_turn(
            app, "hi", thread_id="t1", recursion_config=cfg
        )
    ]

    granted = [ev for ev in events if ev.get("event") == "on_extension_granted"]
    rl = [ev for ev in events if ev.get("event") == "on_recursion_limit"]
    assert len(granted) == 1
    assert len(rl) == 0
    assert granted[0]["data"] == {
        "grant_no": 1,
        "grants_total": 2,
        "new_limit": 10,
        "step": 10,
        "hard_ceiling": 100,
    }
    # 续杯过程不写 transcript
    assert app.update_state_calls == []
    # 第二次 astream_events 用 input=None(resume)
    assert app.received_inputs[1] is None
    # cfg.grants_used 已加
    assert cfg.grants_used == 1


async def test_extension_grants_exhausted_writes_compensation(monkeypatch) -> None:
    """grants=1, 第一次 raise→续, 第二次 raise→红面板 reason=grants_exhausted。
    断言: 1 黄 1 红, 补偿 Parts 写入(AssistantText + StepFinish)。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=1, extension_size=10, hard_ceiling=100
    )
    app = _ExtendingApp(raise_on_calls=[1, 2], snapshot_step=20)

    events = [
        ev async for ev in run_turn(
            app, "hi", thread_id="t1", recursion_config=cfg
        )
    ]

    granted = [ev for ev in events if ev.get("event") == "on_extension_granted"]
    rl = [ev for ev in events if ev.get("event") == "on_recursion_limit"]
    assert len(granted) == 1
    assert len(rl) == 1
    assert rl[0]["data"]["reason"] == "grants_exhausted"
    assert rl[0]["data"]["step"] == 20
    # 补偿写入
    assert len(app.update_state_calls) == 1
    _, values = app.update_state_calls[0]
    parts = values["transcript"]
    # 无孤儿: AssistantText + StepFinish
    assert len(parts) == 2
    assert isinstance(parts[0], AssistantText)
    assert isinstance(parts[1], StepFinish)
    assert parts[1].reason == "recursion_limit"


async def test_extension_blocked_by_hard_ceiling(monkeypatch) -> None:
    """grants=99/ceiling=15, 撞顶时 step=11, 11+10=21 > 15 → 红面板 reason=hard_ceiling。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=99, extension_size=10, hard_ceiling=15
    )
    app = _ExtendingApp(raise_on_calls=[1], snapshot_step=11)

    events = [
        ev async for ev in run_turn(
            app, "hi", thread_id="t1", recursion_config=cfg
        )
    ]

    granted = [ev for ev in events if ev.get("event") == "on_extension_granted"]
    rl = [ev for ev in events if ev.get("event") == "on_recursion_limit"]
    assert len(granted) == 0
    assert len(rl) == 1
    assert rl[0]["data"]["reason"] == "hard_ceiling"
    assert rl[0]["data"]["step"] == 11


async def test_extension_zero_grants_means_off(monkeypatch) -> None:
    """grants=0, 第一次 raise 直接红面板 reason=grants_exhausted, 0 黄。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=0, extension_size=10, hard_ceiling=10
    )
    app = _ExtendingApp(raise_on_calls=[1], snapshot_step=10)

    events = [
        ev async for ev in run_turn(
            app, "hi", thread_id="t1", recursion_config=cfg
        )
    ]

    granted = [ev for ev in events if ev.get("event") == "on_extension_granted"]
    rl = [ev for ev in events if ev.get("event") == "on_recursion_limit"]
    assert len(granted) == 0
    assert len(rl) == 1
    assert rl[0]["data"]["reason"] == "grants_exhausted"


async def test_extension_compensation_handles_orphan_tool_calls(monkeypatch) -> None:
    """硬退路径: 孤儿 ToolCall 各补一条 error ToolResult, 与现状 §4.3 一致。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=0, extension_size=10, hard_ceiling=10
    )
    transcript = [
        UserText(content="hi"),
        ToolCall(tool_call_id="c1", tool_name="run_shell", args={}),
    ]
    app = _ExtendingApp(
        raise_on_calls=[1], snapshot_step=10, snapshot_transcript=transcript
    )

    [
        ev async for ev in run_turn(
            app, "hi", thread_id="t1", recursion_config=cfg
        )
    ]

    assert len(app.update_state_calls) == 1
    _, values = app.update_state_calls[0]
    parts = values["transcript"]
    assert len(parts) == 3
    assert isinstance(parts[0], ToolResult)
    assert parts[0].tool_call_id == "c1"
    assert parts[0].status == "error"


async def test_run_turn_resets_grants_each_call(monkeypatch) -> None:
    """run_turn 入口必须 reset_grants(): 同一 cfg 跑两轮, grants_used 不累计。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=10, hard_ceiling=100
    )
    cfg.grants_used = 99  # 模拟上轮残留

    app = _ExtendingApp(raise_on_calls=[], snapshot_step=5)
    [
        ev async for ev in run_turn(
            app, "hi", thread_id="t1", recursion_config=cfg
        )
    ]
    assert cfg.grants_used == 0


async def test_run_turn_falls_back_to_settings_when_no_config(monkeypatch) -> None:
    """recursion_config=None 时从 settings 构 RuntimeRecursionConfig 即用即弃。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("REACT_SOFT_LIMIT", "33")
    monkeypatch.setenv("REACT_EXTENSION_GRANTS", "0")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app = _ExtendingApp(raise_on_calls=[])
    [ev async for ev in run_turn(app, "hi", thread_id="t1")]

    assert app.received_configs[0]["recursion_limit"] == 33


async def test_extension_preserves_thread_id_in_config(monkeypatch) -> None:
    """续杯时 config 只更新 recursion_limit, 不替换整个 dict, configurable.thread_id 保留。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=20, hard_ceiling=100
    )
    app = _ExtendingApp(raise_on_calls=[1], snapshot_step=10)

    [
        ev async for ev in run_turn(
            app, "hi", thread_id="t-preserve", recursion_config=cfg
        )
    ]

    # First call: soft_limit
    assert app.received_configs[0]["recursion_limit"] == 10
    assert app.received_configs[0]["configurable"]["thread_id"] == "t-preserve"
    # Second call (after extension): extension_size, thread_id still there
    assert app.received_configs[1]["recursion_limit"] == 20
    assert app.received_configs[1]["configurable"]["thread_id"] == "t-preserve"


async def test_extension_skipped_when_no_thread_id(monkeypatch) -> None:
    """oneshot 模式 (thread_id=None): 撞 GraphRecursionError 不能 resume, 直接红面板退。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app = _ExtendingApp(raise_on_calls=[1])  # 第 1 段就撞 (oneshot 无 retry 机会)
    cfg = RuntimeRecursionConfig(
        soft_limit=5, extension_grants=3, extension_size=5, hard_ceiling=100
    )
    events = [
        ev async for ev in run_turn(app, "hi", recursion_config=cfg)  # 不传 thread_id
    ]
    granted = [ev for ev in events if ev.get("event") == "on_extension_granted"]
    rl = [ev for ev in events if ev.get("event") == "on_recursion_limit"]
    assert len(granted) == 0, "oneshot 不应有续杯"
    assert len(rl) == 1
    assert rl[0]["data"]["reason"] == "grants_exhausted"
    # update_state 不能调: 没有 thread_id 也就没有 checkpoint
    assert app.update_state_calls == []


async def test_cancel_during_extension(monkeypatch) -> None:
    """spec §9.2: 第一次 raise GraphRecursionError 进入续杯,
    第二次 astream_events 入口 raise CancelledError, while 不能吞它。

    保证 Ctrl+C 优先级 > 续杯: CancelledError 不被 except GraphRecursionError 截。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    class _CancelOnSecondCall:
        """第 1 次调用 raise GraphRecursionError, 第 2 次 raise CancelledError。"""

        def __init__(self) -> None:
            self.call_count = 0
            self.update_state_calls: list[tuple[Any, Any]] = []

        def astream_events(
            self,
            inputs: Any,
            *,
            config: dict[str, Any] | None = None,
            version: str = "v2",
        ):
            self.call_count += 1
            n = self.call_count

            async def gen():
                if False:
                    yield  # type: ignore[unreachable]
                if n == 1:
                    raise GraphRecursionError("limit reached")
                # 第二次:模拟 astream_events 入口处被 cancel
                raise asyncio.CancelledError()

            return gen()

        async def aget_state(self, config: Any) -> Any:
            class _Snap:
                values = {"transcript": [UserText(content="hi")]}
                metadata = {"step": 10}

            return _Snap()

        async def aupdate_state(self, config: Any, values: Any) -> None:
            self.update_state_calls.append((config, values))

    cfg = RuntimeRecursionConfig(
        soft_limit=10, extension_grants=2, extension_size=10, hard_ceiling=100
    )
    app = _CancelOnSecondCall()

    granted_events: list[dict] = []
    with pytest.raises(asyncio.CancelledError):
        async for ev in run_turn(
            app, "hi", thread_id="t-cancel", recursion_config=cfg
        ):
            if ev.get("event") == "on_extension_granted":
                granted_events.append(ev)

    # 续杯黄面板已发出, 说明第一次 GraphRecursionError 被正常处理
    assert len(granted_events) == 1
    # 第二次调用确实发生了(CancelledError 是从 astream_events 抛的)
    assert app.call_count == 2
