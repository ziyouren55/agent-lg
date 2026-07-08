"""run_agent_stream 内核独立单测(Phase 2B 分支 A 第 4 步)。

run_agent_stream 是从 run_turn 抽出的内核,不认识 archive / sink。
Phase 2B subagent executor 会直接消费本函数,所以需要独立护栏 —— 若
executor 出问题,先看这些测能不能红。

现有 run_turn 测(test_turn.py + test_turn_extension.py = 24 条)保守
run_turn 契约;本文件保 run_agent_stream 契约。两者互补。

设计:
- FakeGraph 只实现 astream_events + aget_state(不复用 test_turn 的
  _FakeApp 是为了让本文件独立不牵连 run_turn 现有测)
- compensator 用 mock 记录调用次数与参数,与真 _emit_... 完全解耦

关联 spec: mydocs/specs/2026-07-08-subagent-design.md §2.1
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langgraph.errors import GraphRecursionError

from agent_lg.runtime import (
    CancellationToken,
    current_token,
    run_agent_stream,
)
from agent_lg.runtime.cancellation import _SENTINEL
from agent_lg.runtime.recursion import RuntimeRecursionConfig


# ─────────────────────────────────────────────────────────────
# FakeGraph 桩件
# ─────────────────────────────────────────────────────────────


class _StreamingFakeGraph:
    """回放预设 astream_events 序列。

    behaviors 是一个 list of callable 或 list of events:
    - callable: 收到 (call_index, inputs, config) → 返回 async iterable
        或 raise
    - list of events: 顺序 yield 一组静态事件

    最常见用法:
        _StreamingFakeGraph([[{"event": "on_chat_model_end"}]])
        _StreamingFakeGraph([_raise_recursion_once, [{"event": "on_ok"}]])
    """

    def __init__(
        self,
        behaviors: list[object],
        *,
        snapshot_step: int = 0,
    ) -> None:
        self._behaviors = behaviors
        self._snapshot_step = snapshot_step
        self.call_count = 0
        self.received_configs: list[dict[str, Any]] = []
        self.received_inputs: list[Any] = []

    def astream_events(
        self,
        inputs: Any,
        *,
        config: dict[str, Any] | None = None,
        version: str = "v2",
    ):
        self.call_count += 1
        idx = self.call_count - 1
        self.received_configs.append(dict(config) if config else {})
        self.received_inputs.append(inputs)

        if idx >= len(self._behaviors):
            # 用尽 → 空 stream(表示 turn 收尾)
            async def _empty():
                if False:  # pragma: no cover
                    yield None
            return _empty()

        behavior = self._behaviors[idx]

        if callable(behavior):
            result = behavior(idx, inputs, config)
            # callable 可以直接 raise(GraphRecursionError 等)—— 这一步
            # 已经在 result 求值时触发
            return result

        events = behavior

        async def _gen():
            for ev in events:  # type: ignore[union-attr]
                yield ev

        return _gen()

    async def aget_state(self, config: dict[str, Any]) -> Any:
        # 用 SimpleNamespace 模拟 langgraph StateSnapshot
        from types import SimpleNamespace
        return SimpleNamespace(
            values={"transcript": []},
            metadata={"step": self._snapshot_step},
        )


def _raises_graph_recursion(_idx: int, _inputs: Any, _config: dict[str, Any] | None):
    """behavior helper:该次调用 raise GraphRecursionError。"""
    raise GraphRecursionError("simulated recursion")


# ─────────────────────────────────────────────────────────────
# 测试用例
# ─────────────────────────────────────────────────────────────


async def test_run_agent_stream_basic_flow() -> None:
    """基础事件流:app.astream_events 的事件原样 yield 到 caller。"""
    graph = _StreamingFakeGraph([
        [{"event": "on_a"}, {"event": "on_b"}, {"event": "on_c"}],
    ])
    events = [
        ev async for ev in run_agent_stream(
            graph,  # type: ignore[arg-type]
            inputs={"transcript": []},
            config={"recursion_limit": 50},
        )
    ]
    assert events == [
        {"event": "on_a"},
        {"event": "on_b"},
        {"event": "on_c"},
    ]


async def test_run_agent_stream_recursion_compensator_called() -> None:
    """GraphRecursionError → on_recursion_compensate 被调 1 次,参数正确。"""
    graph = _StreamingFakeGraph(
        [_raises_graph_recursion],
        snapshot_step=42,
    )
    calls: list[dict[str, Any]] = []
    synthetic_event = {"event": "on_recursion_limit", "data": {"custom": True}}

    async def fake_recursion_cb(
        *, app: Any, config: dict[str, Any],
        thread_id: str | None,
        reason: str, step: int, soft_limit: int,
    ) -> dict[str, Any]:
        calls.append({
            "app": app, "config": config, "thread_id": thread_id,
            "reason": reason, "step": step, "soft_limit": soft_limit,
        })
        return synthetic_event

    events = [
        ev async for ev in run_agent_stream(
            graph,  # type: ignore[arg-type]
            inputs={"transcript": []},
            config={
                "recursion_limit": 50,
                "configurable": {"thread_id": "abc"},
            },
            recursion_config=RuntimeRecursionConfig(
                soft_limit=50, extension_grants=0,
                extension_size=25, hard_ceiling=100,
            ),
            on_recursion_compensate=fake_recursion_cb,
        )
    ]

    assert events == [synthetic_event]
    assert len(calls) == 1
    call = calls[0]
    assert call["thread_id"] == "abc"
    assert call["reason"] == "grants_exhausted"  # extension_grants=0 → 立即用尽
    assert call["step"] == 42
    assert call["soft_limit"] == 50


async def test_run_agent_stream_cancel_compensator_called() -> None:
    """CancelledError → on_cancel_compensate 被调 1 次,函数最终 re-raise。"""
    def _cancelling_stream(_idx: int, _inputs: Any, _config: dict[str, Any] | None):
        async def _gen():
            yield {"event": "on_partial"}
            raise asyncio.CancelledError()
        return _gen()

    graph = _StreamingFakeGraph([_cancelling_stream])

    cancel_calls: list[dict[str, Any]] = []

    async def fake_cancel_cb(
        *, app: Any, config: dict[str, Any], reason: str,
    ) -> None:
        cancel_calls.append({"app": app, "config": config, "reason": reason})

    collected: list[dict[str, Any]] = []
    with pytest.raises(asyncio.CancelledError):
        async for ev in run_agent_stream(
            graph,  # type: ignore[arg-type]
            inputs={"transcript": []},
            config={
                "recursion_limit": 50,
                "configurable": {"thread_id": "xyz"},
            },
            on_cancel_compensate=fake_cancel_cb,
        ):
            collected.append(ev)

    # 至少一个真事件被 yield;on_cancelled 合成事件也应有(compensator 内部
    # 补完后 yield 前 CancelledError 未再打断的话)
    assert {"event": "on_partial"} in collected
    assert len(cancel_calls) == 1
    assert cancel_calls[0]["reason"] == "user_interrupt"


async def test_run_agent_stream_no_compensators_still_works() -> None:
    """不传 compensator 时,GraphRecursionError 路径静默 break(oneshot 场景);
    CancelledError 直接 re-raise。这是内核对"caller 完全不需要补偿"场景的兼容。
    """
    # 场景 1: 无 compensator + GraphRecursionError(oneshot, thread_id 为空)
    graph_recursion = _StreamingFakeGraph([_raises_graph_recursion])
    events_r = [
        ev async for ev in run_agent_stream(
            graph_recursion,  # type: ignore[arg-type]
            inputs={"transcript": []},
            config={"recursion_limit": 50},  # 无 configurable.thread_id
            recursion_config=RuntimeRecursionConfig(
                soft_limit=50, extension_grants=0,
                extension_size=25, hard_ceiling=100,
            ),
        )
    ]
    assert events_r == []  # 无 compensator → 无合成事件 yield

    # 场景 2: 无 compensator + CancelledError → re-raise
    def _cancelling_stream(_idx: int, _inputs: Any, _config: dict[str, Any] | None):
        async def _gen():
            raise asyncio.CancelledError()
            yield  # pragma: no cover
        return _gen()

    graph_cancel = _StreamingFakeGraph([_cancelling_stream])
    with pytest.raises(asyncio.CancelledError):
        async for _ in run_agent_stream(
            graph_cancel,  # type: ignore[arg-type]
            inputs={"transcript": []},
            config={
                "recursion_limit": 50,
                "configurable": {"thread_id": "y"},
            },
        ):
            pass


async def test_run_agent_stream_token_context() -> None:
    """token 通过 _set_current_token 注入 ContextVar,工具 current_token() 拿到。

    验证:在 astream_events 内部触达点(fake graph 的 behavior 里)调
    current_token() 应返回传入的 token 实例;传 None 时应是 _SENTINEL。
    """
    captured: list[CancellationToken] = []

    def _capturing_stream(_idx: int, _inputs: Any, _config: dict[str, Any] | None):
        # 模拟"工具入口"点:在 astream_events 迭代期间(即 async for 消费 gen 时)
        # 拿 current_token()。相比放在 astream_events 同步调用时,这里更贴近工具
        # 真实场景 —— 工具是在 async for 迭代期间被调用的,不在 astream_events
        # 同步调用时。守护"token 在 stream iteration 期间可用"这个契约。

        async def _gen():
            captured.append(current_token())
            yield {"event": "on_probe"}
        return _gen()

    # 场景 1: 传 token
    token = CancellationToken()
    graph1 = _StreamingFakeGraph([_capturing_stream])
    async for _ in run_agent_stream(
        graph1,  # type: ignore[arg-type]
        inputs={"transcript": []},
        config={"recursion_limit": 50},
        token=token,
    ):
        pass
    assert len(captured) == 1
    assert captured[0] is token

    # 场景 2: 不传 token → _SENTINEL
    captured.clear()
    graph2 = _StreamingFakeGraph([_capturing_stream])
    async for _ in run_agent_stream(
        graph2,  # type: ignore[arg-type]
        inputs={"transcript": []},
        config={"recursion_limit": 50},
    ):
        pass
    assert len(captured) == 1
    assert captured[0] is _SENTINEL
