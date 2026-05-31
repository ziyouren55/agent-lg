"""run_turn 行为测试：用 _FakeApp 替代真 graph，验证：
- 事件流原样透传
- inputs 正确拼装（包含 reflection_count=0 / reflection_events=[]）
- thread_id 正确进入 config
- 不传 thread_id 时 config 为 None
"""

from __future__ import annotations

import asyncio
from typing import Any

from agent_lg.runtime import CancellationToken, current_token, run_turn
from agent_lg.runtime.cancellation import _SENTINEL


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
    # Step 8.3: messages 字段已从 schema 移除
    assert "messages" not in app.received_inputs
    transcript = app.received_inputs["transcript"]
    assert len(transcript) == 1
    assert transcript[0].type == "user_text"
    assert transcript[0].content == "hi"


async def test_run_turn_threads_thread_id_into_config(monkeypatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app = _FakeApp(events=[])
    [ev async for ev in run_turn(app, "hi", thread_id="abc")]  # type: ignore[arg-type]
    assert app.received_config is not None
    assert app.received_config["configurable"] == {"thread_id": "abc"}
    assert "recursion_limit" in app.received_config


async def test_run_turn_no_thread_id_passes_no_configurable(monkeypatch) -> None:
    """不传 thread_id 时 config 仍含 recursion_limit，但不应有 configurable.thread_id。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app = _FakeApp(events=[])
    [ev async for ev in run_turn(app, "hi")]  # type: ignore[arg-type]
    assert app.received_config is not None
    assert "recursion_limit" in app.received_config
    assert "configurable" not in app.received_config


class _CapturingApp:
    """astream_events 调用时从 ContextVar 读 current_token() 并记录下来。"""

    def __init__(self) -> None:
        self.captured_token: CancellationToken | None = None
        self.captured_cancelled_before: bool | None = None
        self.captured_cancelled_after: bool | None = None

    def astream_events(
        self,
        inputs: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        version: str = "v2",
    ):
        self.captured_token = current_token()
        self.captured_cancelled_before = current_token().cancelled
        # 试着 cancel 一下:如果是真 token 应翻 True,sentinel 不动
        current_token().cancel()
        self.captured_cancelled_after = current_token().cancelled

        async def gen():
            if False:
                yield  # type: ignore[unreachable]

        return gen()


async def test_run_turn_sets_context_var_when_token_provided() -> None:
    """工具节点内 current_token() 拿到的应该是传进来的那个 token。"""
    app = _CapturingApp()
    token = CancellationToken()
    [ev async for ev in run_turn(app, "hi", token=token)]  # type: ignore[arg-type]
    assert app.captured_token is token


async def test_run_turn_no_token_leaves_sentinel() -> None:
    """不传 token 时,工具拿到的是 sentinel:cancel 后 cancelled 仍 False。"""
    app = _CapturingApp()
    [ev async for ev in run_turn(app, "hi")]  # type: ignore[arg-type]
    assert app.captured_cancelled_before is False
    assert app.captured_cancelled_after is False  # sentinel 不动


async def test_run_turn_cooperative_cancellation_via_token() -> None:
    """端到端:token.cancel() 后协作式工具立刻看见。

    用 fake app 模拟"工具循环 + 每轮 check token",验证 ContextVar
    从 run_turn 透到工具体内的全链路。
    """
    iterations: list[int] = []

    class _LoopingApp:
        def astream_events(
            self,
            inputs: dict[str, Any],
            *,
            config: dict[str, Any] | None = None,
            version: str = "v2",
        ):
            async def gen():
                for i in range(100):
                    if current_token().cancelled:
                        return
                    iterations.append(i)
                    yield {"event": "on_chat_model_end", "i": i}
                    await asyncio.sleep(0)

            return gen()

    app = _LoopingApp()
    token = CancellationToken()

    async def consume() -> None:
        async for ev in run_turn(app, "loop", token=token):  # type: ignore[arg-type]
            if ev.get("i") == 3:
                token.cancel()

    await asyncio.wait_for(consume(), timeout=1.0)
    assert 3 in iterations
    assert len(iterations) < 100  # 没跑满


async def test_run_turn_token_does_not_leak_across_turns() -> None:
    """前一轮 token 不污染下一轮:第二轮不传 token 应拿到 sentinel,
    而不是上一轮的 token。"""
    seen: list[CancellationToken] = []

    class _SeenApp:
        def astream_events(
            self,
            inputs: dict[str, Any],
            *,
            config: dict[str, Any] | None = None,
            version: str = "v2",
        ):
            seen.append(current_token())

            async def gen():
                if False:
                    yield  # type: ignore[unreachable]

            return gen()

    app = _SeenApp()
    t1 = CancellationToken()
    [ev async for ev in run_turn(app, "a", token=t1)]  # type: ignore[arg-type]
    [ev async for ev in run_turn(app, "b")]  # type: ignore[arg-type]  第二轮不传
    assert seen[0] is t1
    assert seen[1] is _SENTINEL


async def test_run_turn_injects_recursion_limit_into_config(monkeypatch) -> None:
    """run_turn 应该从 settings 读 react_recursion_limit 注入 config。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("REACT_RECURSION_LIMIT", "150")

    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app = _FakeApp(events=[])
    [ev async for ev in run_turn(app, "hi", thread_id="abc")]  # type: ignore[arg-type]
    assert app.received_config is not None
    assert app.received_config["recursion_limit"] == 150
    assert app.received_config["configurable"] == {"thread_id": "abc"}


class _RecursionApp:
    """astream_events 抛 GraphRecursionError 的 fake app。

    aget_state 返回带可配置 transcript 的 fake StateSnapshot；
    aupdate_state 记录传入的 (config, values)。
    """

    def __init__(self, transcript: list[Any] | None = None) -> None:
        self.update_state_called_with: tuple[Any, Any] | None = None
        self._transcript: list[Any] = transcript if transcript is not None else []

    def astream_events(
        self,
        inputs: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        version: str = "v2",
    ):
        from langgraph.errors import GraphRecursionError

        async def gen():
            if False:
                yield  # type: ignore[unreachable]
            raise GraphRecursionError("limit reached")

        return gen()

    async def aget_state(self, config: Any) -> Any:
        class _Snap:
            def __init__(self, transcript: list[Any]) -> None:
                self.values = {"transcript": list(transcript)}

        return _Snap(self._transcript)

    async def aupdate_state(self, config: Any, values: Any) -> None:
        self.update_state_called_with = (config, values)


async def test_run_turn_catches_recursion_error_and_writes_state(monkeypatch) -> None:
    """GraphRecursionError 被接住、友好 AssistantText 写回 transcript、合成事件 yield。

    Step 8.3 起：state 不再有 messages 字段，update_state 只写 transcript。
    无孤儿 transcript：compensation 仅 AssistantText + StepFinish。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.transcript import AssistantText, StepFinish, UserText

    app = _RecursionApp(transcript=[UserText(content="hi")])
    events = [ev async for ev in run_turn(app, "hi", thread_id="t1")]  # type: ignore[arg-type]

    assert any(ev.get("event") == "on_recursion_limit" for ev in events)
    # 合成事件用 data.content（Option B）—— 不再用 data.message
    rl_event = next(ev for ev in events if ev.get("event") == "on_recursion_limit")
    assert "content" in rl_event.get("data", {})
    assert "最大推理步数" in rl_event["data"]["content"]

    assert app.update_state_called_with is not None
    cfg, values = app.update_state_called_with
    assert cfg["configurable"]["thread_id"] == "t1"
    # Step 8.3: 不再写 messages 键
    assert "messages" not in values

    assert "transcript" in values
    parts = values["transcript"]
    # 无孤儿：仅 AssistantText + StepFinish
    assert len(parts) == 2
    assert isinstance(parts[0], AssistantText)
    assert "最大推理步数" in parts[0].content
    assert isinstance(parts[1], StepFinish)
    assert parts[1].reason == "recursion_limit"


async def test_run_turn_recursion_compensates_single_orphan(monkeypatch) -> None:
    """transcript 含一个孤儿 ToolCall：补一条 error 状态的 ToolResult。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.transcript import (
        AssistantText,
        StepFinish,
        ToolCall,
        ToolResult,
        UserText,
    )

    transcript = [
        UserText(content="hi"),
        ToolCall(tool_call_id="call_1", tool_name="run_shell", args={"cmd": "ls"}),
    ]
    app = _RecursionApp(transcript=transcript)
    events = [ev async for ev in run_turn(app, "hi", thread_id="t1")]  # type: ignore[arg-type]

    assert any(ev.get("event") == "on_recursion_limit" for ev in events)
    assert app.update_state_called_with is not None
    _, values = app.update_state_called_with
    assert "transcript" in values
    parts = values["transcript"]
    # 1 ToolResult + 1 AssistantText + 1 StepFinish
    assert len(parts) == 3
    assert isinstance(parts[0], ToolResult)
    assert parts[0].tool_call_id == "call_1"
    assert parts[0].tool_name == "run_shell"
    assert parts[0].status == "error"
    assert parts[0].content == "[工具调用未执行：本轮被中止]"
    assert isinstance(parts[1], AssistantText)
    assert isinstance(parts[2], StepFinish)
    assert parts[2].reason == "recursion_limit"


async def test_run_turn_recursion_compensates_multiple_orphans(monkeypatch) -> None:
    """多个孤儿 ToolCall：每个都有对应 error ToolResult，顺序保留。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.transcript import (
        AssistantText,
        StepFinish,
        ToolCall,
        ToolResult,
        UserText,
    )

    transcript = [
        UserText(content="hi"),
        ToolCall(tool_call_id="call_1", tool_name="run_shell", args={"cmd": "ls"}),
        ToolCall(tool_call_id="call_2", tool_name="read_file", args={"path": "x"}),
        ToolCall(tool_call_id="call_3", tool_name="grep", args={"q": "foo"}),
    ]
    app = _RecursionApp(transcript=transcript)
    [ev async for ev in run_turn(app, "hi", thread_id="t1")]  # type: ignore[arg-type]

    assert app.update_state_called_with is not None
    _, values = app.update_state_called_with
    parts = values["transcript"]
    # 3 ToolResult + 1 AssistantText + 1 StepFinish
    assert len(parts) == 5
    for i, expected_id in enumerate(["call_1", "call_2", "call_3"]):
        assert isinstance(parts[i], ToolResult)
        assert parts[i].tool_call_id == expected_id
        assert parts[i].status == "error"
    assert isinstance(parts[3], AssistantText)
    assert isinstance(parts[4], StepFinish)
    assert parts[4].reason == "recursion_limit"


async def test_run_turn_recursion_compensation_skips_paired_tool_calls(monkeypatch) -> None:
    """有配对的 ToolCall+ToolResult 不视作孤儿，不重复补偿。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    from agent_lg.transcript import (
        AssistantText,
        StepFinish,
        ToolCall,
        ToolResult,
        UserText,
    )

    transcript = [
        UserText(content="hi"),
        ToolCall(tool_call_id="call_1", tool_name="run_shell", args={"cmd": "ls"}),
        ToolResult(tool_call_id="call_1", tool_name="run_shell", content="ok"),
        ToolCall(tool_call_id="call_2", tool_name="grep", args={"q": "foo"}),  # 孤儿
    ]
    app = _RecursionApp(transcript=transcript)
    [ev async for ev in run_turn(app, "hi", thread_id="t1")]  # type: ignore[arg-type]

    assert app.update_state_called_with is not None
    _, values = app.update_state_called_with
    parts = values["transcript"]
    # 仅 call_2 是孤儿
    assert len(parts) == 3
    assert isinstance(parts[0], ToolResult)
    assert parts[0].tool_call_id == "call_2"
    assert parts[0].status == "error"
    assert isinstance(parts[1], AssistantText)
    assert isinstance(parts[2], StepFinish)


async def test_run_turn_recursion_no_thread_id_skips_state_write(monkeypatch) -> None:
    """没 thread_id 时不能调 aupdate_state（没有 checkpoint），只 yield 合成事件。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app = _RecursionApp()
    events = [ev async for ev in run_turn(app, "hi")]  # type: ignore[arg-type]
    assert any(ev.get("event") == "on_recursion_limit" for ev in events)
    assert app.update_state_called_with is None
