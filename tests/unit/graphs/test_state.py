"""initial_react_state 工厂测试。"""

from __future__ import annotations

from agent_lg.graphs.state import initial_react_state


async def test_initial_react_state_shape() -> None:
    s = initial_react_state("hello")
    assert s["reflection_count"] == 0
    assert s["reflection_events"] == []
    assert s["prune_events"] == []
    # Step 8.3: messages 字段已从 schema 移除
    assert "messages" not in s
    transcript = s["transcript"]
    assert len(transcript) == 1
    assert transcript[0].type == "user_text"
    assert transcript[0].content == "hello"


async def test_initial_react_state_returns_fresh_lists() -> None:
    """两次调用返回独立的可变列表，不能共享引用。"""
    a = initial_react_state("x")
    b = initial_react_state("y")
    a["reflection_events"].append({"foo": "bar"})  # type: ignore[arg-type]
    assert b["reflection_events"] == []
    # transcript 也必须独立——下一步开始就有节点要 append 它
    assert a["transcript"] is not b["transcript"]
    assert len(a["transcript"]) == 1
    assert len(b["transcript"]) == 1
    assert a["transcript"][0].content == "x"
    assert b["transcript"][0].content == "y"


async def test_transcript_first_part_is_user_text() -> None:
    """首 Part 的协议字段：type / content / 自动生成 id。"""
    s = initial_react_state("ping")
    part = s["transcript"][0]
    assert part.type == "user_text"
    assert part.content == "ping"
    # id 由 default_factory(uuid4) 生成，不为空且每次唯一
    assert isinstance(part.id, str)
    assert part.id != ""
    other = initial_react_state("ping")["transcript"][0]
    assert part.id != other.id


async def test_transcript_reducer_does_not_affect_initial_value() -> None:
    """sanity: Annotated[..., operator.add] reducer 只在 LangGraph 合并 update
    时生效，初始值由 initial_react_state 直接给出，不会被 reducer 干扰。"""
    s = initial_react_state("hi")
    assert s["transcript"][0].content == "hi"
    # 模拟手动 append 一个 Part 不影响其它实例
    from agent_lg.transcript import UserText

    s["transcript"].append(UserText(content="follow-up"))
    assert len(s["transcript"]) == 2
    fresh = initial_react_state("hi")
    assert len(fresh["transcript"]) == 1


def test_react_state_has_compact_events_field() -> None:
    from agent_lg.graphs.state import ReactState
    annotations = ReactState.__annotations__
    assert "compact_events" in annotations


def test_compact_events_uses_operator_add_reducer() -> None:
    """compact_events 必须用 operator.add 才能 append（不是覆盖）。"""
    import operator
    from typing import get_args, get_origin, get_type_hints
    from agent_lg.graphs.state import ReactState

    # get_type_hints resolves ForwardRef strings (caused by from __future__ import annotations)
    hints = get_type_hints(ReactState, include_extras=True)
    field = hints["compact_events"]
    # Annotated[list[...], operator.add]
    assert get_origin(field) is not None  # 是 Annotated
    args = get_args(field)
    assert operator.add in args


def test_react_state_has_last_input_tokens_field() -> None:
    from agent_lg.graphs.state import ReactState
    annotations = ReactState.__annotations__
    assert "last_input_tokens" in annotations


def test_last_input_tokens_reducer_preserves_prev_value_on_zero() -> None:
    """last_input_tokens 用 `new if new > 0 else old` reducer(2026-07-06 修复)。

    新语义: 新值 > 0 → 覆盖(call_llm 拿到真 usage);
            新值 == 0 → 保留(initial_react_state 每 turn 填 0 塞进 inputs,
            如果覆盖会把上 turn 的真值抹掉 → _route_compact 拿不到真值触发不了压缩)。

    历史 bug 参见 changelog / mydocs 复盘: 覆盖式 reducer 让跨 turn compact
    路径实际从未跑通,只是默认 108K 阈值极难撞到而躺了 20 天。
    """
    from typing import get_args, get_origin, get_type_hints
    from agent_lg.graphs.state import ReactState

    hints = get_type_hints(ReactState, include_extras=True)
    field = hints["last_input_tokens"]
    assert get_origin(field) is not None  # Annotated
    args = get_args(field)
    reducer = args[1]
    assert callable(reducer)

    # 新值 > 0 → 覆盖(正常写入路径)
    assert reducer(0, 5662) == 5662        # 首轮: old=0, new=真值
    assert reducer(5662, 8000) == 8000     # 后续轮: 拿到新真值

    # 新值 == 0 → 保留(input schema 塞的 0 / provider 不返 usage 降级路径)
    assert reducer(5662, 0) == 5662        # 关键:跨 turn 不抹真值
    assert reducer(0, 0) == 0              # 首轮无真值:保持 0


async def test_initial_react_state_includes_last_input_tokens_zero() -> None:
    from agent_lg.graphs.state import initial_react_state

    s = initial_react_state("hello")
    assert s["last_input_tokens"] == 0


def test_initial_react_state_has_compact_failure_streak() -> None:
    """方向 4: 初始 streak 为 0。"""
    from agent_lg.graphs.state import initial_react_state

    s = initial_react_state("hello")
    assert s["compact_failure_streak"] == 0


def test_react_state_compact_failure_streak_reducer_override() -> None:
    """两次写入应取后者(LangGraph reducer 覆盖语义)。"""
    from typing import get_args, get_type_hints

    from agent_lg.graphs.state import ReactState

    hints = get_type_hints(ReactState, include_extras=True)
    args = get_args(hints["compact_failure_streak"])
    reducer = args[1]
    assert callable(reducer)
    assert reducer(2, 5) == 5
    assert reducer(0, 1) == 1
