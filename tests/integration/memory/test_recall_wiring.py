"""A6 修复:召回投影层动态注入接线集成测试。

合约(修复后 —— 召回不再进 transcript,改投影层 recall_provider 动态注入):
1. recall_provider 返非空 → 主 LLM 收到的 messages 尾含召回 system-reminder 串。
2. 召回**绝不进 transcript** → checkpoint state 的 transcript 不含召回串
   (故不跨轮累积、不写 archive)。这是本次修复的核心不变式。
3. recall_provider 返空串 / 未接 → messages 逐字等价(无注入)。
4. subagent 路径(executor.run_subagent)不接 recall_provider → 子 LLM 不含召回。

设计说明(A6 修复报告):
- 召回正文经 build_react_graph 的 recall_provider 注入:每次 call_llm 调 provider,
  返非空则临时追加一条 HumanMessage 到喂 LLM 的 messages 末——仅本次调用可见,
  不写 transcript/new_parts,故不进 checkpoint 累积 / archive。
- 这修复了旧实现"召回作 UserText 进 transcript"导致的跨轮重放 + archive 污染缺陷。
- 与 A5 system_prompt_provider(CLAUDE.md+索引进 system)是两条独立注入通道。
- subagent 不注入由架构保证:executor.run_subagent 构图不传 recall_provider。
"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.context.assembly import build_turn_inputs
from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript import UserText


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


def _make_app(
    captured_calls: list[list[BaseMessage]],
    *,
    recall_provider: Any = None,
) -> Any:
    """构建一个能 capture messages 的 fake graph,可选注入 recall_provider。"""
    def _snap(msgs: list[BaseMessage]) -> None:
        captured_calls.append(list(msgs))

    return build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="ok")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        on_call_snapshot=_snap,
        recall_provider=recall_provider,
    )


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return [ev async for ev in gen]


RECALL_REMINDER = (
    "<system-reminder>\n## 测试记忆\n这是一条测试记忆内容。\n</system-reminder>"
)


# ---------------------------------------------------------------------------
# Test 1: recall_provider 返非空 → 主 LLM 收到 messages 尾含召回串
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recall_provider_injects_into_llm_messages_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recall_provider 返非空时,主 LLM 收到的 messages 最后一条含召回串。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    captured: list[list[BaseMessage]] = []
    app = _make_app(captured, recall_provider=lambda: RECALL_REMINDER)

    await _drain(run_turn(app, "帮我做任务", thread_id="recall-test-1"))

    assert captured, "on_call_snapshot 应被触发至少一次"
    first_call = captured[0]
    # 断言 recall 在 messages 尾(最后一条),而非仅存在于任意位置。
    last_msg = first_call[-1]
    last_content = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
    assert "<system-reminder>" in last_content, (
        f"recall system-reminder 应出现在 LLM messages 的最后一条中。\n"
        f"最后一条: [{last_msg.__class__.__name__}] {last_msg.content!r}\n"
        f"全部 messages:\n"
        + "\n".join(f"  [{m.__class__.__name__}] {m.content!r}" for m in first_call)
    )


# ---------------------------------------------------------------------------
# Test 2: 核心不变式 —— 召回绝不进 transcript(不累积/不进 archive)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recall_never_enters_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """召回经 recall_provider 注入,但 checkpoint 的 transcript 不含召回串。

    这是本次修复的核心不变式:召回是每轮临时上下文,进 transcript 会被
    operator.add 累积 + 写 archive → 下轮作伪历史重放并随天数变陈旧。
    投影层注入(recall_provider)保证召回只在喂 LLM 的 messages 里出现,
    transcript 保持干净。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    captured: list[list[BaseMessage]] = []
    app = _make_app(captured, recall_provider=lambda: RECALL_REMINDER)

    thread_id = "recall-no-transcript-1"
    await _drain(run_turn(app, "帮我做任务", thread_id=thread_id))

    # LLM 确实看到了召回(投影层注入生效)
    all_seen = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in captured[0]
    )
    assert "<system-reminder>" in all_seen, "投影层应把召回注入 LLM messages"

    # 但 checkpoint state 的 transcript 绝不含召回串
    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    transcript = snapshot.values.get("transcript", []) or []
    transcript_text = " ".join(
        getattr(p, "content", "") if isinstance(getattr(p, "content", ""), str) else str(getattr(p, "content", ""))
        for p in transcript
    )
    assert "<system-reminder>" not in transcript_text, (
        "召回串绝不应进 transcript(会跨轮累积 + 写 archive)。\n"
        f"transcript Part 类型: {[getattr(p, 'type', type(p).__name__) for p in transcript]}"
    )
    # transcript 里应恰好只有用户输入这一条 UserText(+ LLM 回复),无额外召回 UserText
    user_texts = [p for p in transcript if getattr(p, "type", None) == "user_text"]
    assert len(user_texts) == 1, (
        f"transcript 应只含 1 条 UserText(用户输入),实际 {len(user_texts)} 条"
    )
    assert user_texts[0].content == "帮我做任务"


# ---------------------------------------------------------------------------
# Test 3: build_turn_inputs 不再接收召回 → transcript 永远只含用户 Part
# ---------------------------------------------------------------------------

def test_build_turn_inputs_never_injects_recall() -> None:
    """build_turn_inputs 已移除 recall_reminder 参数:transcript 只含用户输入。"""
    inputs, entry = build_turn_inputs("hello", None, None)
    transcript = inputs["transcript"]
    assert len(transcript) == 1
    assert transcript[0].type == "user_text"
    assert transcript[0].content == "hello"
    # archive 入口也只含本轮用户 Part,无召回
    assert len(entry) == 1
    assert entry[0].content == "hello"


def test_build_turn_inputs_web_branch_no_recall() -> None:
    """web 分支(history_parts 非 None):仍无召回注入,entry 只含本轮新 Part。"""
    from agent_lg.transcript import AssistantText
    history = [UserText(content="旧问题"), AssistantText(content="旧回答")]
    inputs, entry = build_turn_inputs("新问题", None, history)
    transcript = inputs["transcript"]
    # [h0, h1, UserText("新问题")] —— 无召回 Part
    assert len(transcript) == 3
    assert transcript[2].type == "user_text" and transcript[2].content == "新问题"
    # entry 只含本轮新 Part(不含 history、不含召回)
    assert len(entry) == 1
    assert entry[0].content == "新问题"


# ---------------------------------------------------------------------------
# Test 4: recall_provider 返空串 / 未接 → 无注入(逐字等价)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_empty_recall_provider_no_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recall_provider 返空串 → messages 不含召回 system-reminder。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    captured: list[list[BaseMessage]] = []
    app = _make_app(captured, recall_provider=lambda: "")

    await _drain(run_turn(app, "帮我做任务", thread_id="recall-empty-1"))

    assert captured, "on_call_snapshot 应被触发"
    all_content = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in captured[0]
    )
    assert "<system-reminder>" not in all_content, (
        "recall_provider 返空串时不应注入。"
    )


@pytest.mark.asyncio
async def test_no_recall_provider_no_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recall_provider=None(未接) → messages 逐字等价,无召回。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    captured: list[list[BaseMessage]] = []
    app = _make_app(captured, recall_provider=None)

    await _drain(run_turn(app, "帮我做任务", thread_id="recall-none-1"))

    assert captured, "on_call_snapshot 应被触发"
    all_content = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in captured[0]
    )
    assert "<system-reminder>" not in all_content


# ---------------------------------------------------------------------------
# Test 5: subagent 路径不接 recall_provider → 不注入 recall
# ---------------------------------------------------------------------------

def test_subagent_does_not_route_through_run_turn() -> None:
    """架构契约: executor.run_subagent 不 import / 调用 run_turn。

    这是一个静态 import 检查 —— 足够证明 subagent 路径不经过主 turn 编排。
    """
    import ast
    from pathlib import Path

    executor_path = Path(__file__).parents[3] / "src" / "agent_lg" / "agents" / "executor.py"
    source = executor_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    run_turn_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and "run_turn" in (node.module or ""):
                run_turn_imports.append(f"from {node.module} import ...")
            for alias in (node.names or []):
                if alias.name == "run_turn" or (alias.asname and alias.asname == "run_turn"):
                    run_turn_imports.append(f"from {node.module} import {alias.name}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "run_turn" in alias.name:
                    run_turn_imports.append(f"import {alias.name}")

    assert not run_turn_imports, (
        f"executor.py 不应 import run_turn，但发现: {run_turn_imports}"
    )


# ---------------------------------------------------------------------------
# Test 6: subagent 路径行为测——子图不接 recall_provider,子 LLM 无召回
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_subagent_receives_no_recall_injection() -> None:
    """行为契约: run_subagent 构图不传 recall_provider,子 LLM 不含召回串。

    通过 monkeypatch 拦截 executor 内部的 build_react_graph 调用,断言它
    没有收到 recall_provider(架构隔离),并捕获子 LLM 消息确认无召回注入。
    """
    from agent_lg.agents.executor import run_subagent
    from agent_lg.agents.registry import SubAgentRegistry
    from agent_lg.agents.spec import SubAgentSpec
    from agent_lg.config.settings import Settings
    from agent_lg.runtime.cancellation import _set_current_token
    from agent_lg.runtime import CancellationToken
    import agent_lg.agents.executor as _executor_mod
    from agent_lg.graphs.react import build_react_graph as _real_build_react_graph
    from langchain_core.tools import tool as _tool_deco

    class _SubFakeLLM(_FakeLLM):
        pass

    @_tool_deco
    def _noop(x: str) -> str:
        """noop for subagent allowed_tools filter."""
        return f"noop:{x}"

    settings = Settings(
        _env_file=None,
        LLM_API_KEY="sk-test",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )

    registry = SubAgentRegistry()
    registry.register(SubAgentSpec(
        name="worker",
        description="工作者",
        allowed_tools=frozenset({"_noop"}),
        system_prompt="你是工作者。",
    ))

    child_llm = _SubFakeLLM(responses=[AIMessage(content="任务完成")])

    subagent_captured: list[list[BaseMessage]] = []
    recall_provider_seen: list[Any] = []

    def _patched_build_react_graph(*args: Any, **kwargs: Any) -> Any:
        """拦截 executor 内的 build_react_graph,记录 recall_provider + 注入探针。"""
        recall_provider_seen.append(kwargs.get("recall_provider", "ABSENT"))

        def _snap(msgs: list[BaseMessage]) -> None:
            subagent_captured.append(list(msgs))
        kwargs["on_call_snapshot"] = _snap
        return _real_build_react_graph(*args, **kwargs)

    token = CancellationToken()
    _set_current_token(token)

    original_build = _executor_mod.build_react_graph
    _executor_mod.build_react_graph = _patched_build_react_graph
    try:
        result = await run_subagent(
            agent_name="worker",
            prompt="处理子任务",
            tool_call_id="tc-subagent-test",
            subagent_registry=registry,
            main_tools=[_noop],
            settings=settings,
            llm=child_llm,
        )
    finally:
        _executor_mod.build_react_graph = original_build

    assert "<task_result" in result, f"期望 XML task_result，实际: {result!r}"

    # 架构断言: subagent 构图未收到 recall_provider(None 或 ABSENT 都算干净)
    assert recall_provider_seen, "拦截探针应捕获到 build_react_graph 调用"
    assert all(v in (None, "ABSENT") for v in recall_provider_seen), (
        f"subagent 构图不应收到 recall_provider,实际: {recall_provider_seen}"
    )

    # 行为断言: 子 LLM 收到的 messages 不含召回串
    assert subagent_captured, "on_call_snapshot 探针应被触发"
    first_sub_call = subagent_captured[0]
    all_sub_content = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in first_sub_call
    )
    assert "<system-reminder>" not in all_sub_content, (
        "subagent 子 LLM 不应收到 recall system-reminder 注入。"
    )
