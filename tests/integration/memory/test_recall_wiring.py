"""A6: runtime 召回预取接线集成测试。

合约:
1. recall_reminder 非空 → 主 LLM 收到的 messages 尾含召回 system-reminder 串。
2. recall_reminder=None → transcript 逐字等价(无额外 Part,无注入)。
3. memory_enabled=False → 即使传了非空串也不注入(run_turn 内门控)。
4. subagent 路径(executor.run_subagent)不经过 run_turn → 不注入。

设计说明(A6 报告):
- 召回串作为 UserText(content=recall_reminder) 追加在真实 UserText 之后。
  UserText 投影成 HumanMessage ——— LLM 看到的 messages 尾是用户问题后紧跟
  一条含 <system-reminder> 的 HumanMessage。
- 这是"messages 尾注入"路径(A6),而非 system 注入(A5 system_prompt_provider)。
- build_turn_inputs 保持纯同步;recall_memories 调用在 run_turn 内(memory_enabled 门控)。
- subagent 不注入由架构保证:executor.run_subagent 调 run_agent_stream,不经 run_turn。
"""
from __future__ import annotations

from pathlib import Path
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


def _make_app(captured_calls: list[list[BaseMessage]]) -> Any:
    """构建一个能 capture messages 的 fake graph。"""
    def _snap(msgs: list[BaseMessage]) -> None:
        captured_calls.append(list(msgs))

    return build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="ok")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        on_call_snapshot=_snap,
    )


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return [ev async for ev in gen]


RECALL_REMINDER = (
    "<system-reminder>\n## 测试记忆\n这是一条测试记忆内容。\n</system-reminder>"
)


# ---------------------------------------------------------------------------
# Test 1: recall_reminder 非空 → 主 LLM 收到 messages 尾含召回串
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recall_reminder_injected_into_llm_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recall_reminder 非空时,主 LLM 收到的 messages 中至少一条含召回串。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    captured: list[list[BaseMessage]] = []
    app = _make_app(captured)

    await _drain(
        run_turn(
            app,
            "帮我做任务",
            thread_id="recall-test-1",
            recall_reminder=RECALL_REMINDER,
        )
    )

    assert captured, "on_call_snapshot 应被触发至少一次"
    first_call = captured[0]
    # M1: 断言 recall 在 messages 尾(最后一条),而非仅断言存在于任意位置。
    # 这能抓住"注入在用户 query 之前"的 bug(存在但不在尾)。
    last_msg = first_call[-1]
    last_content = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
    assert "<system-reminder>" in last_content, (
        f"recall system-reminder 应出现在 LLM messages 的最后一条中。\n"
        f"最后一条: [{last_msg.__class__.__name__}] {last_msg.content!r}\n"
        f"全部 messages:\n"
        + "\n".join(f"  [{m.__class__.__name__}] {m.content!r}" for m in first_call)
    )


# ---------------------------------------------------------------------------
# Test 2: recall_reminder=None → transcript 不注入额外 Part
# ---------------------------------------------------------------------------

def test_build_turn_inputs_no_recall_reminder_no_injection() -> None:
    """recall_reminder=None(默认) → 和不传完全等价,transcript 只含 UserText。"""
    inputs_without, entry_without = build_turn_inputs("hello", None, None)
    inputs_with_none, entry_with_none = build_turn_inputs("hello", None, None, recall_reminder=None)

    # transcript 长度相同
    t_without = inputs_without["transcript"]
    t_with_none = inputs_with_none["transcript"]
    assert len(t_without) == len(t_with_none) == 1
    assert t_without[0].type == "user_text"
    assert t_with_none[0].type == "user_text"
    # entry_archive_parts 也相同
    assert len(entry_without) == len(entry_with_none) == 1


def test_build_turn_inputs_empty_recall_reminder_no_injection() -> None:
    """recall_reminder="" → 等价 None,不注入空 UserText。"""
    inputs, entry = build_turn_inputs("hello", None, None, recall_reminder="")
    transcript = inputs["transcript"]
    assert len(transcript) == 1
    assert transcript[0].type == "user_text"


# ---------------------------------------------------------------------------
# Test 3: recall_reminder 非空 → transcript 追加了一条 UserText
# ---------------------------------------------------------------------------

def test_build_turn_inputs_recall_reminder_appended() -> None:
    """recall_reminder 非空时 build_turn_inputs 把它追加为第二条 UserText。"""
    inputs, entry = build_turn_inputs("hello", None, None, recall_reminder=RECALL_REMINDER)
    transcript = inputs["transcript"]
    assert len(transcript) == 2
    assert transcript[0].type == "user_text"
    assert transcript[0].content == "hello"
    assert transcript[1].type == "user_text"
    assert transcript[1].content == RECALL_REMINDER
    # entry_archive_parts 包含两条(recall Part 也随本轮写入)
    assert len(entry) == 2


def test_build_turn_inputs_recall_reminder_web_branch() -> None:
    """web 分支(history_parts 非 None):recall_reminder 追加在 new_parts 末尾。"""
    from agent_lg.transcript import AssistantText
    history = [UserText(content="旧问题"), AssistantText(content="旧回答")]
    inputs, entry = build_turn_inputs(
        "新问题", None, history, recall_reminder=RECALL_REMINDER
    )
    transcript = inputs["transcript"]
    # [h0, h1, UserText("新问题"), UserText(recall)]
    assert len(transcript) == 4
    assert transcript[2].type == "user_text" and transcript[2].content == "新问题"
    assert transcript[3].type == "user_text" and transcript[3].content == RECALL_REMINDER
    # entry 只含本轮新 Part(不含 history)
    assert len(entry) == 2
    assert entry[0].content == "新问题"
    assert entry[1].content == RECALL_REMINDER


# ---------------------------------------------------------------------------
# Test 4: memory_enabled=False → run_turn 不注入(即使 recall_memories 能返回内容)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_memory_disabled_no_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """memory_enabled=False 时 run_turn 不注入 recall_reminder。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "false")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    captured: list[list[BaseMessage]] = []
    app = _make_app(captured)

    await _drain(
        run_turn(
            app,
            "帮我做任务",
            thread_id="recall-disabled-1",
            recall_reminder=RECALL_REMINDER,
        )
    )

    assert captured, "on_call_snapshot 应被触发"
    first_call = captured[0]
    all_content = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in first_call
    )
    assert "<system-reminder>" not in all_content, (
        "memory_enabled=False 时 recall system-reminder 不应出现在 LLM messages 中。\n"
        "实际 messages:\n"
        + "\n".join(f"  [{m.__class__.__name__}] {m.content!r}" for m in first_call)
    )


# ---------------------------------------------------------------------------
# Test 5: subagent 路径不经 run_turn → 不注入 recall
# ---------------------------------------------------------------------------

def test_subagent_does_not_route_through_run_turn() -> None:
    """架构契约: executor.run_subagent 不 import / 调用 run_turn。

    这是一个静态 import 检查 —— 足够证明 subagent 路径不经过注入点。
    """
    import importlib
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
# Test 6: subagent 路径行为测——LLM 收到的 messages 无 recall system-reminder
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_subagent_receives_no_recall_injection() -> None:
    """行为契约: run_subagent 路径中,子 LLM 收到的 messages 不含召回串。

    即使外部传了 recall_reminder,subagent 也不走 run_turn,所以
    子 LLM 收到的 messages 中不应含 <system-reminder> 召回内容,
    也不应出现超出子任务 prompt 本身的额外 UserText 注入。

    通过 monkeypatch 拦截 executor 内部的 build_react_graph 调用,
    注入 on_call_snapshot 来捕获子 LLM 收到的消息列表。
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

    # --- helpers ---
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

    # 捕获子 LLM 实际收到的 messages
    subagent_captured: list[list[BaseMessage]] = []

    def _patched_build_react_graph(*args: Any, **kwargs: Any) -> Any:
        """拦截 executor 内的 build_react_graph,注入 on_call_snapshot 探针。"""
        def _snap(msgs: list[BaseMessage]) -> None:
            subagent_captured.append(list(msgs))
        kwargs["on_call_snapshot"] = _snap
        return _real_build_react_graph(*args, **kwargs)

    # 设置 CancellationToken(executor 内 current_token() 依赖)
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

    # subagent 应正常完成
    assert "<task_result" in result, f"期望 XML task_result，实际: {result!r}"

    # 核心断言: 子 LLM 收到的所有 messages 中不含 <system-reminder> 召回内容
    assert subagent_captured, "on_call_snapshot 探针应被触发"
    first_sub_call = subagent_captured[0]
    all_sub_content = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in first_sub_call
    )
    assert "<system-reminder>" not in all_sub_content, (
        "subagent 子 LLM 不应收到 recall system-reminder 注入。\n"
        "实际 messages:\n"
        + "\n".join(f"  [{m.__class__.__name__}] {m.content!r}" for m in first_sub_call)
    )
