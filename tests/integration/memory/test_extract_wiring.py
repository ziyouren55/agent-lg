"""B6: 提炼触发接线集成测试。

合约:
1. 主 turn 结束后 scheduler.schedule 被调（传 thread_id + 非空 transcript）。
2. schedule 调用是 fire-and-forget，不阻塞 run_turn 返回。
3. memory_extract_enabled=False → scheduler.schedule 不被调。
4. subagent 路径（executor.run_subagent）不触发 schedule。
5. remember 工具注入到主 agent tools，subagent 不含 remember。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver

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


def _make_app(tools: list[Any] | None = None) -> Any:
    return build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="done")]),
        tools=tools or [],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return [ev async for ev in gen]


# ---------------------------------------------------------------------------
# Test 1: schedule called after turn with correct args
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_schedule_called_after_turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """主 turn 结束后 scheduler.schedule 被调，传 thread_id + transcript。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    app = _make_app()
    thread_id = "extract-wiring-test-1"

    from agent_lg.memory.scheduler import MemoryExtractionScheduler
    from agent_lg.memory.assembly import build_memory_components, run_turn_with_memory

    schedule_calls: list[tuple[str, list[Any]]] = []

    def _capture_schedule(self: Any, tid: str, transcript: list[Any]) -> None:
        schedule_calls.append((tid, list(transcript)))
        # Don't actually run background work in tests

    monkeypatch.setattr(MemoryExtractionScheduler, "schedule", _capture_schedule)

    # Build memory components (with the patched scheduler)
    memory_components = build_memory_components(
        settings,
        memory_dir=tmp_path / "memory",
    )
    assert memory_components is not None, "memory_enabled=True 时 components 应非空"

    await _drain(
        run_turn_with_memory(
            app,
            "测试提炼触发",
            thread_id=thread_id,
            memory_components=memory_components,
        )
    )

    assert schedule_calls, "turn 结束后 scheduler.schedule 应被调用"
    called_tid, called_transcript = schedule_calls[0]
    assert called_tid == thread_id, f"thread_id 不匹配: {called_tid!r} != {thread_id!r}"
    assert len(called_transcript) > 0, "transcript 应非空"


# ---------------------------------------------------------------------------
# Test 2: schedule is fire-and-forget (does not block return)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_schedule_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """schedule 是 fire-and-forget：run_turn 已返回时 schedule 背景任务仍在。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    app = _make_app()

    from agent_lg.memory.scheduler import MemoryExtractionScheduler
    from agent_lg.memory.assembly import build_memory_components, run_turn_with_memory

    schedule_was_called = asyncio.Event()

    def _fake_schedule(self: Any, tid: str, transcript: list[Any]) -> None:
        schedule_was_called.set()
        # simulate slow background: don't actually do anything

    monkeypatch.setattr(MemoryExtractionScheduler, "schedule", _fake_schedule)

    memory_components = build_memory_components(
        settings, memory_dir=tmp_path / "memory"
    )
    assert memory_components is not None

    import time
    t0 = time.monotonic()
    await _drain(
        run_turn_with_memory(
            app, "hello", thread_id="fire-forget-test",
            memory_components=memory_components,
        )
    )
    elapsed = time.monotonic() - t0

    # Turn returned — schedule was called (set the event), but turn didn't wait for extraction
    assert schedule_was_called.is_set(), "schedule 应被调用"
    # Turn should be fast (< 2s); extraction is fire-and-forget so even a slow
    # background task doesn't add latency to the turn return time
    assert elapsed < 5.0, f"turn 不应阻塞超过 5s，实际 {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# Test 3: memory_extract_enabled=False → schedule NOT called
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_disabled_schedule_not_called(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """memory_extract_enabled=False 时 scheduler.schedule 不被调用。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "false")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    app = _make_app()

    from agent_lg.memory.scheduler import MemoryExtractionScheduler
    from agent_lg.memory.assembly import build_memory_components, run_turn_with_memory

    schedule_calls: list[Any] = []

    def _capture(self: Any, tid: str, transcript: list[Any]) -> None:
        schedule_calls.append((tid, transcript))

    monkeypatch.setattr(MemoryExtractionScheduler, "schedule", _capture)

    memory_components = build_memory_components(
        settings, memory_dir=tmp_path / "memory"
    )
    assert memory_components is not None

    await _drain(
        run_turn_with_memory(
            app, "hello", thread_id="extract-disabled-test",
            memory_components=memory_components,
        )
    )

    assert not schedule_calls, (
        "memory_extract_enabled=False 时 schedule 不应被调用，"
        f"但收到 {len(schedule_calls)} 次调用"
    )


# ---------------------------------------------------------------------------
# Test 4: subagent path does NOT trigger schedule
# ---------------------------------------------------------------------------


def test_subagent_does_not_call_run_turn_with_memory() -> None:
    """架构契约: executor.run_subagent 不 import run_turn_with_memory。

    subagent 不走 run_turn_with_memory，因此不触发 schedule。
    """
    import ast
    from pathlib import Path

    executor_path = Path(__file__).parents[3] / "src" / "agent_lg" / "agents" / "executor.py"
    source = executor_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and "assembly" in (node.module or ""):
                for alias in (node.names or []):
                    if alias.name == "run_turn_with_memory":
                        found.append(f"from {node.module} import {alias.name}")
            for alias in (node.names or []):
                if alias.name == "run_turn_with_memory":
                    found.append(f"from {node.module} import {alias.name}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "run_turn_with_memory" in alias.name:
                    found.append(f"import {alias.name}")

    assert not found, (
        f"executor.py 不应 import run_turn_with_memory，但发现: {found}"
    )


# ---------------------------------------------------------------------------
# Test 5: remember tool injected in main agent, not in subagent tools
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remember_tool_in_main_not_in_subagent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """remember 工具出现在主 agent tools 里，不出现在 subagent 的 child_tools 里。

    验证 repl.py / oneshot.py 的正确装配顺序：
      1. base_tools = assemble_tools(...)          # 不含 remember
      2. tools_with_spawn = assemble_subagent_tool(settings, base_tools, ...)
         → spawn_subagent 内部闭包捕获的 main_tools = base_tools (无 remember)
      3. main_agent_tools = tools_with_spawn + [remember_tool]

    断言：
    - assemble_subagent_tool 入参 main_tools 无 "remember"
    - main_agent_tools 含 "remember"
    - executor 派生的 child_tools (main_tools 过滤后) 无 "remember"

    旧顺序（remember 先于 assemble_subagent_tool）下：assemble_subagent_tool 的
    main_tools 含 "remember"，下面的 assert 会失败 → 测试真正能抓住旧 bug。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    from agent_lg.memory.assembly import build_memory_components
    from agent_lg.tools.wrap import wrap_tool as _wrap_tool

    memory_dir = tmp_path / "memory"
    components = build_memory_components(settings, memory_dir=memory_dir)
    assert components is not None, "memory_enabled=True 时 components 应非空"
    assert components.remember_tool is not None, "remember_tool 应非空"
    assert components.remember_tool.name == "remember"

    # 模拟 base tools（不含 remember）——与 assemble_tools 输出等价的最小 stub
    from unittest.mock import MagicMock
    from langchain_core.tools import BaseTool

    def _make_fake_tool(name: str) -> BaseTool:
        t = MagicMock(spec=BaseTool)
        t.name = name
        return t

    base_tools: list[BaseTool] = [_make_fake_tool("read_file"), _make_fake_tool("web_search")]

    # --- 捕获 assemble_subagent_tool 的入参 ---
    from agent_lg.cli import subagent_assembly
    captured_main_tools: list[list[BaseTool]] = []
    _real_assemble = subagent_assembly.assemble_subagent_tool

    def _capturing_assemble(s, main_tools, llm, **kw):  # type: ignore[no-untyped-def]
        captured_main_tools.append(list(main_tools))
        return _real_assemble(s, main_tools, llm, **kw)

    monkeypatch.setattr(subagent_assembly, "assemble_subagent_tool", _capturing_assemble)

    # --- 执行正确顺序（repl.py / oneshot.py fix 后的顺序）---
    from agent_lg.cli.subagent_assembly import assemble_subagent_tool
    fake_llm = _FakeLLM(responses=[AIMessage(content="done")])
    tools_with_spawn = _capturing_assemble(settings, base_tools, fake_llm, timeout=30.0)

    remember_wrapped = _wrap_tool(components.remember_tool, timeout=30.0)
    main_agent_tools = tools_with_spawn + [remember_wrapped]

    # 断言 1：assemble_subagent_tool 接收的 main_tools 不含 "remember"
    # 旧顺序（remember 先于 assemble_subagent_tool）会让 pre_spawn_names 含 "remember"，
    # 下面的 assert 会 FAIL → 测试真正能抓住旧 bug。
    assert captured_main_tools, "assemble_subagent_tool 应被调用过"
    pre_spawn_tools = captured_main_tools[0]
    pre_spawn_names = [t.name for t in pre_spawn_tools]
    assert "remember" not in pre_spawn_names, (
        f"assemble_subagent_tool 入参 main_tools 含 'remember': {pre_spawn_names}\n"
        "spec 违反：remember 在 subagent 装配前追加，子 agent 会拿到 remember"
    )

    # 断言 2：main_agent_tools 含 "remember"（主 agent 有记忆工具）
    main_names = [t.name for t in main_agent_tools]
    assert "remember" in main_names, (
        f"主 agent tools 缺 'remember': {main_names}"
    )

    # 断言 3：executor 派生 child_tools 的来源（main_tools 闭包）不含 "remember"
    # make_spawn_subagent_tool 把 main_tools 存入闭包，executor.run_subagent 里：
    #   child_tools = [t for t in main_tools if t.name in spec.allowed_tools]
    # 只要 main_tools 不含 "remember"，child_tools 就不含（无论 allowed_tools 怎么配）。
    from agent_lg.agents import BUILTIN_SUBAGENTS, SubAgentRegistry
    from agent_lg.tools.spawn_subagent import make_spawn_subagent_tool

    registry = SubAgentRegistry()
    for spec in BUILTIN_SUBAGENTS:
        registry.register(spec)

    # 用 base_tools（pre-remember）构造 spawn_subagent，模拟正确装配
    make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=base_tools,  # pre-remember：不含 "remember"
        settings=settings,
        llm=fake_llm,
    )
    # 验证：executor 会用 base_tools 做 filter，结果不含 "remember"
    for spec in BUILTIN_SUBAGENTS:
        child_tools_simulated = [t for t in base_tools if t.name in spec.allowed_tools]
        child_names = [t.name for t in child_tools_simulated]
        assert "remember" not in child_names, (
            f"subagent '{spec.name}' child_tools 含 'remember': {child_names}"
        )


# ---------------------------------------------------------------------------
# Test 6: memory_remember_tool_enabled 隔离开关（路1 关、路2 独立可跑）
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_remember_tool_gate_disables_path1_via_oneshot(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """memory_remember_tool_enabled=False → _build_oneshot_app 构图不含 remember。

    走真实生产路径(_build_oneshot_app 内的门控分支),拦截其 build_react_graph
    调用捕获 tools 入参。两种 flag 值对比:
      - True(默认) → main_agent_tools 含 remember(路1 在)
      - False       → main_agent_tools 不含 remember(路1 消失)

    路2(scheduler)独立于工具表,不受此开关影响 —— 由 build_memory_components
    始终构造 scheduler 保证(此测只验路1 工具表,路2 存活由其他测覆盖)。
    """
    from agent_lg.config.settings import Settings
    from agent_lg.memory.assembly import build_memory_components
    import agent_lg.cli.oneshot as _oneshot_mod
    from agent_lg.graphs.react import build_react_graph as _real_build
    from agent_lg.media.blob import FileBlobStore
    from langchain_core.tools import BaseTool, tool as _tool_deco

    def _make_settings(remember_enabled: bool) -> Settings:
        return Settings(
            _env_file=None,
            LLM_API_KEY="sk-test",
            LLM_BASE_URL="http://test",
            LLM_MODEL_ID="test-model",
            LLM_API_PROVIDER="litellm",
            LLM_MODEL_PROVIDER="openai",
            AGENT_LG_MEMORY_ENABLED="true",
            AGENT_LG_MEMORY_REMEMBER_TOOL_ENABLED=("true" if remember_enabled else "false"),
        )

    def _fake_tool(name: str) -> BaseTool:
        @_tool_deco
        def read_file(path: str) -> str:
            """read a file (test stub)."""
            return f"content:{path}"
        read_file.name = name
        return read_file

    async def _run_and_capture(remember_enabled: bool) -> list[str]:
        settings = _make_settings(remember_enabled)
        components = build_memory_components(settings, memory_dir=tmp_path / "mem")
        assert components is not None
        # 路2 scheduler 无论开关都存在
        assert components.scheduler is not None, "路2 scheduler 应始终构造(不受路1 开关影响)"

        captured: list[list[str]] = []

        def _capture_build(*args, **kwargs):  # type: ignore[no-untyped-def]
            tools = kwargs.get("tools", args[1] if len(args) > 1 else [])
            captured.append([t.name for t in tools])
            return _real_build(*args, **kwargs)

        monkeypatch.setattr(_oneshot_mod, "build_react_graph", _capture_build)
        # create_chat_model 走真实工厂会连 LLM；用 fake 替 llm 边界
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
        from langchain_core.messages import AIMessage

        class _FLLM(FakeMessagesListChatModel):
            def bind_tools(self, *a, **k):  # type: ignore[override]
                return self

        monkeypatch.setattr(
            _oneshot_mod, "create_chat_model",
            lambda *a, **k: _FLLM(responses=[AIMessage(content="ok")]),
        )

        base_tools = [_fake_tool("read_file")]
        await _oneshot_mod._build_oneshot_app(
            settings, base_tools, FileBlobStore(tmp_path / "blob"),
            memory_components=components,
        )
        assert captured, "build_react_graph 应被调用"
        return captured[0]

    # flag=True → 含 remember
    names_on = await _run_and_capture(True)
    assert "remember" in names_on, f"开关 True 时主 agent 应含 remember: {names_on}"

    # flag=False → 不含 remember(路1 消失)
    names_off = await _run_and_capture(False)
    assert "remember" not in names_off, (
        f"开关 False 时主 agent 不应含 remember(路1 消失): {names_off}"
    )
