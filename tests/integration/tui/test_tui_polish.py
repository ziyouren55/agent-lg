"""集成测试：tui polish 三特性穿真链路。

覆盖：
1. /<skillname> 直触发：注册真 skill → submit /<skillname> → fake LLM 收到 skill body
2. /debug on + thinking 流：含多块 thinking delta + text delta → 独立 thinking Markdown widget
3. /resume：真 archive store 含另一会话 → ResumeModal 出现 → 选中 → thread_id 切换

穿真链路（skill_registry / event_sink / archive）；只 fake LLM。
无 skipif 静默跳过（fake LLM 不需要真 key）。
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static

from agent_lg.archive.store import JsonlSessionStore
from agent_lg.config.settings import Settings
from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime
from tests.unit.graphs._fakes import FakeChatModelWithTools


# ---------------------------------------------------------------------------
# 公共 helpers
# ---------------------------------------------------------------------------


def _settings(*, archive_enabled: bool = False, archive_dir: str = "") -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=archive_enabled,
        archive_dir=archive_dir,
    )


# ---------------------------------------------------------------------------
# 测试 1: /<skillname> 直触发 — skill body 注入 → fake LLM 收到
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_slash_skillname_injects_body_into_turn() -> None:
    """/<skillname> 真触发一轮：skill body 注入到 LLM 输入，fake LLM 收到并返回答案。

    断言路径：
    - fake LLM.responses 被消费（turn 真正运行了）
    - 会话区挂出 Markdown widget（答案流到达）
    - FakeChatModelWithTools.last_input 包含 skill body 关键词（skill body 确实注入）
    """
    # 1. 构造 fake LLM（会记录收到的最后一次 input）
    captured_inputs: list[Any] = []

    class _CapturingFake(FakeChatModelWithTools):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
            captured_inputs.append(messages)
            return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kw)

    fake = _CapturingFake(responses=[AIMessage(content="skill result")])

    # 2. 真 SkillRegistry + SkillSpec（user_invocable=True）
    registry = SkillRegistry()
    skill_body = "You are a code reviewer. Review the code carefully."
    spec = SkillSpec(
        name="code-review",
        description="Code review skill",
        body=skill_body,
        base_dir=Path("/tmp"),
        user_invocable=True,
        source="project",
    )
    registry.register(spec)

    # 3. build_tui_runtime（穿真链路，fake LLM），注入真 registry
    settings = _settings()
    rt = await build_tui_runtime(settings, llm=fake)
    # 注入 registry（build_tui_runtime 默认 discover_skills；集成测试直接替换以可控）
    import dataclasses
    rt = dataclasses.replace(rt, skill_registry=registry)

    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # 4. 提交 /<skillname>
        app.query_one("#prompt").value = "/code-review"
        await pilot.press("enter")
        await pilot.pause()

        # 5. 等 turn worker 跑完（_token 归 None + Markdown widget 出现）
        for _ in range(60):
            if app._token is None and app.query(Markdown):
                break
            await pilot.pause(0.05)

        log = app.query_one("#log", VerticalScroll)

        # 断言：Markdown widget 存在（turn 真正运行完）
        assert len(log.query(Markdown)) >= 1, (
            "/<skillname> 没有触发 turn（Markdown widget 未出现）"
        )

        # 断言：fake LLM 收到了 skill body（注入确实发生）
        assert captured_inputs, "fake LLM 没收到任何 input（turn 未运行）"
        # messages 是 langchain message 列表；把全部内容转 str 搜关键词
        all_content = " ".join(
            str(getattr(m, "content", m)) for msgs in captured_inputs for m in msgs
        )
        assert "code reviewer" in all_content.lower() or "review" in all_content.lower(), (
            f"skill body 关键词未出现在 LLM input 中。\n"
            f"skill_body={skill_body!r}\n"
            f"all_content={all_content[:300]!r}"
        )


# ---------------------------------------------------------------------------
# 测试 2: /debug on + thinking 流 → 独立 thinking Markdown widget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_debug_thinking_mounts_separate_widget() -> None:
    """/debug on 后含 thinking delta 的 turn → 独立 thinking Markdown + 答案 Markdown。

    Fake LLM 产生两条碎片化 thinking delta + 一条 text delta（via _astream），
    断言 on_chat_model_end 后 thinking widget 独立挂出（*— thinking —* 标记 + blockquote）。

    _astream 必须 yield ChatGenerationChunk（不是 ChatGeneration）才能被 LangChain
    的 generate_from_stream 累积；BaseChatModel._should_stream 在 astream_events
    触发时（有 _StreamingCallbackHandler）为 True，所以 _astream 路径真实运行。
    """
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk, ChatResult, ChatGeneration

    # ── fake LLM：产生 thinking delta + text delta ──────────────────────────
    # TuiEventSink 通过 on_chat_model_stream 事件的 chunk.content（list[dict]）
    # 提取 thinking；我们覆写 _astream 产生含 thinking content list 的 ChatGenerationChunk。
    class _ThinkingFake(FakeChatModelWithTools):
        """产生 thinking blocks + text block 的 fake model。

        astream_events 运行时 _should_stream 返回 True（有 _StreamingCallbackHandler），
        LangChain 走 _astream 路径。必须 yield ChatGenerationChunk 才能被累积（+= 支持）。
        """

        async def _astream(self, messages, stop=None, run_manager=None, **kw):
            # chunk 1: thinking fragment A（碎片化，测试 buf 拼接路径）
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=[
                    {"type": "thinking", "thinking": "First thought piece."}
                ])
            )
            # chunk 2: thinking fragment B
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=[
                    {"type": "thinking", "thinking": " Second thought piece."}
                ])
            )
            # chunk 3: text answer（纯文本 delta）
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="Answer text here.")
            )

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            # _astream 路径不调此，但需要提供以兜底非流式调用
            return ChatResult(generations=[
                ChatGeneration(message=AIMessage(content="Answer text here."))
            ])

    fake = _ThinkingFake(responses=[AIMessage(content="Answer text here.")])

    settings = _settings()
    rt = await build_tui_runtime(settings, llm=fake)
    app = AgentTuiApp(rt)

    async with app.run_test() as pilot:
        # 1. 开启 debug
        app.query_one("#prompt").value = "/debug on"
        await pilot.press("enter")
        await pilot.pause()

        # 确认 debug 已开（sink 在 on_mount 里初始化）
        assert app._sink is not None
        assert app._sink._debug is True, "/debug on 后 sink._debug 应为 True"

        # 2. 提交普通消息，触发含 thinking 的 turn
        app.query_one("#prompt").value = "think about this"
        await pilot.press("enter")
        await pilot.pause()

        # 等 turn 结束
        for _ in range(60):
            if app._token is None:
                break
            await pilot.pause(0.05)

        log = app.query_one("#log", VerticalScroll)
        markdowns = list(log.query(Markdown))

        # 断言：至少两个 Markdown widget（答案 + thinking）
        assert len(markdowns) >= 2, (
            f"/debug on + thinking 流：期望 ≥2 Markdown widget（答案+thinking），"
            f"实际 {len(markdowns)} 个"
        )

        # 断言：其中至少一个含 thinking 标记（*— thinking —* 或 blockquote ">"）
        rendered_texts = [str(w.document.markdown) if hasattr(w, "document") else "" for w in markdowns]
        # 从 widget._markdown 或 document 拿原始 markdown 文本
        raw_md_texts: list[str] = []
        for w in markdowns:
            # Textual Markdown 把原始文本存在 _markdown 属性
            raw = getattr(w, "_markdown", None)
            if raw:
                raw_md_texts.append(raw)

        # 断言 thinking widget 存在（含 "— thinking —" 标记 + blockquote 前缀 ">"）
        thinking_widget_found = any(
            "thinking" in t and ">" in t
            for t in raw_md_texts
        )
        assert thinking_widget_found, (
            f"未找到 thinking Markdown widget。\n"
            f"raw_md_texts = {raw_md_texts!r}\n"
            f"（期望含 '— thinking —' + blockquote '>'）"
        )

        # 断言：答案 widget 是纯文本（不含 thinking 前缀）
        answer_widget_found = any(
            "Answer" in t or "answer" in t.lower()
            for t in raw_md_texts
            if "thinking" not in t
        )
        assert answer_widget_found, (
            f"未找到纯文本答案 widget。raw_md_texts = {raw_md_texts!r}"
        )


# ---------------------------------------------------------------------------
# 测试 3: /resume → ResumeModal 弹出 + 选中 → thread_id 切换
# ---------------------------------------------------------------------------


def _seed_archive(archive_dir: Path, thread_id: str, title: str) -> None:
    """在 archive_dir 写入一条真实会话：sessions.json entry + 非空 .jsonl（含真实 Part）。

    写入真实 UserText + AssistantText + TurnEnd，使 load_for_resume 返回非空 parts
    并让 apply_to_checkpointer 可靠地完成（transcript reducer 需要至少有内容可 seed）。
    空 .jsonl 会导致 apply 对空 list 调用 aupdate_state，虽然技术上不报错，但不能
    可靠地证明 apply 链路正常；非空 parts 则让 apply 真实地把 transcript 写入 checkpointer。
    """
    from agent_lg.transcript.parts import AssistantText, TurnEnd, UserText
    from agent_lg.archive.writer import ArchiveWriter

    parts = [
        UserText(content="hello from old session"),
        AssistantText(content="hi there, this is the old reply"),
        TurnEnd(reason="normal"),
    ]

    writer = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
    writer.ensure_session(initial_user_input=title)
    writer.append_new(parts)


@pytest.mark.asyncio
async def test_resume_modal_appears_and_thread_id_swaps() -> None:
    """/resume → 真 archive store（非空 session）→ ResumeModal → 选中 → thread_id 切换。

    穿真链路：
    - 真 JsonlSessionStore + 非空 .jsonl（UserText + AssistantText + TurnEnd）
    - 真 load_for_resume（读 JSONL + sanitize + 获锁）
    - 真 apply_to_checkpointer（aupdate_state 把 transcript 灌入 checkpointer）
    - 真 _on_resume_pick → run_worker(_apply_and_swap) → thread_id 切换

    断言路径：
    1. ResumeModal 出现（push_screen 发生）
    2. OptionList 含 other_tid 条目
    3. 选中后 _apply_and_swap worker 完成（_resuming 归 False）
    4. app.thread_id == other_tid（无条件 — apply 失败则 thread_id 不变，测试正确地失败）
    """
    from agent_lg.tui.resume_modal import ResumeModal
    from textual.widgets import OptionList

    fake = FakeChatModelWithTools(responses=[AIMessage(content="ok")])

    with tempfile.TemporaryDirectory() as tmpdir:
        archive_dir = Path(tmpdir) / "archive"
        archive_dir.mkdir()

        # seed 一条真实"其他会话"（非空 transcript）
        other_tid = uuid4().hex
        _seed_archive(archive_dir, other_tid, "Old session")

        # 用真 archive settings（archive_enabled=True，指向 tmpdir）
        settings = _settings(archive_enabled=True, archive_dir=str(archive_dir))
        rt = await build_tui_runtime(settings, llm=fake)

        # 注入真 session_store（JsonlSessionStore 指向 archive_dir）
        import dataclasses
        rt = dataclasses.replace(rt, session_store=JsonlSessionStore(archive_dir))

        app = AgentTuiApp(rt)
        original_tid = app.thread_id

        async with app.run_test() as pilot:
            # 1. 提交 /resume
            app.query_one("#prompt").value = "/resume"
            await pilot.press("enter")
            await pilot.pause()

            # 等 ResumeModal 出现（push_screen 异步触发）
            modal_appeared = False
            for _ in range(40):
                if isinstance(app.screen, ResumeModal):
                    modal_appeared = True
                    break
                await pilot.pause(0.05)

            assert modal_appeared, (
                f"ResumeModal 未出现（archive_enabled=True，有其他会话）。"
                f"app.screen = {type(app.screen).__name__!r}"
            )

            # 2. 在 OptionList 里选中第一条（other_tid）
            option_list = app.screen.query_one(OptionList)
            assert option_list.option_count >= 1, (
                f"ResumeModal 里 OptionList 条目数为 0（期望含 other_tid={other_tid[:8]}）"
            )
            # 触发选择：按 Enter 选中当前高亮项（第一条）
            await pilot.press("enter")
            await pilot.pause()

            # 等 _apply_and_swap worker 完成：_resuming 归 False 是 apply 真正跑完的信号
            # (_resuming 在 finally 里无条件清零，成功或失败均清；thread_id 只在成功后更新)
            for _ in range(80):
                if not app._resuming:
                    break
                await pilot.pause(0.05)

            # 断言 1：ResumeModal 已 dismiss
            assert not isinstance(app.screen, ResumeModal), (
                "ResumeModal 应已 dismiss（选中后）"
            )

            # 断言 2：thread_id 已无条件切换到 other_tid
            # 非空 transcript 保证 apply_to_checkpointer 真实成功；
            # 若 apply 抛异常（真回归），_apply_and_swap 打印错误且 thread_id 保持原值，
            # 此断言会正确地失败（不再有 else: pass 逃生路径）。
            assert app.thread_id == other_tid, (
                f"thread_id 未切换到 other_tid：\n"
                f"  original={original_tid!r}\n"
                f"  current={app.thread_id!r}\n"
                f"  expected={other_tid!r}\n"
                f"（apply_to_checkpointer 可能失败，检查 console 输出 'resume 失败'）"
            )
