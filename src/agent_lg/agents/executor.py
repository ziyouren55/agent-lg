"""run_subagent:subagent 执行主体(Phase 2B §2.6)。

主 LLM 通过 spawn_subagent 工具委派任务时,ToolNode 会调本模块的 run_subagent。
run_subagent 构造独立的 subagent graph,喂 child_token,跑子 stream,收 last_text,
包 XML 返回。

设计取舍:
- 子 graph 每次新建、不 cache:几十 ms 开销可接受;spec 变更立即生效;无缓存心智。
- 子 InMemorySaver 独立:函数返回后 GC;不与主 checkpointer 交叠。
- 子只挂 recursion 补偿，不挂 cancel 补偿：recursion 需合成事件让 executor 走
  XML error 分支；cancel 走 CancelledError 穿透，主 turn 补偿覆盖 orphan ToolResult
  已够（子 InMemorySaver 函数返回即 GC，写 Cancelled Part 无观察后果）。详见 spec §2.6。
- CancelledError 穿透而非包 XML:主 turn 的 cancel_compensation 会补孤儿 ToolResult;
  这里 cancelled 分支 XML 写出来也不会被消费(ToolNode 收不到 return,只见 CancelledError 冒泡)。
- _short_traceback(exc) 截断到 200 字:防主 LLM 上下文被吞。

关联 spec: mydocs/specs/2026-07-08-subagent-design.md §2.6
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from typing import Literal
from uuid import uuid4

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.config.settings import Settings
from agent_lg.graphs.react import build_react_graph
from agent_lg.graphs.state import initial_react_state
from agent_lg.runtime import current_token, run_agent_stream
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.transcript.parts import AssistantText

_logger = logging.getLogger(__name__)


async def _subagent_recursion_compensate(
    *,
    app: object,  # CompiledStateGraph, untyped to avoid import cycle
    config: dict[str, object],
    thread_id: str | None,
    reason: Literal["grants_exhausted", "hard_ceiling"],
    step: int,
    soft_limit: int,
) -> dict[str, object]:
    """run_agent_stream 撞顶时的最小补偿回调。

    不写子 transcript(子 turn 的 transcript 由 run_agent_stream 内核自己管理)。
    只返回 on_recursion_limit 合成事件,让 executor 内的事件循环能检测到撞顶状态。
    """
    return {
        "event": "on_recursion_limit",
        "data": {
            "reason": reason,
            "step": step,
            "soft_limit": soft_limit,
        },
    }


async def _dispatch(event_name: str, data: dict[str, object]) -> None:
    """adispatch_custom_event 的安全包装。

    在测试或未处于活跃 LangChain run 上下文时,adispatch_custom_event 会
    抛 RuntimeError("Unable to dispatch an adhoc event without a parent run id")。
    subagent_event 属于可选遥测,不应影响核心执行路径——此处吞掉 RuntimeError。
    """
    try:
        await adispatch_custom_event(event_name, data)
    except RuntimeError:
        pass


async def run_subagent(
    *,
    agent_name: str,
    prompt: str,
    tool_call_id: str,
    subagent_registry: SubAgentRegistry,
    main_tools: list[BaseTool],
    settings: Settings,
    llm: BaseChatModel,
) -> str:
    """subagent 执行主体。返回 XML 包装的 <task_result>。

    参数:
        agent_name: 由主 LLM 从 spawn_subagent tool schema 里挑选。
        prompt: 主 LLM 给子的 task 描述。
        tool_call_id: 主 LLM 调 spawn_subagent 时的 tool_call id（ToolNode 经
            InjectedToolCallId 注入）。写进 child metadata + subagent_event data，
            建立父子语义边界（Q11-B'：web 嵌套 / CLI debug / archive 轨迹）。
        subagent_registry: 装配阶段构造的 registry(CLI 层持有)。
        main_tools: **装配前** 的主 tools 列表(不含 spawn_subagent 本身)。
            executor 按 spec.allowed_tools 过滤,子 subagent 拿到的是过滤后子集。
        settings: 全局 Settings(用于 react_soft_limit / recursion 配置)。
        llm: 复用主 agent 的 LLM 实例(future work:model_override 时切换)。

    返回:XML 字符串,主 LLM 视角总是"字符串",无 exception 冒到主 turn(除
    CancelledError 由 spec §4 穿透补偿)。
    """
    # ===== 1. 拿 spec、过滤 tools =====
    # spec 未知抛 ValueError(冒到 ToolNode 转 error ToolMessage,主 LLM 看
    # available 列表可改 agent_name 重试)。
    spec = subagent_registry.get(agent_name)
    child_tools = [t for t in main_tools if t.name in spec.allowed_tools]
    if not child_tools:
        raise ValueError(
            f"subagent {agent_name!r} allowed_tools filter left 0 tools. "
            f"allowed={sorted(spec.allowed_tools)}, "
            f"main={sorted(t.name for t in main_tools)}"
        )

    # ===== 2. spawn child token =====
    # 父 cancel 广播到 child(分支 B WeakSet 机制自动生效);child cancel
    # 不影响 parent(subagent OOM/timeout 不牵连主 agent)。
    parent_token = current_token()
    child_token = parent_token.spawn_child()

    # ===== 3. 构造子 graph =====
    # 子 InMemorySaver 独立;函数返回后 GC。复用主 agent 的 serde 白名单
    # 保证 Cancelled / TurnEnd / AssistantText 等 Part 类型能正确序列化。
    child_saver = InMemorySaver(serde=make_repl_serde())
    child_app = build_react_graph(
        llm=llm,
        tools=child_tools,
        checkpointer=child_saver,
        system_prompt=spec.system_prompt,
    )
    child_thread_id = uuid4().hex
    inputs = initial_react_state(prompt)

    # ===== 4. 派 task_id、外发 on_subagent_start =====
    # task_id 用 uuid4 前 8 字符,给 UI 展示时区分并发调用(首版串行,仍派 id
    # 便于 renderer 前缀区分)。start_ts 后面算 duration。
    # 注意:task_id 必须在 config 构造之前初始化,方式 D 需要把 task_id 写入
    # child config.metadata,让 LangChain callback manager 传播到所有子事件,
    # renderer 顶部识别 agent_lg_subagent=True 过滤子事件,避免与 subagent_event
    # 分流的单行摘要双显。
    task_id = uuid4().hex[:8]
    start_ts = time.monotonic()

    config: dict[str, object] = {
        "configurable": {"thread_id": child_thread_id},
        "recursion_limit": settings.react_soft_limit,
        # 方式 D(2026-07-08 手测修正):给子 graph config 打 metadata 标记,
        # LangChain callback manager 会把 metadata 传播到所有子事件。renderer
        # 顶部识别 event.metadata.agent_lg_subagent,非 debug 完全跳过(避免与
        # subagent_event start/end/tool_start 分流的单行摘要双显)。debug 模式
        # 加 [subagent:<task_id>] 前缀走既有 dispatch 展开。
        "metadata": {
            "agent_lg_subagent": True,
            "agent_lg_subagent_task_id": task_id,
            "agent_lg_subagent_agent_name": agent_name,
            "agent_lg_subagent_parent_tool_call_id": tool_call_id,
        },
    }
    child_recursion_cfg = RuntimeRecursionConfig.from_settings(settings)
    llm_step_count = 0
    tool_call_count = 0
    tool_names: list[str] = []

    await _dispatch(
        "subagent_event",
        {
            "task_id": task_id,
            "agent_name": agent_name,
            "phase": "start",
            "parent_tool_call_id": tool_call_id,
            "prompt": prompt,
        },
    )

    # ===== 5. 跑子 stream;转发事件 =====
    # 子的 recursion 补偿挂在 on_recursion_compensate(合成事件让 executor 走 XML error);
    # cancel 补偿故意不挂(子 saver GC-only,见模块 docstring)——cancel 走 CancelledError
    # 穿透到 executor 的 except CancelledError 分支,再穿透到主 turn 的 cancel_compensation。
    status: Literal["completed", "cancelled", "error"] = "completed"
    error_reason: str | None = None
    try:
        async for ev in run_agent_stream(
            child_app,
            inputs,
            config,
            token=child_token,
            recursion_config=child_recursion_cfg,
            on_recursion_compensate=_subagent_recursion_compensate,
        ):
            if ev.get("event") == "on_tool_start":
                name = ev.get("name", "")
                if name and name not in tool_names:
                    tool_names.append(name)
            elif ev.get("event") == "on_chat_model_end":
                llm_step_count += 1
            elif ev.get("event") == "on_tool_end":
                # wrap_tool 双层结构 → 外层 wrapper output 是 str(_runner return),
                # 内层 ToolNode output 是 ToolMessage。只数内层。
                output = ev.get("data", {}).get("output")
                if isinstance(output, ToolMessage):
                    tool_call_count += 1
            elif ev.get("event") == "on_recursion_limit":
                # run_agent_stream 消化了 GraphRecursionError 并转成合成事件;
                # executor 在此捕获,转换为 XML error 分支。
                status = "error"
                ev_data = ev.get("data") or {}
                reason_tag = ev_data.get("reason", "grants_exhausted")
                step_hit = ev_data.get("step", 0)
                error_reason = f"recursion_exhausted: {reason_tag} at step {step_hit}"
            await _dispatch(
                "subagent_event",
                {
                    "task_id": task_id,
                    "agent_name": agent_name,
                    "phase": "inner",
                    "parent_tool_call_id": tool_call_id,
                    "inner": ev,
                },
            )
    except asyncio.CancelledError:
        # cancel 穿透——主 turn 的 cancel_compensation 接住。不发 on_subagent_end;
        # 主 turn 的 Cancelled Part + orphan ToolResult 语义已覆盖。
        raise
    # 注:subagent timeout 由 spawn_subagent 外层 wrap_tool 的 asyncio.wait_for
    # 兜(wrap.py),超时转 ToolError → error ToolMessage,发生在 run_subagent
    # **外部**,到不了这里。run_agent_stream 内部无 wait_for/timeout,所以
    # try 块里不会冒 asyncio.TimeoutError(曾有一条 except 分支,是不可达死代码,
    # 已删)。万一未来内部真引入超时,下面的 except Exception 仍会转 XML error。
    except GraphRecursionError as exc:
        # 子 turn recursion 撞顶 → 走 XML error 分支
        status = "error"
        error_reason = f"recursion_exhausted: {exc}"
    except Exception as exc:  # noqa: BLE001
        # 其他异常统一走 XML error 分支(不冒到主 LLM,避免主 turn 崩)
        status = "error"
        error_reason = _short_traceback(exc)

    # ===== 6. 从子 checkpoint 抽 last AssistantText =====
    # 即使子 turn error 也尝试抽 last_text —— 有些错误发生前子 LLM 已给出
    # 部分答案,给主 LLM 看到 partial 有价值。
    last_text = ""
    try:
        snapshot = await child_app.aget_state(config)
        transcript = snapshot.values.get("transcript", []) or []
        last_text = _extract_last_assistant_text(transcript)
    except Exception as exc:  # noqa: BLE001
        _logger.warning("subagent %s: failed to read final state: %s", task_id, exc)

    # ===== 7. 外发 on_subagent_end =====
    duration = time.monotonic() - start_ts
    await _dispatch(
        "subagent_event",
        {
            "task_id": task_id,
            "agent_name": agent_name,
            "phase": "end",
            "parent_tool_call_id": tool_call_id,
            "status": status,
            "steps": llm_step_count,
            "tool_calls": tool_call_count,
            "tools": tool_names,
            "duration_sec": duration,
        },
    )

    # ===== 8. XML wrap =====
    return _format_result_xml(
        task_id=task_id,
        agent_name=agent_name,
        status=status,
        reason=error_reason,
        content=last_text or "(no output)",
    )


# ─────────────────────────────────────────────────────────────
# 私有 helpers
# ─────────────────────────────────────────────────────────────


def _extract_last_assistant_text(transcript: list[object]) -> str:
    """从 transcript 拿最后一条 AssistantText 的 content。无则返空串。"""
    for part in reversed(transcript):
        if isinstance(part, AssistantText):
            return part.content
    return ""


def _short_traceback(exc: BaseException) -> str:
    """截断到 200 字以内,保留 exc 类型 + 消息 + 少量 traceback。"""
    tb_str = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    if len(tb_str) > 200:
        tb_str = tb_str[:197] + "..."
    return tb_str


def _format_result_xml(
    *,
    task_id: str,
    agent_name: str,
    status: Literal["completed", "cancelled", "error"],
    reason: str | None,
    content: str,
) -> str:
    """XML 格式化:含 task_id / agent / status / (可选) reason / content。

    XML attr value 里的 & 和 " 转义(足够安全,不用 xml.sax.saxutils 避免依赖)。
    reason 截断到 200 字以内(防主 LLM 上下文被吞)。
    """
    attrs = f'task_id="{task_id}" agent="{agent_name}" status="{status}"'
    if reason:
        safe_reason = reason.replace("&", "&amp;").replace('"', "&quot;")[:200]
        attrs += f' reason="{safe_reason}"'
    return f"<task_result {attrs}>\n{content}\n</task_result>"
