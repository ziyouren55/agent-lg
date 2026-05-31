"""最小 ReAct 图工厂（Phase 2A：加 reflection 节点）。

图结构：
    START -> call_llm
    call_llm --(route_after_agent)--> tools | reflect | END
    tools -> call_llm
    reflect --(route_after_reflect)--> call_llm | END

route_after_agent 替掉 LangGraph 内置 tools_condition 的二选一，
变三选一。route_after_reflect 让 force_finish 直达 END，避免
continue 共用的回 call_llm 边把 force_finish 也带回去反复触发
reflect 直到 HARD_LIMIT。判断逻辑全在 reflection.policy
和 reflect 节点写出的 source 标记上，router 只做分流。

system_prompt 经 build 时注入；每次 call_llm 临时 prepend SystemMessage,
不进 state、不进 checkpoint——这样改 prompt 不会影响老 checkpoint。

详细设计见 mydocs/specs/2026-05-30-reflection-design.md 与
mydocs/specs/2026-05-31-reflection-minimal-fix-design.md（最小修复）。
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agent_lg.config.settings import get_settings
from agent_lg.context.prune import prune_for_llm
from agent_lg.graphs._messages import normalize_for_anthropic
from agent_lg.graphs.reflection import make_reflect_node, should_reflect
from agent_lg.graphs.state import ReactState
from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT
from agent_lg.transcript import (
    Part,
    StepFinish,
    StepStart,
    part_from_tool_message,
    parts_from_ai_message,
)


def route_after_agent(state: ReactState) -> str:
    """三选一路由：tools / reflect / END。

    判断顺序：
    1. 末尾 AIMessage 有 tool_calls → tools
    2. policy.should_reflect 命中规则 → reflect
    3. 否则 → END

    router 严格只做分流，不做业务判断；规则全在 reflection.policy。
    """
    msgs = state["messages"]
    last = msgs[-1] if msgs else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    triggered, _rule = should_reflect(state)
    if triggered:
        return "reflect"
    return END


def route_after_reflect(state: ReactState) -> str:
    """reflect 后无条件 → END。

    设计要义：reflect 只在 final 形态（call_llm 出口末尾是无 tool_calls
    AIMessage）触发——这是 graph 拓扑决定的（call_llm 出口的 ai(tool_calls)
    会被 route_after_agent 抢先送去 tools，policy 拿不到判断权）。

    所以 reflect 是"final-time 复审者"：
    - continue：reviewer 也认为此 final 合理 → END，让 final 流出去
    - force_finish：reviewer 不认可，写新 AIMessage（source=reflection-finish）
      覆盖之，仍然 END

    无论哪种 verdict，回 call_llm 都会让 ensure_user_terminal 追加伪
    HumanMessage 让 LLM 以为用户要继续——即"自作主张第 N 轮"症状。
    详见 mydocs/specs/2026-05-31-reflection-minimal-fix-design.md。
    """
    return END


CallLLMNode = Callable[[ReactState], Awaitable[dict[str, Any]]]


def _make_call_llm(
    chat: Runnable,
    prompt_text: str,
    *,
    keep_turns: int = 2,
    tool_output_max_chars: int = 2000,
    protected_tools: frozenset[str] = frozenset({"task_write"}),
) -> CallLLMNode:
    """call_llm 节点工厂。提到模块级是为了能被单测直接拿到（之前是
    build_react_graph 内部 closure 不易测）。

    入口断言：末尾是无 tool_calls 的 AIMessage 时直接 RuntimeError。
    防御未来路由层错把 final answer 喂回来——砍 policy._finishing_*
    后理论上没路径会出现这种 state，断言确保未来谁加新规则又把这条边
    引回来时立刻爆炸；不让 ensure_user_terminal 静默追加伪 HumanMessage
    让 LLM 演下去（即"自作主张第 N 轮"症状）。
    详见 mydocs/specs/2026-05-31-reflection-minimal-fix-design.md。

    prune：每次进 LLM 前对 state["messages"] 做临时拷贝裁剪（不写回 state）。
    设计见 mydocs/specs/2026-05-31-prune-context-design.md。
    """

    async def call_llm(state: ReactState) -> dict[str, Any]:
        msgs = state["messages"]
        last = msgs[-1] if msgs else None
        if isinstance(last, AIMessage) and not last.tool_calls:
            raise RuntimeError(
                "call_llm received final AIMessage at messages tail. "
                "Routing layer should have ended the turn. "
                "Bug in route_after_agent / route_after_reflect."
            )
        pruned, stats = prune_for_llm(
            list(msgs),
            keep_turns=keep_turns,
            tool_output_max_chars=tool_output_max_chars,
            protected_tools=protected_tools,
        )
        # normalize_for_anthropic 兼容 Anthropic 协议两条契约：
        # 1. 孤儿 tool_calls（中断态留下的残缺尾巴）合成 fake ToolMessage 占位
        # 2. 末尾不是 user-side message 时追加占位 HumanMessage
        # reflect 判 continue 后回 call_llm 时 state 末尾通常是 ToolMessage 或
        # AIMessage(with tool_calls)，对这两种契约 2 是 no-op；上面的断言已
        # 挡住"末尾 final AIMessage"非法形态，但中断兜底（runtime 兜
        # GraphRecursionError 后追加 ⚠️ AIMessage）会留下契约 1 违反，所以
        # 这里 normalize 必须先扫一遍补孤儿。
        normalized = normalize_for_anthropic(pruned)
        # StepStart 在调 LLM 前一刻写入——即便 LLM 抛异常也算"开始过这一步"。
        new_parts: list[Part] = [StepStart()]
        reply = await chat.ainvoke([SystemMessage(prompt_text), *normalized])
        # 把 reply 拆成 AssistantText? + ToolCall*；
        # 没 tool_calls 表示这一 step 完结，再补一条 StepFinish。
        new_parts.extend(parts_from_ai_message(reply))
        if not reply.tool_calls:
            new_parts.append(StepFinish(reason="normal"))
        result: dict[str, Any] = {
            "messages": [reply],
            "transcript": new_parts,
        }
        if stats.changed:
            result["prune_events"] = [stats]
        return result

    return call_llm


ToolsNode = Callable[[ReactState], Awaitable[dict[str, Any]]]


def _make_tools_node(tool_node: ToolNode) -> ToolsNode:
    """tools 节点工厂：包一层 ToolNode，让其同时双写 transcript。

    设计：LangGraph 内置 ToolNode 已处理工具调度 / 错误兜底（handle_tool_errors
    包成 ToolMessage(status="error")），我们不重写这套逻辑。包装层只负责把
    其返回的 ToolMessage 列表镜像成 ToolResult Part 一并写入 transcript，
    这样 transcript 就能完整记录"调了什么工具、得到什么结果"——后续 Step 5+
    才会切 derive 让 LLM 直接读 transcript。

    与 call_llm 双写对称：当前 messages 仍是真理来源，transcript 是镜像。
    """

    async def tools_with_transcript(state: ReactState) -> dict[str, Any]:
        base_result = await tool_node.ainvoke(state)
        tool_messages = base_result.get("messages", [])
        transcript_parts: list[Part] = [
            part_from_tool_message(m)
            for m in tool_messages
            if isinstance(m, ToolMessage)
        ]
        return {
            "messages": tool_messages,
            "transcript": transcript_parts,
        }

    return tools_with_transcript


def build_react_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str | None = None,
) -> CompiledStateGraph:
    """构建并编译 ReAct + reflection 图。

    Args:
        llm: 已就绪的 chat model。同时用作 agent llm 和 reflect llm
            （reflect 走 with_structured_output(ReflectionVerdict)，
            因此传未 bind tools 的原始 llm；node 内部不会再 bind tools）。
        tools: 工具列表。空表合法 —— LLM 永远拿不到 tool schema，
               router 第一轮直接 finish。
        checkpointer: 可选状态持久化。REPL 模式传 InMemorySaver()，
            单次模式传 None（无状态一次性）。
        system_prompt: 可选 system prompt 覆写。None 或空串 "" 时用
            DEFAULT_REACT_SYSTEM_PROMPT。空串也走默认是为了防脚枪：
            拼字符串时拼出空串而静默禁掉 prompt。

    Returns:
        编译好的 graph。调用方调
        `app.ainvoke({"messages": [...], "reflection_count": 0, "reflection_events": []})`
        启动。
    """
    chat = llm.bind_tools(tools)
    prompt_text = system_prompt or DEFAULT_REACT_SYSTEM_PROMPT

    settings = get_settings()
    prune_keep_turns = settings.prune_keep_turns
    prune_max_chars = settings.prune_tool_output_max_chars
    protected = frozenset(settings.prune_protected_tools)

    reflect_node = make_reflect_node(llm)

    g = StateGraph(ReactState)
    g.add_node(
        "call_llm",
        _make_call_llm(
            chat,
            prompt_text,
            keep_turns=prune_keep_turns,
            tool_output_max_chars=prune_max_chars,
            protected_tools=protected,
        ),
    )
    # handle_tool_errors=True：工具抛任意异常都包成 ToolMessage 喂回 LLM，
    # 不让图本身崩。LLM 看到错误后自己决定是放弃还是改参重试。
    tool_node = ToolNode(tools, handle_tool_errors=True)
    g.add_node("tools", _make_tools_node(tool_node))
    g.add_node("reflect", reflect_node)

    g.add_edge(START, "call_llm")
    g.add_conditional_edges(
        "call_llm",
        route_after_agent,
        {"tools": "tools", "reflect": "reflect", END: END},
    )
    g.add_edge("tools", "call_llm")
    g.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"call_llm": "call_llm", END: END},
    )

    return g.compile(checkpointer=checkpointer)
