"""最小 ReAct 图工厂（Phase 2A：加 reflection 节点；Phase 3：加 compact 节点）。

图结构：
    START --(route_compact)--> compact | call_llm
    compact -> call_llm
    call_llm --(route_after_agent)--> tools | reflect | END
    tools --(route_compact)--> compact | call_llm
    reflect --(route_after_reflect)--> call_llm | END

route_compact 在两处使用：turn 入口（START）和工具结果回流（tools 出口）。
后者是关键——单 turn 内多轮工具调用会让 transcript 字数飞涨，光在 START
检测一次会让"循环内堆爆"绕过 compact。每次 ToolResult 写完都重检字数即可。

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
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agent_lg.media.blob import BlobStore
from agent_lg.compaction import (
    compact_transcript,
    should_compact,
)
from agent_lg.compaction.estimate import build_tools_schema_text
from agent_lg.config.settings import Settings, get_settings
from agent_lg.context.prune import prune_parts_for_llm
from agent_lg.graphs.reflection import make_reflect_node, should_reflect  # noqa: F401  # should_reflect 暂随 reflect 连线切断而闲置,保留待恢复(见 route_after_agent)
from agent_lg.graphs.state import ReactState
from agent_lg.llm.client import DefaultLLMClient, LLMClient
from agent_lg.llm.factory import resolve_client_protocol
from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT
from agent_lg.transcript import (
    AssistantText,
    Part,
    StepStart,
    ToolCall,
    ToolResult,
    Transcript,
    TurnEnd,
    UserText,
    part_from_tool_message,
    parts_from_ai_message,
)


def _route_compact(
    state: ReactState,
    *,
    enabled: bool,
    threshold_tokens: int,
    failure_streak_max: int,
    calibration: float,
    tools_schema_text: str | None,
    system_prompt_text: str | None,
) -> str:
    """token-based 触发判定 + L5 熔断 → compact / call_llm。

    路由短路顺序:
    1. enabled=False → call_llm
    2. compact_failure_streak >= failure_streak_max → call_llm (熔断)
    3. should_compact(...) → compact
    4. else → call_llm

    熔断段是方向 4 防 LLM 反复失败把 turn 拖死的兜底; streak 在 compact
    节点写回 state, 用户手动 /compact 才能 reset (见 spec §4.5)。

    last_input_tokens > 0 时优先用真实 token; 缺失走 chars/4 降级
    (实现细节在 should_compact)。state 不带 last_input_tokens key 时
    .get 默认 0,等同首轮降级路径。

    tools_schema_text 供 should_compact 补齐 tools schema 估算口径。
    system_prompt_text 供 should_compact 补齐 system prompt 估算口径。
    """
    if not enabled:
        return "call_llm"
    if state.get("compact_failure_streak", 0) >= failure_streak_max:
        return "call_llm"
    if should_compact(
        last_input_tokens=state.get("last_input_tokens", 0),
        transcript=state.get("transcript", []),
        threshold_tokens=threshold_tokens,
        calibration=calibration,
        tools_schema_text=tools_schema_text,
        system_prompt_text=system_prompt_text,
    ):
        return "compact"
    return "call_llm"


def route_after_agent(state: ReactState) -> str:
    """二选一路由：tools / END。（reflect 连线已暂时切断，见下）

    判断顺序：
    1. transcript 末尾（跳过 StepStart/TurnEnd）是 ToolCall → tools
    2. 否则 → END

    router 严格只做分流，不做业务判断。

    Step 8.1 起：从 transcript 派路由信号，不再读 state["messages"]——
    "末尾 AIMessage 有 tool_calls" 等价于 "transcript 末尾（跳过 step
    标记）是 ToolCall Part"。call_llm 写 transcript 时，AIMessage 拆成
    AssistantText? + ToolCall*，所以倒序扫到的第一个非 step 标记 Part
    若是 ToolCall，就是 LLM 想调工具。

    2026-07-19 暂时切断 reflect 连线：
    should_reflect 的 _repeated_tool_args 规则在真实交互下会误触发——
    用户反复调同一命令 + 取消/拒绝时，cancel 补偿留下的重复 ToolCall
    (status=cancelled/error) 会被误判为"agent 卡死重复调用"，导致正常
    问答结束时冒出 reflect。根因坐实：与审批/取消机制无关，是规则本身
    只比 ToolCall 签名、不看调用是否被取消/失败的语义缺陷
    （证据见 mydocs/problems/2026-07-19-approval-prompt-bare-session-sigint.md
    末尾的关联记录 / 复现脚本）。

    切断方式：router 直接 END，不再调 should_reflect、永不返回 "reflect"。
    reflect 节点、reflect 边、reflection state 字段全部保留（零删除），
    随时可恢复或改成"按调用结果过滤 repeated 统计"的修法。恢复只需还原
    本函数末尾的 should_reflect 分支。
    """
    transcript = state["transcript"]
    for part in reversed(transcript):
        if isinstance(part, (StepStart, TurnEnd)):
            continue
        if isinstance(part, ToolCall):
            return "tools"
        break
    # reflect 连线暂时切断：final 时刻直接结束，不走 should_reflect。
    # 恢复：还原为
    #     triggered, _rule = should_reflect(state)
    #     if triggered:
    #         return "reflect"
    #     return END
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


def _make_compact_node(
    *, client: LLMClient, settings: Settings, tools_schema_text: str | None,
    system_prompt_text: str | None,
) -> Callable[[ReactState], Awaitable[dict[str, Any]]]:
    """構造 compact 節點。闭包注入 client + settings + tools_schema_text + system_prompt_text。"""
    async def compact(state: ReactState) -> dict[str, Any]:
        transcript = state.get("transcript", [])
        new_parts, stats = await compact_transcript(
            transcript=transcript,
            client=client,
            tail_budget_tokens=settings.effective_tail_budget(),
            compact_threshold_tokens=settings.compact_threshold_tokens(),
            failure_streak_max=settings.compact_failure_streak_max,
            prior_streak=state.get("compact_failure_streak", 0),
            tail_candidate_turns=settings.tail_candidate_turns,
            summary_max_chars=settings.compact_summary_max_chars,
            tool_output_max_chars_for_llm=settings.tool_output_max_chars_for_llm,
            protected_tools_for_llm=frozenset(settings.protected_tools_for_llm),
            calibration=settings.token_estimate_calibration,
            tools_schema_text=tools_schema_text,
            system_prompt_text=system_prompt_text,
        )
        return {
            "transcript": new_parts,
            "compact_events": [stats.model_dump()],
            "compact_failure_streak": stats.streak_after,
        }

    return compact


CallLLMNode = Callable[[ReactState], Awaitable[dict[str, Any]]]


def _transcript_tail_is_final_answer(transcript: list[Part]) -> bool:
    """transcript 末尾是否是"无后续 ToolCall 的 AssistantText"形态。

    定义：从尾部倒着扫，跳过 StepStart/TurnEnd；若第一个非跳过 Part 是
    AssistantText，且该 AssistantText 与上一个分组边界（UserText / ToolResult /
    列表起点）之间没有 ToolCall，则视为 final answer 形态。

    存在 ToolCall（无论在 AssistantText 之前还是之后没有 TurnEnd 关闭分组）
    都说明这条 step 还没"完结成纯文本回答"，路由层会让它走 tools；不属于 bug。
    """
    # 从尾部跳过 StepStart / TurnEnd
    i = len(transcript) - 1
    while i >= 0 and isinstance(transcript[i], (StepStart, TurnEnd)):
        i -= 1
    if i < 0:
        return False
    if not isinstance(transcript[i], AssistantText):
        return False
    # 倒扫 AssistantText 之前，看 ToolCall 之前是否先碰到分组边界
    j = i - 1
    while j >= 0:
        p = transcript[j]
        if isinstance(p, (UserText, ToolResult)):
            # 边界先到——AssistantText 与边界之间无 ToolCall
            return True
        if isinstance(p, ToolCall):
            # ToolCall 在 AssistantText 之前 → 这是 mixed reply（thinking + tool_calls）
            # 但当前 step 还在执行（无 TurnEnd 已被跳过），不算 final
            return False
        j -= 1
    # 走到列表头都没碰到边界 → AssistantText 之前只有 StepStart/TurnEnd
    return True


def _make_call_llm(
    client: LLMClient,
    prompt_text: str,
    tools: list[BaseTool],
    *,
    keep_turns: int = 2,
    tool_output_max_chars: int = 2000,
    protected_tools: frozenset[str] = frozenset({"task_write"}),
    protocol: str | None = None,
    blob_store: BlobStore | None = None,
    system_prompt_provider: Callable[[], str] | None = None,
    recall_provider: Callable[[], str] | None = None,
) -> CallLLMNode:
    """call_llm 节点工厂。

    入口断言 + prune + 调 client.call(system, messages, tools) → 写 transcript。

    protocol/blob_store: 透传给 derive_for_llm，让 FilePart 投成多模态 block。
    两者为 None（文字路径）时 FilePart 被跳过，投影逐字不变。

    与 PR1 对比的变化：
    - 不再持 chat (Runnable)，持 client (LLMClient) + tools（用于每次调
      client.call）
    - 不再显式调 compat 层与 SystemMessage 拼接——这两件事在
      DefaultLLMClient.call 内部统一做
    - provider 字段不再需要——client 自己持有

    入口断言：transcript 末尾是"无后续 ToolCall 的 AssistantText"（即 final
    answer 形态）时直接 RuntimeError。防御未来路由层错把 final answer 喂回来——
    砍 policy._finishing_* 后理论上没路径会出现这种 state，断言确保未来谁加
    新规则又把这条边引回来时立刻爆炸；不让 client.call 内部静默追加伪
    HumanMessage 让 LLM 演下去（即"自作主张第 N 轮"症状）。
    详见 mydocs/specs/2026-05-31-reflection-minimal-fix-design.md。

    prune：每次进 LLM 前先对 Part 列表做 ToolResult 截断,再 derive_for_llm 投影。
    设计见 mydocs/specs/2026-06-17-compaction-direction-5-6-7-design.md §2.E。
    """

    async def call_llm(state: ReactState) -> dict[str, Any]:
        transcript = state["transcript"]
        if _transcript_tail_is_final_answer(transcript):
            raise RuntimeError(
                "call_llm received final AssistantText at transcript tail. "
                "Routing layer should have ended the turn. "
                "Bug in route_after_agent / route_after_reflect."
            )
        pruned_parts, stats = prune_parts_for_llm(
            transcript,
            keep_turns=keep_turns,
            tool_output_max_chars=tool_output_max_chars,
            protected_tools=protected_tools,
        )
        pruned = Transcript.from_parts(pruned_parts).derive_for_llm(protocol, blob_store)
        # 召回正文动态注入(messages 尾):provider 返非空串时,追加一条 transient
        # HumanMessage 到喂 LLM 的 messages 末——仅本次 call 可见,绝不写回
        # transcript/new_parts(故不进 checkpoint 累积、不进 archive)。这是记忆
        # 召回的"动态 prompt 注入"路径(spec §4.1:正文进 messages 尾而非 system):
        # 每轮变的正文若进 transcript 会作为历史累积/重放,进 system 会击穿 cache。
        # 与 system_prompt_provider(A5,CLAUDE.md+索引进 system)是两条独立注入通道。
        # react.py 只认 Callable,零 memory import,守分层红线。
        if recall_provider is not None:
            recall_text = recall_provider()
            if recall_text:
                pruned = [*pruned, HumanMessage(content=recall_text)]
        # StepStart 在调 LLM 前一刻写入——即便 LLM 抛异常也算"开始过这一步"。
        new_parts: list[Part] = [StepStart()]
        full_system = prompt_text + (system_prompt_provider() if system_prompt_provider else "")
        reply = await client.call(
            system=full_system,
            messages=pruned,
            tools=tools,
        )
        # 把 reply 拆成 AssistantText? + ToolCall*；
        # 没 tool_calls 表示这一 step 完结，再补一条 TurnEnd。
        new_parts.extend(parts_from_ai_message(reply))
        if not reply.tool_calls:
            new_parts.append(TurnEnd(reason="normal"))
        # 提取真实 input_tokens (跨 provider 统一在 LangChain AIMessage 上)。
        # provider 不返 usage / 异常 / 字段缺失 → 降到 0,由 should_compact 走 chars/4。
        usage = reply.usage_metadata or {}
        raw = usage.get("input_tokens")
        last_input_tokens = int(raw) if isinstance(raw, int) and raw > 0 else 0

        result: dict[str, Any] = {
            "transcript": new_parts,
            "last_input_tokens": last_input_tokens,
        }
        if stats.changed:
            result["prune_events"] = [stats]
        return result

    return call_llm


ToolsNode = Callable[[ReactState], Awaitable[dict[str, Any]]]


def _make_tools_node(tool_node: ToolNode) -> ToolsNode:
    """tools 节点工厂：包一层 ToolNode，喂派生 messages、双写 transcript。

    设计：LangGraph 内置 ToolNode 已处理工具调度 / 错误兜底（handle_tool_errors
    包成 ToolMessage(status="error")），我们不重写这套逻辑。包装层做两件事：

    1. **read 路径**（Step 7 起）：从 state["transcript"] 派生 messages 喂
       ToolNode，不再让 ToolNode 直读 state["messages"]。这样 transcript 是
       真理来源；ToolNode 内部协议绑死 messages（_parse_input 倒扫找最后一条
       AIMessage 的 tool_calls），所以仍要给它一份 messages，但用 derive 出来的。

       为什么用 to_messages 而不是 derive_for_llm：两者在 Task 3 之后
       都是纯投影（不再做协议合法化——那一步上移到 llm/compat 并由
       DefaultLLMClient.call 内部调用）。区别在于 derive_for_llm 还会做
       compaction 过滤（filter_compacted），而 tools 节点必须看到 live tail 上
       最新的 ToolCall——若在此处套 compaction 过滤，可能把当前要 dispatch 的
       ToolCall 误丢。所以 tools 节点用更"原始"的 to_messages。

    2. **write 路径**（4b 已做）：把 ToolNode 返回的 ToolMessage 列表镜像成
       ToolResult Part 一并写入 transcript。
    """

    async def tools_with_transcript(state: ReactState) -> dict[str, Any]:
        derived_messages = Transcript.from_state(state).to_messages()
        base_result = await tool_node.ainvoke({"messages": derived_messages})
        tool_messages = base_result.get("messages", [])
        transcript_parts: list[Part] = [
            part_from_tool_message(m)
            for m in tool_messages
            if isinstance(m, ToolMessage)
        ]
        return {
            "transcript": transcript_parts,
        }

    return tools_with_transcript


def build_react_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str | None = None,
    on_call_snapshot: "Callable[[list[BaseMessage]], None] | None" = None,
    on_reply_snapshot: "Callable[[Any], None] | None" = None,
    blob_store: BlobStore | None = None,
    system_prompt_provider: Callable[[], str] | None = None,
    recall_provider: Callable[[], str] | None = None,
) -> CompiledStateGraph:
    """构建并编译 ReAct + reflection 图。

    Args:
        llm: 已就绪的 chat model。同时用作 agent llm 和 reflect llm
            （reflect 走 structured output；本工厂把 llm 包成 LLMClient
            喂给三处节点，所有 provider / wire 协议适配在 DefaultLLMClient
            内部完成）。
        tools: 工具列表。空表合法 —— LLM 永远拿不到 tool schema，
               router 第一轮直接 finish。
        checkpointer: 可选状态持久化。REPL 模式传 InMemorySaver()，
            单次模式传 None（无状态一次性）。
        system_prompt: 可选 system prompt 覆写。None 或空串 "" 时用
            DEFAULT_REACT_SYSTEM_PROMPT。空串也走默认是为了防脚枪：
            拼字符串时拼出空串而静默禁掉 prompt。
        recall_provider: 可选。每次 call_llm 时调一次,返回记忆召回正文
            (已含 <system-reminder> 标签)。返非空串则作为一条 transient
            HumanMessage 追加到喂 LLM 的 messages 末——仅本次调用可见,不写
            transcript(不进 checkpoint 累积/archive)。装配层用 per-turn 可变
            holder 支撑(仿 system_prompt_provider,graphs/ 零 memory import)。
            None 时投影逐字不变(memory 关或非主 turn)。

    Returns:
        编译好的 graph。调用方调
        `app.ainvoke({"transcript": [UserText(content="..."), ...], "reflection_count": 0, "reflection_events": [], "prune_events": []})`
        启动；通常用 `agent_lg.graphs.state.initial_react_state` 直接构造。
    """
    prompt_text = system_prompt or DEFAULT_REACT_SYSTEM_PROMPT

    settings = get_settings()
    prune_keep_turns = settings.prune_keep_turns
    prune_max_chars = settings.tool_output_max_chars_for_llm
    protected = frozenset(settings.protected_tools_for_llm)

    # 一次性构造 LLMClient，喂给 call_llm / reflect / compact 三处节点。
    # 工具绑定 / SystemMessage 拼接 / 协议合法化全在 DefaultLLMClient 内部
    # 统一处理；本工厂以及三处节点对 provider / wire 协议无感。
    client = DefaultLLMClient(
        llm,
        provider=resolve_client_protocol(settings),
        on_call_snapshot=on_call_snapshot,
        on_reply_snapshot=on_reply_snapshot,
    )
    tools_schema_text = build_tools_schema_text(tools)
    reflect_node = make_reflect_node(client)

    g = StateGraph(ReactState)
    g.add_node(
        "call_llm",
        _make_call_llm(
            client,
            prompt_text,
            tools,
            keep_turns=prune_keep_turns,
            tool_output_max_chars=prune_max_chars,
            protected_tools=protected,
            protocol=resolve_client_protocol(settings),
            blob_store=blob_store,
            system_prompt_provider=system_prompt_provider,
            recall_provider=recall_provider,
        ),
    )
    # handle_tool_errors=True：工具抛任意异常都包成 ToolMessage 喂回 LLM，
    # 不让图本身崩。LLM 看到错误后自己决定是放弃还是改参重试。
    tool_node = ToolNode(tools, handle_tool_errors=True)
    g.add_node("tools", _make_tools_node(tool_node))
    g.add_node("reflect", reflect_node)
    g.add_node("compact", _make_compact_node(
        client=client, settings=settings, tools_schema_text=tools_schema_text,
        system_prompt_text=prompt_text,
    ))

    g.add_conditional_edges(
        START,
        lambda s: _route_compact(
            s,
            enabled=settings.compact_enabled,
            threshold_tokens=settings.compact_threshold_tokens(),
            failure_streak_max=settings.compact_failure_streak_max,
            calibration=settings.token_estimate_calibration,
            tools_schema_text=tools_schema_text,
            system_prompt_text=prompt_text,
        ),
        {"compact": "compact", "call_llm": "call_llm"},
    )
    g.add_edge("compact", "call_llm")
    g.add_conditional_edges(
        "call_llm",
        route_after_agent,
        {"tools": "tools", "reflect": "reflect", END: END},
    )
    # tools 出口也接 route_compact——防止单 turn 内多轮工具调用让 transcript
    # 飞涨却绕过 compact。enabled=False 时该 router 直返 call_llm，等价于无条件边。
    g.add_conditional_edges(
        "tools",
        lambda s: _route_compact(
            s,
            enabled=settings.compact_enabled,
            threshold_tokens=settings.compact_threshold_tokens(),
            failure_streak_max=settings.compact_failure_streak_max,
            calibration=settings.token_estimate_calibration,
            tools_schema_text=tools_schema_text,
            system_prompt_text=prompt_text,
        ),
        {"compact": "compact", "call_llm": "call_llm"},
    )
    g.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"call_llm": "call_llm", END: END},
    )

    return g.compile(checkpointer=checkpointer)
