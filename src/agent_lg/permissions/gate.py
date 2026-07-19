"""check_permission：评估 → 需 ask 则发事件 + await Future → 返回 Decision。

gate 是唯一"知道要发事件"的地方；rules/matchers/defaults 是纯函数。
挂起用 asyncio.Future（对 LangGraph 图零侵入）；oneshot/关开关降级为 allow。

设计见 mydocs/specs/2026-07-19-tool-permission-design.md §4。
"""
from __future__ import annotations
import logging
from uuid import uuid4
from langchain_core.callbacks.manager import adispatch_custom_event
from agent_lg.permissions.defaults import is_sensitive
from agent_lg.permissions.matchers import match
from agent_lg.permissions.models import ApprovalRequest, Decision
from agent_lg.permissions.pending import get_pending
from agent_lg.permissions.rules import Rule, Ruleset, evaluate

_logger = logging.getLogger(__name__)


async def _dispatch(event_name: str, data: dict) -> None:
    """adispatch_custom_event 的安全包装。

    在测试或未处于活跃 LangChain run 上下文时，adispatch_custom_event 会
    抛 RuntimeError("Unable to dispatch an adhoc event without a parent run id")。
    权限事件属于可选通知，不应影响核心执行路径——此处吞掉 RuntimeError。
    """
    try:
        await adispatch_custom_event(event_name, data)
    except RuntimeError:
        pass


def summarize_args(tool_name: str, tool_args: dict) -> str:
    if tool_name == "run_shell":
        return str(tool_args.get("command", ""))[:200]
    if tool_name == "write_file":
        return f"path={tool_args.get('path', '')}"
    return ", ".join(sorted(tool_args.keys()))


async def check_permission(
    *,
    tool_name: str,
    tool_args: dict,
    session_ruleset: Ruleset,
    enabled: bool,
    interactive: bool,
) -> Decision:
    if not enabled or not interactive:
        _logger.debug(
            "permission gate downgraded (enabled=%s interactive=%s) tool=%s",
            enabled, interactive, tool_name,
        )
        return "allow"

    decision, reason = evaluate(
        tool_name, tool_args, session_ruleset,
        safety_fn=is_sensitive, matcher_fn=match,
    )
    if decision in ("allow", "deny"):
        return decision

    # ask：挂起等人
    request_id = uuid4().hex[:8]
    pend = get_pending()
    fut = pend.create(request_id)
    req = ApprovalRequest(
        request_id=request_id,
        tool_name=tool_name,
        args_summary=summarize_args(tool_name, tool_args),
        reason=reason,
        options=["once", "session", "deny"],
    )
    await _dispatch("permission_asked", req.model_dump())
    try:
        reply = await fut
    finally:
        pend.discard(request_id)

    if reply.decision == "deny":
        return "deny"
    if reply.scope == "session":
        # session always：加 allow 规则，同工具后续放行（safety 仍会拦，因它优先）
        session_ruleset.add(Rule(tool_name=tool_name, content=None, behavior="allow"))
    return "allow"
