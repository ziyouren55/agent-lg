"""权限决策 DTO：Decision 枚举 + 审批请求/应答契约。"""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel

Decision = Literal["allow", "ask", "deny"]

class ApprovalRequest(BaseModel):
    """一次审批请求（内核 → 壳层，经 custom_event 传）。"""
    request_id: str
    tool_name: str
    args_summary: str
    reason: str
    options: list[Literal["once", "session", "deny"]]

class ApprovalReply(BaseModel):
    """壳层 → 内核的应答（经 PendingApprovals.resolve 回填）。"""
    decision: Literal["allow", "deny"]
    scope: Literal["once", "session"] = "once"
    message: str | None = None
