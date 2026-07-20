"""HTTP 端点：POST /api/chat/stream（SSE 合并端点）+ GET /api/sessions。

GET /api/sessions/{thread_id} 返回历史帧列表（project_history 投影），已完整实现。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent_lg.cli.attachments import validate_media
from agent_lg.errors import MediaError
from agent_lg.transcript import FilePart
from agent_lg.runtime.cancellation import CancellationToken
from agent_lg.web.channel import EventChannel
from agent_lg.web.deps import WebState, get_web_state
from agent_lg.web.driver import drive_turn
from agent_lg.web.history import project_history

router = APIRouter(prefix="/api")


class AttachmentRef(BaseModel):
    ref: str
    mime: str
    filename: str | None = None


class ChatRequest(BaseModel):
    session_id: str | None = None
    text: str
    attachments: list[AttachmentRef] | None = None


class PermissionReply(BaseModel):
    decision: Literal["allow", "deny"]
    scope: Literal["once", "session"] = "once"


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    web_state: WebState = Depends(get_web_state),
) -> StreamingResponse:
    session_id = req.session_id or uuid4().hex
    channel = EventChannel()
    web_state.channels[session_id] = channel
    token = CancellationToken()

    attachments: list[FilePart] | None = None
    if req.attachments:
        attachments = [
            FilePart(mime=a.mime, ref=a.ref, filename=a.filename)
            for a in req.attachments
        ]

    producer = asyncio.create_task(
        drive_turn(
            web_state=web_state,
            session_id=session_id,
            text=req.text,
            token=token,
            attachments=attachments,
        )
    )

    async def _sse() -> AsyncIterator[str]:
        yield ": connected\n\n"  # SSE 注释心跳，稳定中间层连接
        try:
            async for frame in channel.subscribe():
                yield f"data: {frame.model_dump_json()}\n\n"
        finally:
            # 断连（客户端关页）→ 双管取消：
            # 1. token.cancel()：协作式信号，覆盖非挂起轮询路径。
            # 2. producer.cancel()：Task-level cancel，击穿 gate 里 `await fut` 的裸 await
            #    （token 是协作式 Event，对裸 await 无效；只有 Task.cancel 能在 await 边界注入
            #    CancelledError，参见 tests/integration/tools/test_wrap_permission.py::
            #    test_cancel_during_approval_clears_pending）。
            if not producer.done():
                token.cancel()
                producer.cancel()
            web_state.channels.pop(session_id, None)

    return StreamingResponse(_sse(), media_type="text/event-stream")


@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    web_state: WebState = Depends(get_web_state),
) -> dict[str, str]:
    """收 multipart 字节 → 校验类型/大小 → store_blob → 返回 ref/mime/filename。"""
    data = await file.read()
    mime = file.content_type or "application/octet-stream"
    try:
        validate_media(mime, len(data))
    except MediaError as exc:  # 含 MediaUnsupportedError 子类
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ref = web_state.blob_store.store(data, mime)
    return {"ref": ref, "mime": mime, "filename": file.filename or ""}


@router.get("/sessions")
async def sessions(
    web_state: WebState = Depends(get_web_state),
) -> list[dict[str, object]]:
    entries = web_state.session_store.list_sessions()
    return [
        {
            "thread_id": e.thread_id,
            "title": e.title,
            "updated_at": e.updated_at.isoformat(),
            "part_count": e.part_count,
        }
        for e in entries
    ]


@router.get("/sessions/{thread_id}")
async def session_detail(
    thread_id: str,
    web_state: WebState = Depends(get_web_state),
) -> dict[str, object]:
    # 未知 session → session_store.load(tid) 抛 FileNotFoundError → 404
    # （此路径依赖 JsonlSessionStore 实现；NullSessionStore 返回空记录而非抛异常）
    try:
        transcript = web_state.session_store.load(thread_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail=f"session {thread_id} not found"
        ) from exc
    frames = project_history(transcript.parts, session_id=thread_id)
    return {
        "session_id": thread_id,
        "frames": [f.model_dump() for f in frames],
    }


@router.post("/permission/{request_id}")
async def resolve_permission(
    request_id: str,
    reply: PermissionReply,
    web_state: WebState = Depends(get_web_state),  # noqa: ARG001  # 保持依赖签名一致
) -> dict[str, str]:
    """回填一次挂起的审批裁决。未知/已完成 request_id → 404。

    裸 request_id 定位(本地单用户非多租户);get_pending().resolve 已有
    future.done() 幂等守卫,竞速/重复提交安全。
    """
    from agent_lg.permissions.models import ApprovalReply
    from agent_lg.permissions.pending import get_pending

    ok = get_pending().resolve(
        request_id, ApprovalReply(decision=reply.decision, scope=reply.scope)
    )
    if not ok:
        raise HTTPException(
            status_code=404, detail=f"no pending approval {request_id}"
        )
    return {"resolved": request_id}
