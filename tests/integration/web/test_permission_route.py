"""POST /api/permission/{id} 反向路由集成测试。

红线:用真 get_pending() 单例(它是被测契约),不 mock 注册表。
fake 只体现在"预先在注册表放一个 future"(模拟 gate 已挂起)。
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from agent_lg.permissions.models import ApprovalReply
from agent_lg.permissions.pending import get_pending
from agent_lg.web.app import create_app


@pytest.fixture(autouse=True)
def _clean_pending() -> None:
    get_pending()._pending.clear()
    yield
    get_pending()._pending.clear()


def _client() -> TestClient:
    # mount_static=False:纯 API,不依赖 frontend/dist
    return TestClient(create_app(mount_static=False))


def test_resolve_known_request_id() -> None:
    async def _setup() -> asyncio.Future:
        return get_pending().create("abc123")

    # TestClient 有自己的 loop;用它跑 create 拿 future,再 POST resolve
    with _client() as client:
        fut = client.portal.call(_setup)  # starlette TestClient 暴露 portal
        resp = client.post(
            "/api/permission/abc123",
            json={"decision": "allow", "scope": "once"},
        )
        assert resp.status_code == 200
        assert resp.json() == {"resolved": "abc123"}
        reply = client.portal.call(lambda: fut)
        assert fut.done()
        assert fut.result().decision == "allow"
        assert fut.result().scope == "once"


def test_resolve_unknown_request_id_404() -> None:
    with _client() as client:
        resp = client.post(
            "/api/permission/nonexistent",
            json={"decision": "deny", "scope": "once"},
        )
        assert resp.status_code == 404
