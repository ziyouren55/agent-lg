"""POST /api/upload：校验 mime 白名单 + 大小上限。

参考 test_sessions.py / test_static_mount.py 的 create_app + TestClient 模式。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from agent_lg.cli.attachments import MAX_IMAGE_BYTES
from agent_lg.web.app import create_app


def _settings(tmp_path):
    from agent_lg.config.settings import Settings

    return Settings(
        _env_file=None,
        LLM_API_KEY="k",
        LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
        AGENT_LG_ARCHIVE_ENABLED=True,
        AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=False,
    )


def test_upload_accepts_small_image(tmp_path) -> None:
    """小 PNG 上传成功：返 200，ref 以 'blob:' 开头，mime 正确。"""
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64  # 最小合法尺寸的 fake PNG 字节
    with TestClient(app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("x.png", data, "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ref"].startswith("blob:")
    assert body["mime"] == "image/png"
    assert body["filename"] == "x.png"


def test_upload_rejects_oversize(tmp_path) -> None:
    """超过 10MB 的 image/png 被拒，返 400。"""
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    oversize = b"\x00" * (MAX_IMAGE_BYTES + 1)
    with TestClient(app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("big.png", oversize, "image/png")},
        )
    assert resp.status_code == 400


def test_upload_rejects_unsupported_type(tmp_path) -> None:
    """video/mp4 不在白名单，返 400。"""
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("clip.mp4", b"\x00" * 128, "video/mp4")},
        )
    assert resp.status_code == 400
