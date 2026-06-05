"""LLM HTTP transport：可选地把发往 LLM 的真实 wire payload 落盘。

通过 httpx event_hook 注入，不再 monkey-patch 全局 httpx.AsyncClient。
factory.create_chat_model 据 settings.llm_http_capture_enabled 决定是否
把 make_http_client 的产物作为 ChatXxx 的 http_async_client 传入。

输出文件：<capture_dir>/<YYYYMMDD-HHMMSS-mmm>.json，单条记录形如
{"url": ..., "body": {...}}。仅捕获 POST + 非空 body，避免日志风暴。
超过 _MAX_FILES 时按文件名（时间戳）字典序删最旧。

模块级配置先放头部,后续若要扩展(turn-by-turn 标签、压缩等)再抽到 settings。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import httpx

# 滚动保留上限。够看几轮对话就行,留太多会把磁盘吃满。
_MAX_FILES = 30

_logger = logging.getLogger(__name__)


def _prune_old_files(capture_dir: Path, keep: int) -> None:
    files = sorted(capture_dir.glob("*.json"))
    excess = len(files) - keep
    if excess <= 0:
        return
    for old in files[:excess]:
        try:
            old.unlink()
        except Exception as exc:  # noqa: BLE001
            _logger.warning("http capture prune failed: %s", exc)


def _make_request_hook(capture_dir: Path):
    capture_dir.mkdir(parents=True, exist_ok=True)

    async def _hook(request: httpx.Request) -> None:
        if request.method != "POST" or not request.content:
            return
        try:
            body = json.loads(request.content)
        except Exception:
            return
        try:
            ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            out = capture_dir / f"{ts}.json"
            out.write_text(
                json.dumps(
                    {"url": str(request.url), "body": body},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            _prune_old_files(capture_dir, _MAX_FILES)
        except Exception as exc:  # noqa: BLE001
            _logger.warning("http capture write failed: %s", exc)

    return _hook


def make_http_client(*, capture_dir: Path | None) -> httpx.AsyncClient:
    """构造给 ChatXxx 用的 AsyncClient；capture_dir 非 None 时挂请求 hook。"""
    event_hooks: dict[str, list] = {}
    if capture_dir is not None:
        event_hooks["request"] = [_make_request_hook(capture_dir)]
    return httpx.AsyncClient(event_hooks=event_hooks) if event_hooks else httpx.AsyncClient()
