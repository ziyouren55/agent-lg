"""stderr 采集 + 按大小 rotate 的日志层。

每个 stdio server 一个 StderrCollector 实例。写入路径 <log_dir>/<name>.log,
超 max_bytes 触发 rotate: .log → .log.1 → .log.2 → ... → .log.<max_rotated>
最老的丢弃。

给 /mcp logs <name> 命令留 tail() API。
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from pathlib import Path
from typing import IO

_logger = logging.getLogger(__name__)


def _rotate(base_path: Path, max_rotated: int) -> None:
    """滚动 <base>.log:.log → .log.1 → .log.2 → ... → .log.<max_rotated>。

    最老的(.log.<max_rotated>)被丢弃。base_path 不存在 → no-op。
    """
    if not base_path.exists():
        return
    # 反向遍历: max_rotated -> max_rotated-1 -> ... -> 1
    for i in range(max_rotated, 0, -1):
        src = base_path.with_suffix(base_path.suffix + f".{i - 1}") if i > 1 \
            else base_path
        dst = base_path.with_suffix(base_path.suffix + f".{i}")
        if src.exists():
            if dst.exists():
                dst.unlink()
            src.rename(dst)


class StderrCollector:
    """后台读取 stderr stream,写文件 + rotate + 提供 tail。"""

    def __init__(
        self,
        server_name: str,
        log_dir: Path = Path("logs/mcp"),
        max_bytes: int = 10 * 1024 * 1024,
        max_rotated: int = 3,
    ) -> None:
        self._server = server_name
        self._log_dir = Path(log_dir)
        self._max_bytes = max_bytes
        self._max_rotated = max_rotated
        self._log_path = self._log_dir / f"{server_name}.log"
        self._task: asyncio.Task | None = None
        self._fh: IO | None = None
        self._current_size = 0

    def _open(self) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        if self._log_path.exists():
            self._current_size = self._log_path.stat().st_size
        else:
            self._current_size = 0
        self._fh = self._log_path.open("ab")

    def _maybe_rotate(self) -> None:
        if self._current_size < self._max_bytes:
            return
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        _rotate(self._log_path, self._max_rotated)
        self._open()

    async def attach(self, stream: asyncio.StreamReader) -> None:
        """启动后台采集 task。"""
        self._open()

        async def _pump() -> None:
            try:
                while True:
                    line = await stream.readline()
                    if not line:
                        break
                    if self._fh is None:
                        break
                    self._fh.write(line)
                    self._fh.flush()
                    self._current_size += len(line)
                    self._maybe_rotate()
            except Exception as exc:  # noqa: BLE001
                _logger.warning(
                    "mcp stderr collector %r crashed: %s", self._server, exc
                )

        self._task = asyncio.create_task(
            _pump(), name=f"mcp-stderr-{self._server}"
        )

    async def close(self) -> None:
        """cancel 后台 task,关闭文件。"""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def tail(self, lines: int = 200) -> str:
        """读当前 log 的最后 N 行。文件不存在 → 空串。

        用 deque(maxlen=lines) 边读边保留最后 N 行,不整个 slurp。
        """
        if not self._log_path.exists():
            return ""
        buf: deque[str] = deque(maxlen=lines)
        with self._log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                buf.append(ln)
        return "".join(buf)
