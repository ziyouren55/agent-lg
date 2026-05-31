"""InputSource Protocol：抽象 REPL 的输入源与取消事件源。

设计目标：把"从哪里读用户输入"和"取消信号怎么来"从 REPL 主循环里解耦，
为未来 Web/TUI 前端铺路（Web 没 SIGINT、没 stdin、没 prompt_toolkit）。

抽象深度：级别 2 —— read_line + cancel_event。不抽 banner/slash/shutdown
（YAGNI，Web 形态未明）。
"""

from __future__ import annotations

import asyncio
from typing import Protocol, runtime_checkable


@runtime_checkable
class InputSource(Protocol):
    """REPL 输入源接口。CLI/Web/TUI 各自实现。"""

    async def read_line(self) -> str:
        """读一行用户输入。

        Raises:
            EOFError: 输入流结束（CLI: Ctrl+D；Web: 连接关闭）。
            KeyboardInterrupt: 用户在空闲提示符按取消（CLI: 空闲 SIGINT；
                Web: 客户端发取消消息且当前无任务）。
        """
        ...

    @property
    def cancel_event(self) -> asyncio.Event:
        """任务执行期取消信号源。

        语义：
        - 由前端在"用户希望取消当前任务"时 set
        - 由 REPL 主循环 await，触发后调 _request_cancel
        - REPL 主循环负责在每轮开始前 clear()——前端实现不该自己 clear
        """
        ...

    async def close(self) -> None:
        """REPL 退出时调，做资源清理（CLI: 还原 sigint guard）。"""
        ...
