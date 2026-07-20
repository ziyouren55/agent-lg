"""web 后端共享状态容器（一版极薄；二版长成 SessionRuntime）。"""

from __future__ import annotations

from dataclasses import dataclass, field

from fastapi import Request
from langgraph.graph.state import CompiledStateGraph

from agent_lg.archive.store import SessionStore
from agent_lg.config.settings import Settings
from agent_lg.media.blob import BlobStore
from agent_lg.permissions.rules import Ruleset
from agent_lg.web.channel import EventChannel


@dataclass
class WebState:
    """挂在 FastAPI app.state.web 上的运行期状态。"""

    app: CompiledStateGraph
    blob_store: BlobStore
    session_store: SessionStore
    settings: Settings
    channels: dict[str, EventChannel] = field(default_factory=dict)
    tool_names: list[str] = field(default_factory=list)  # 可观测/测试用；routes 不依赖
    rulesets: dict[str, Ruleset] = field(default_factory=dict)


def get_web_state(request: Request) -> WebState:
    """FastAPI 依赖：从 app.state 取 WebState。"""
    return request.app.state.web  # type: ignore[no-any-return]
