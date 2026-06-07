"""工具来源管理：ToolSource Protocol + ToolRegistry + BuiltinSource。

设计见 mydocs/specs/2026-06-05-tool-registry-and-wrap-design.md。

ToolSource 是工具来源的抽象——load() async,给 MCP/RAG 这类需要 IO 发现工具的
来源留口。ToolRegistry 是容器,每次 CLI 启动构造一个新实例(不单例)。

失败语义:单个 source.load() 抛异常 → log warning 跳过,其他 source 正常返回。
内置工具永远能用是首要保证(agent 部分能用 > 启动崩)。
"""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.tools import BaseTool

_logger = logging.getLogger(__name__)


class ToolSource(Protocol):
    """工具来源的抽象。

    name 给日志和 banner 用("Loaded N tools from source 'X'")。
    load() 是 async,因为 MCP / RAG 这类需要 IO 发现工具;BuiltinSource 内部
    是同步 list,也包成 async 接口对齐。
    """

    name: str

    async def load(self) -> list[BaseTool]: ...


class ToolRegistry:
    """工具来源的容器。

    register() 加来源,list_tools() 调所有来源 load() 后聚合。
    每次 CLI 启动构造新实例(不单例),配合"工具集合可能要按 workspace 切"的扩展点。

    - 失败兜底:单个 source 失败 → warning + 跳过,**不影响其他 source**
    - 顺序:返回顺序 = 注册顺序
    - 不去重:同名工具来自多个 source 是 source 设计错误,不在 registry 兜底范围
    """

    def __init__(self) -> None:
        self._sources: list[ToolSource] = []

    def register(self, source: ToolSource) -> None:
        self._sources.append(source)

    def __len__(self) -> int:
        """source 数量。给 CLI banner 用,避免戳 _sources 私有属性。"""
        return len(self._sources)

    async def list_tools(self) -> list[BaseTool]:
        out: list[BaseTool] = []
        for src in self._sources:
            try:
                tools = await src.load()
            except Exception as exc:  # noqa: BLE001
                _logger.warning(
                    "tool source %r failed to load, skipped: %s",
                    src.name,
                    exc,
                )
                continue
            out.extend(tools)
        return out


class BuiltinSource:
    """内置工具来源。包 agent_lg.tools.BUILTIN_TOOLS 这个静态 list。"""

    name = "builtin"

    async def load(self) -> list[BaseTool]:
        from agent_lg.tools import BUILTIN_TOOLS

        return list(BUILTIN_TOOLS)


class RagSource:
    """RAG 工具来源。按需加载:索引存在 + 凭证齐才返回 [doc_search]。

    探测三件事:
    1. RAG_CHROMA_PATH(默认 .chroma)目录存在(已 build 过)
    2. RAG_EMBEDDING_API_KEY 环境变量存在(凭证)
    3. RagSettings() 能成功实例化(必填字段都有,不抛 ValidationError)

    任一不满足 → 返回 [],工具列表里不会出现 doc_search。
    LLM 不会调到一个会报错的工具,降低用户启动期心智成本。
    """

    name = "rag"

    async def load(self) -> list[BaseTool]:
        if not self._enabled():
            return []
        # 延迟 import:避免没装 langchain-chroma 时启动报错
        from agent_lg.tools.doc_search import doc_search

        return [doc_search]

    @staticmethod
    def _enabled() -> bool:
        import os
        from pathlib import Path

        chroma_path = Path(os.environ.get("RAG_CHROMA_PATH", ".chroma"))
        if not chroma_path.exists():
            return False
        if not os.environ.get("RAG_EMBEDDING_API_KEY"):
            return False
        try:
            from agent_lg.rag.settings import RagSettings

            RagSettings()  # ValidationError → 凭证不齐
        except Exception:  # noqa: BLE001
            return False
        return True
