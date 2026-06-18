"""LLMClient 抽象：把"通用消息载荷"翻成实际 chat model 调用。

Protocol + DefaultLLMClient 实现。三方法对应三个调用场景：
    call            ReAct 主路径（system + messages + 可选 tools → AIMessage）
    call_structured reflect 节点（schema 约束的结构化输出 + raw 兜底）
    summarize       compaction（system + messages + 末尾 user prompt → str）

DefaultLLMClient 内部统一做：
1. prepare_messages(messages, provider=...) 把 messages 修整成 provider 后端
   语义契约合法的形态（compat 层职责，PR1 已就位）
2. 按需 bind_tools / with_structured_output（chat model 的 LangChain 链式 API）
3. system 通过 SystemMessage 前置注入；call_structured 在 system 为空时跳过
   前置，保留 reflect 节点"无 system"的旧行为

调用方（graphs / compaction）只看 LLMClient Protocol，对 provider / wire 协议
无感。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Protocol, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from agent_lg.llm.compat import prepare_messages

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    """structured output 的标准返回。

    parsed 为 None 表示 LLM 未能产出合法结构（返回纯文本、字段缺失等）；
    raw 始终是底层 AIMessage，调用方需要时可读 token usage 等元数据；
    parsing_error 透传 LangChain include_raw 三件套里的解析错误，便于上游
    做更细粒度的兜底（reflect 节点要据此写 reasoning）。
    """
    parsed: T | None
    raw: AIMessage | None
    parsing_error: BaseException | None = None


@dataclass(frozen=True)
class SummaryResult:
    """compact LLM 调用结果。output_tokens=None 当 provider 不返 usage_metadata。"""

    text: str
    output_tokens: int | None


class LLMClient(Protocol):
    async def call(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        tools: list[BaseTool] = ...,
    ) -> AIMessage: ...

    async def call_structured(
        self,
        *,
        schema: type[T],
        system: str,
        messages: list[BaseMessage],
    ) -> StructuredResult[T]: ...

    async def summarize(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        trailing_user_prompt: str,
    ) -> SummaryResult: ...


class DefaultLLMClient:
    """LLMClient 默认实现。持有底层 BaseChatModel + provider 字符串。"""

    def __init__(
        self,
        chat: BaseChatModel,
        *,
        provider: str,
        on_call_snapshot: Callable[[list[BaseMessage]], None] | None = None,
        on_reply_snapshot: Callable[[AIMessage], None] | None = None,
    ) -> None:
        self._chat = chat
        self._provider = provider
        # 可选 sink:每次 call() 把真实发出的 full messages 列表回调给调用方。
        # REPL 注入此回调存快照,/context 直接读,不自己重建。
        self._on_call_snapshot = on_call_snapshot
        # 可选 sink:每次 call() 在 ainvoke 之后把 LLM 回复 AIMessage 回调给调用方。
        # 与 on_call_snapshot 配对使用 — 前者拍"即将发出",后者拍"刚收到的回复",
        # 拼起来就是一次完整来回。/context dump 把两份合并展示。
        self._on_reply_snapshot = on_reply_snapshot

    async def call(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        tools: list[BaseTool] = (),
    ) -> AIMessage:
        prepared = prepare_messages(messages, provider=self._provider)
        bound = self._chat.bind_tools(tools) if tools else self._chat
        full = [SystemMessage(content=system), *prepared]
        if self._on_call_snapshot is not None:
            self._on_call_snapshot(list(full))
        reply = await bound.ainvoke(full)
        if self._on_reply_snapshot is not None:
            self._on_reply_snapshot(reply)
        return reply

    async def call_structured(
        self,
        *,
        schema: type[T],
        system: str,
        messages: list[BaseMessage],
    ) -> StructuredResult[T]:
        prepared = prepare_messages(messages, provider=self._provider)
        runnable = (
            self._chat
            .with_structured_output(schema, method="function_calling", include_raw=True)
            .bind(stream=False)
        )
        full: list[BaseMessage] = (
            [SystemMessage(content=system), *prepared] if system else list(prepared)
        )
        result: Any = await runnable.ainvoke(full)
        if isinstance(result, dict):
            parsed = result.get("parsed")
            raw = result.get("raw")
            parsing_error = result.get("parsing_error")
            return StructuredResult(
                parsed=parsed if isinstance(parsed, schema) else None,
                raw=raw if isinstance(raw, AIMessage) else None,
                parsing_error=parsing_error if isinstance(parsing_error, BaseException) else None,
            )
        return StructuredResult(
            parsed=result if isinstance(result, schema) else None,
            raw=None,
            parsing_error=None,
        )

    async def summarize(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        trailing_user_prompt: str,
    ) -> SummaryResult:
        prepared = prepare_messages(messages, provider=self._provider)
        full = [
            SystemMessage(content=system),
            *prepared,
            HumanMessage(content=trailing_user_prompt),
        ]
        reply = await self._chat.ainvoke(full)
        text = (reply.content or "").strip()
        usage = getattr(reply, "usage_metadata", None) or {}
        output_tokens = usage.get("output_tokens")
        return SummaryResult(text=text, output_tokens=output_tokens)
