"""测试用 SpyLLMClient — 记录 summarize 所有调用参数,不调真实 LLM。"""

from __future__ import annotations

from dataclasses import dataclass, field
from langchain_core.messages import BaseMessage

from agent_lg.llm.client import SummaryResult


@dataclass
class SummarizeCall:
    system: str
    messages: list[BaseMessage]
    trailing_user_prompt: str


@dataclass
class SpyLLMClient:
    """记录 summarize 调用;call / call_structured 不实现(不会被调到)。"""

    summary_text: str = "fake summary"
    output_tokens: int | None = 42
    calls: list[SummarizeCall] = field(default_factory=list)
    raise_exc: BaseException | None = None

    async def summarize(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        trailing_user_prompt: str,
    ) -> SummaryResult:
        self.calls.append(SummarizeCall(system, list(messages), trailing_user_prompt))
        if self.raise_exc is not None:
            raise self.raise_exc
        return SummaryResult(text=self.summary_text, output_tokens=self.output_tokens)

    @property
    def last_call(self) -> SummarizeCall:
        assert self.calls, "SpyLLMClient: no calls recorded yet"
        return self.calls[-1]

    @property
    def call_count(self) -> int:
        return len(self.calls)
