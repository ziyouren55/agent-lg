"""tests/unit/graphs 共享 fixtures。

放这一层是因为 reflection/ 子目录和 test_react.py 都要用同款 LLM stub：
ReAct 集成测试和 reflect 节点单测都需要一个能同时回 chat messages
和 structured ReflectionVerdict 的 fake。两边各写一份会漂移。
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.runnables import Runnable


class FakeChatModelWithTools(FakeMessagesListChatModel):
    """FakeMessagesListChatModel 默认不实现 bind_tools。

    ReAct 工厂内部要 chat.bind_tools(tools)，所以测试 fake 必须覆写
    bind_tools 为 no-op：fake 本来就脚本化回放消息，绑不绑工具不影响输出。
    """

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FakeChatModelWithTools":  # noqa: ARG002
        return self


class FakeWithStructured(FakeChatModelWithTools):
    """覆写 with_structured_output 让 reflect 节点也能跑。

    构造时传 structured_responses 列表，每次 ainvoke 弹一条；
    list 共享 mutation——测试如果意外多调用一次，IndexError 会立即暴露。

    适配 include_raw=True：reflect 节点用 include_raw 拿 raw/parsed/parsing_error
    三件套兜底解析错误。fake 行为：
    - 列表里弹出的元素若已是 dict，原样返回（测试可以模拟 parsing_error 场景）
    - 否则当作 ReflectionVerdict 实例，自动包成 {"raw": None, "parsed": v,
      "parsing_error": None}——让现有"正常路径"测试不用改
    """

    def __init__(
        self,
        *args: Any,
        structured_responses: list | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_structured_responses", list(structured_responses or []))

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:  # noqa: ARG002
        responses = self._structured_responses
        owner = self
        include_raw = kwargs.get("include_raw", False)

        def _wrap(value: Any) -> Any:
            if not include_raw:
                return value
            if isinstance(value, dict):
                return value  # 测试已显式传完整三件套
            return {"raw": None, "parsed": value, "parsing_error": None}

        class _Stub(Runnable):
            async def ainvoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                object.__setattr__(owner, "last_structured_input", input)
                return _wrap(responses.pop(0))

            def invoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                object.__setattr__(owner, "last_structured_input", input)
                return _wrap(responses.pop(0))

        return _Stub()
