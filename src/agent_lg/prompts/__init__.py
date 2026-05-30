"""prompts 子包：各推理模式的默认 system prompt。

新增模式时在这里 re-export。
"""

from agent_lg.prompts.react import DEFAULT_REACT_SYSTEM_PROMPT

__all__ = ["DEFAULT_REACT_SYSTEM_PROMPT"]
