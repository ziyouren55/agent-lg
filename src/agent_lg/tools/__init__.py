"""tools 子包：内置工具集合。

BUILTIN_TOOLS 是给 ReAct 图的默认工具表。新增工具时在这里加入。
"""

from agent_lg.tools.filesystem import read_file

BUILTIN_TOOLS = [read_file]

__all__ = ["BUILTIN_TOOLS", "read_file"]
