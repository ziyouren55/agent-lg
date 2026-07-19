"""tools 子包：内置工具集合。

BUILTIN_TOOLS 是给 ReAct 图的默认工具表。新增工具时在这里加入。
"""

from agent_lg.tools.edit import edit_file, multi_edit
from agent_lg.tools.filesystem import glob_search, ls, read_file, write_file
from agent_lg.tools.grep import grep_search
from agent_lg.tools.shell import run_shell
from agent_lg.tools.task_write import task_write
from agent_lg.tools.web_search import web_search

BUILTIN_TOOLS = [
    read_file,
    write_file,
    edit_file,
    multi_edit,
    glob_search,
    grep_search,
    ls,
    run_shell,
    web_search,
    task_write,
]

__all__ = [
    "BUILTIN_TOOLS",
    "edit_file",
    "glob_search",
    "grep_search",
    "ls",
    "multi_edit",
    "read_file",
    "run_shell",
    "task_write",
    "web_search",
    "write_file",
]
