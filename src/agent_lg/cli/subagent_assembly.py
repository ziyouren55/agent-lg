"""Backward-compatibility shim — subagent 装配已迁移到 runtime/ 层。

此文件保留供存量 import 路径平滑过渡；新代码应直接导入：
    from agent_lg.runtime.subagent_assembly import assemble_subagent_tool
"""
from agent_lg.runtime.subagent_assembly import assemble_subagent_tool  # noqa: F401

__all__ = ["assemble_subagent_tool"]
