"""项目统一异常类型。所有自定义异常继承 AgentError。"""

from __future__ import annotations


class AgentError(Exception):
    """所有 agent_lg 异常的基类。捕获边界一律用这个。"""


class ConfigError(AgentError):
    """配置缺失或非法。env 缺 key、base_url 不是 URL 等。"""


class ToolError(AgentError):
    """工具执行失败的统一边界。

    所有内置工具抛错时统一抛 ToolError。LangGraph 的 ToolNode
    会捕获并包成 ToolMessage 喂回 LLM，所以这是"礼貌防呆"层。
    """


class CompactionError(AgentError):
    """compact 流程内部失败的统一边界。

    例如 LLM 返回空 summary、压缩输出无法落盘等结构性错误。
    LLM 自身的网络/服务异常由 LLMClient 层抛出, 不归这里。
    """
