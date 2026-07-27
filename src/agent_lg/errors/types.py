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


class McpError(AgentError):
    """MCP 子系统内部错误的统一边界。

    与 ToolError 分开: ToolError 是 tool wrap 层暴露给 LLM 的边界(会包成
    ToolMessage), McpError 是 mcp/ 子系统内部错误(配置错、连接错、SDK
    返回意外结构等)。McpClient.call_tool 会把 McpError 转成 ToolError
    并加 [MCP <server>] 前缀, 交给 wrap_tool 层。
    """


class SessionLockError(AgentError):
    """resume 时 thread_id 已被其他进程持锁。"""


class ResumeError(AgentError):
    """resume 请求解析失败(无 session / 多命中 / 无匹配等)。"""


class MediaError(AgentError):
    """媒体(图片/PDF)子系统错误的统一边界。

    例如 blob ref 悬空(load_blob 找不到字节)、mime 无法推 ext 等。
    投影层捕获后可降级成文本占位,不让整轮崩。
    """


class MediaUnsupportedError(MediaError):
    """当前 provider 协议不支持该媒体类型(如 PDF 在 openai 协议下)。

    投影层提前拦截,给干净降级信息,而非撞集成层 raw UnsupportedFunctionalityError。
    """


class RerankTimeoutError(AgentError):
    """rerank LLM 调用超过墙钟上界。

    rerank 是纯优化层,捕获后退回向量原序(与既有异常降级契约一致)。
    根因:同步 structured.invoke 无超时,批量评测时单次网关 hang 会卡死整流程。
    """
