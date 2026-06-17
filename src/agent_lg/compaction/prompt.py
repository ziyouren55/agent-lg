"""摘要 system prompt 模板(中文)。

单模板 + 条件渲染:
- old_summary=None  → 首次压缩,老摘要段为空,行为等同原模板
- old_summary="..." → mode B 递归摘要,注入老摘要原文 + 重写授权
"""
from __future__ import annotations

_OLD_SUMMARY_SECTION = """\
**特殊上下文**:这次压缩接续之前的一次压缩。下面是上次的摘要原文,
随后给出从上次压缩之后的新对话内容。请基于"老摘要 + 新对话"
**重新组织出新的统一摘要** —— 不要简单复制老摘要,可以删除不再相关的旧细节
(越老压得越狠),但必须保留早期的关键决策与未完成 task。

老摘要原文(上次压缩产物,可重写):
\"\"\"
{old_summary}
\"\"\"

"""

_TEMPLATE = """你是一个对话摘要器,把下面这段历史压缩成结构化摘要,留给后续推理使用。

{old_summary_section}**硬性要求**:
- 严格按照下面 7 个一级标题输出,不增不减、不改顺序
- 字数尽量控制在 {max_chars} 字以内(软上限,超出可,但请精简)
- **必须保留**:正在追踪的 bug、未完成的 task、用户反复强调的偏好;不能只总结"做了什么"
- 用户消息的原文片段、文件路径、命令行命令都尽量逐字保留
- 不要做评价、不要加注释、不要加"以上是摘要"之类的元话语

输出模板:

## 目标
(用户当前要达成的事,一句话)

## 约束
(必须遵守的规则、用户立的偏好、不能动的代码区域)

## 已完成进度
(按时间顺序列要点,每条 1-2 句)

## 关键决策
(做过的设计选择 + 为什么;未来重做时不能丢的理由)

## 下一步
(接下来要做什么;如有 task 队列或未完成 todo,列出来)

## 关键上下文(必须保留)
(正在追踪的 bug、未解决的问题、用户反复说过的偏好——这一节宁多勿少)

## 涉及文件
(路径列表,每条一行;如 read/write 过的文件)
"""


def build_summary_system_prompt(*, max_chars: int, old_summary: str | None) -> str:
    """渲染摘要 system prompt。

    old_summary=None → 首次压缩,老摘要段为空字符串。
    old_summary="..." → mode B,注入老摘要原文 + 重写授权。

    old_summary 用 str.replace 注入而非 .format(),防止其中的 {} 被解析为 format 指令。
    """
    if old_summary:
        section = _OLD_SUMMARY_SECTION.replace("{old_summary}", old_summary)
        # 把 section 中来自 old_summary 的 {} 转义,避免 _TEMPLATE.format() 报错
        safe_section = section.replace("{", "{{").replace("}", "}}")
    else:
        safe_section = ""
    return _TEMPLATE.format(old_summary_section=safe_section, max_chars=max_chars)
