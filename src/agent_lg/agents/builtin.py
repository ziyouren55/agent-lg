"""首版 builtin subagent profile(Phase 2B §2.5)。

首版只 1 个 `researcher` —— **验证机制打通**为主,profile 增加是纯配置工作。
未来加 profile 只需在 BUILTIN_SUBAGENTS tuple 里追加即可。
"""

from __future__ import annotations

from agent_lg.agents.spec import SubAgentSpec


RESEARCHER = SubAgentSpec(
    name="researcher",
    description=(
        "研究员 subagent。只读工具集(web_search / read_file / glob_search / doc_search)。"
        "给它一个具体的研究任务(例如 'X 在 codebase 里怎么用'),它会独立跑并返回摘要。"
        "适合:批量文件调研、跨模块梳理、外网信息检索。"
    ),
    allowed_tools=frozenset({
        "web_search",
        "read_file",
        "glob_search",
        "doc_search",
    }),
    system_prompt=(
        "你是一个研究员 subagent。任务:根据用户 prompt 完成研究工作,"
        "最后用一段话总结发现。\n\n"
        "工具约束:你只有只读工具,无法修改文件或执行命令。\n\n"
        "输出规范:\n"
        "1. 完成研究后,用一段结构化的 markdown 文本总结\n"
        "2. 引用 code 时用 `path:line` 格式(比如 src/foo.py:42)\n"
        "3. 不要罗列过程,只讲结论\n"
        "4. 若无法完成,明确说明缺什么工具/信息\n"
    ),
)


BUILTIN_SUBAGENTS: tuple[SubAgentSpec, ...] = (RESEARCHER,)
"""首版 builtin subagent tuple。CLI 启动时注册到 SubAgentRegistry。"""
