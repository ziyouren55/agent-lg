"""渲染层：消费 LangGraph astream_events v2 的事件，按 step 分组打印去框块。

task_write 工具结果走 rich.live.Live 原地刷新（同 turn 多次调用复用同一面板）；
finalize 时 stop Live，留下最终态在屏幕上（transient=False，与之前的 ANSI
折叠"消失"行为不同）。

answer 用 rich.markdown.Markdown 渲染，自动出代码块语法高亮。
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import AsyncIterator, Callable, Protocol

_logger = logging.getLogger(__name__)

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console, ConsoleRenderable, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape as markup_escape
from rich.padding import Padding
from rich.text import Text

_TASK_WRITE_TOOL_NAME = "task_write"
_SEPARATOR = "─" * 60
_TOOL_RESULT_MAX_LINES = 15

# 流式 answer 的"块切分"(复刻 CC 的 <Static> 块 commit 语义):把已累积正文切成
# "可 commit 的完整前缀块" + "保留在活动区的未定稿尾部块"。已 commit 的块 print 进
# scrollback 永久留存、不再重绘;活动区只重绘尾部块(永远 < 一屏,故不撞 Live 超屏擦除墙)。
_FENCE_RE = re.compile(r"(?m)^\s*```")


def _split_committable(buf: str) -> tuple[str, str]:
    """把流式正文 buf 切成 (可 commit 的完整前缀, 保留活动区的尾部)。

    规则(不全解析 markdown,只靠围栏奇偶 + 空行):
    - 未闭合代码围栏(``` 出现奇数次):从最后一个开围栏起全部保留活动区
      (代码块必须闭合后才作为完整块 commit,否则高亮不完整);之前的可 commit。
    - 无未闭合围栏(``` 偶数次):按最后一个空行(\\n\\n)切——之前的完整块 commit,
      最后一段(正在写的块)保留活动区。无空行则整个 buf 都是"正在写的块",不 commit。
    """
    fences = [m.start() for m in _FENCE_RE.finditer(buf)]
    if len(fences) % 2 == 1:
        # 有未闭合围栏:从最后一个开围栏(行首)起保留
        cut = fences[-1]
        return buf[:cut], buf[cut:]
    idx = buf.rfind("\n\n")
    if idx == -1:
        return "", buf
    return buf[: idx + 2], buf[idx + 2 :]


def _extract_text(content: object) -> str:
    """归一 LangChain message content: str | list[block dict] → 纯文本。

    Anthropic / extended-thinking 等路径下 AIMessage.content 不是 str
    而是 blocks list, 形如:
      [{"type": "text", "text": "...", "index": 0},
       {"type": "thinking", "thinking": "..."},
       {"type": "tool_use", "id": "...", "name": "...", "input": {...}}]

    Render 层若直接 str(content) 会把整个 list repr 化, Markdown 拿到
    dict 字面量当然渲染不出表格 / 代码块。这里只抽取 type=='text' 的
    文本块拼回, thinking / tool_use 等非展示块统一跳过。
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)  # 兜底,理论不应到达
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        # 其他 type (thinking / tool_use / image / ...) 不进 answer panel
    return "".join(parts)


def _labeled_block(
    label: str,
    body: "ConsoleRenderable | str | None" = None,
    *,
    label_style: str = "dim",
    indent: int = 2,
) -> list[ConsoleRenderable]:
    """去框呈现：一行带样式的 label 前缀 + 可选缩进 body。

    替代 Panel 四边框——只产出自然折行的文本 + 缩进，无固定宽度装饰线，
    终端 resize 时天然正确折行，不会像 Panel 矩形那样"稀碎"。
    body=None 时只返回标签行。
    """
    head = Text.from_markup(f"[{label_style}]{label}[/{label_style}]")
    if body is None:
        return [head]
    return [head, Padding(body, (0, 0, 0, indent))]


# 用户消息回显整行底色（翻历史时快速定位自己发的消息）。
# 深灰底色块撑满整行，与 agent 输出（无底色）视觉区分。web 前端可复用此语义。
_USER_MSG_STYLE = "bold on grey23"


def render_user_message(text: str, n_attachments: int = 0) -> "ConsoleRenderable":
    """把用户输入渲成整行底色色块（`你 › <内容>`），供 REPL 回显。

    text: parse_attachments 后剥掉附件 token 的纯文本。
    n_attachments: 附件数量，>0 时在行尾加提示。

    返回 Padding 包裹的 Text：Padding 的 style 会把底色撑满到整行宽度
    （右侧补足空格底色），而裸 Text 的背景只覆盖到文字末尾。
    """
    line = f"你 › {text}"
    if n_attachments > 0:
        line += f"  [+{n_attachments} 附件]"
    body = Text(line)
    # 左右各留 1 空格内边距；style 施加在 Padding 上 → 背景撑满整行。
    return Padding(body, (0, 1), style=_USER_MSG_STYLE)


def render_error(title: str, message: str) -> list["ConsoleRenderable"]:
    """错误提示去框呈现（红色标签 + 缩进内容），替代原 red Panel。

    供 REPL 的附件错误 / AgentError / 意外错误回显复用。与 render.py 其余
    去框呈现一致——无框线，resize 免疫。
    """
    return _labeled_block(title, message, label_style="bold red")





def _render_read_file(args: dict) -> str:
    """read_file 工具调用单行摘要：仅显示 path。"""
    return str(args.get("path", "?"))


def _render_write_file(args: dict) -> str:
    """write_file 工具调用单行摘要：path + content 字数。"""
    path = args.get("path", "?")
    content = args.get("content", "")
    return f"{path} ({len(content)} 字)"


def _render_run_shell(args: dict) -> str:
    """run_shell 工具调用单行摘要：command 截断到 60 字。"""
    cmd = str(args.get("command", ""))
    return cmd if len(cmd) <= 60 else cmd[:57] + "..."


def _render_web_search(args: dict) -> str:
    """web_search 工具调用单行摘要：仅显示 query。"""
    return str(args.get("query", "?"))


def _render_glob_search(args: dict) -> str:
    """glob_search 工具调用单行摘要：pattern (+ 可选 root)。"""
    pattern = args.get("pattern", "?")
    root = args.get("root", "")
    return f"{pattern}" + (f" @ {root}" if root else "")


def _render_task_write(args: dict) -> str:
    """task_write 工具调用单行摘要：tasks 项数。"""
    tasks = args.get("tasks", [])
    return f"{len(tasks)} 项"


_TOOL_CALL_RENDERERS: dict[str, Callable[[dict], str]] = {
    "read_file": _render_read_file,
    "write_file": _render_write_file,
    "run_shell": _render_run_shell,
    "web_search": _render_web_search,
    "glob_search": _render_glob_search,
    "task_write": _render_task_write,
}


def _fallback_summary(args: dict) -> str:
    """未知工具：取 args 第一个键值对，截断到 60 字。"""
    if not args:
        return "(无参数)"
    try:
        k, v = next(iter(args.items()))
    except (TypeError, AttributeError):
        return "(无参数)"
    s = f"{k}={v}"
    return s if len(s) <= 60 else s[:57] + "..."


def _render_mcp_generic(name: str, args: dict) -> str:
    """MCP tool 通用摘要。name 是原始工具名(不含前缀),args 是入参 dict。

    - 取 args 第一个 str/int/path-like 值作为 preview
    - 值超过 60 字截断
    - 空 args → 只显示 tool 名
    """
    if not args:
        return name
    try:
        first_key, first_val = next(iter(args.items()))
    except (TypeError, AttributeError, StopIteration):
        return name
    # 只取标量作 preview;嵌套 dict/list 用 <...> 占位
    if isinstance(first_val, (str, int, float, bool)):
        v_str = str(first_val)
    else:
        v_str = f"<{type(first_val).__name__}>"
    if len(v_str) > 60:
        v_str = v_str[:57] + "..."
    return f"{name}({first_key}={v_str})"


def _format_tool_call_summary(name: str, args: dict) -> str:
    """按工具名查表渲染单行摘要；未知工具或渲染器异常走 fallback。

    分派规则:
    1. mcp__<server>__<tool>  → "<server>: <mcp_generic_summary>"
    2. 表里有 → 查表
    3. 都不匹配 → _fallback_summary

    红线：表落在入口层（render.py），不污染 tools/。键是工具名字符串。
    未知工具不报错（fallback），加新工具不写表也能用。
    """
    # (a) MCP 前缀分派 —— 覆盖所有 mcp__ 工具,不硬编具体 server
    if name.startswith("mcp__"):
        parts = name.split("__", 2)
        if len(parts) >= 3:
            server_name = parts[1]
            original_tool = parts[2]
            try:
                inner = _render_mcp_generic(original_tool, args if isinstance(args, dict) else {})
            except Exception:  # noqa: BLE001
                inner = original_tool
            return f"{server_name}: {inner}"
        # 前缀异常(不应发生,Plan A adapter 保证) → fallback
        return _fallback_summary(args if isinstance(args, dict) else {})

    # (b) 现有表分派 (Plan A 之前的逻辑)
    fn = _TOOL_CALL_RENDERERS.get(name)
    if fn is not None:
        try:
            return fn(args)
        except (KeyError, TypeError, AttributeError):
            return _fallback_summary(args if isinstance(args, dict) else {})
    return _fallback_summary(args if isinstance(args, dict) else {})


class Renderer(Protocol):
    async def render(self, events: AsyncIterator[dict]) -> None:
        """消费 astream_events v2 的事件流，按需打印到 console。"""
        ...

    async def finalize(self) -> None:
        """一轮（oneshot 单次 / REPL 一轮）结束时调，做视觉收束。"""
        ...


RendererFactory = Callable[[], Renderer]


class PanelRenderer:
    """把 ReAct 一轮的事件拆成 thinking / tool_call / tool_result / answer 四种 Panel。

    task_write 工具的 ToolMessage 走青色 `📋 任务清单` 特殊面板，并通过
    `rich.live.Live` 在同一 turn 内原地刷新（多次 task_write 复用同一面板，
    不会刷屏）。`finalize()` 时 stop Live 并打分隔线，最终态保留在屏幕上。

    step 计数器累在实例上，跨 turn 单调递增；REPL 切 thread_id 时由 REPL
    通过 renderer_factory() 换实例自然归零。
    """

    THINKING_BORDER = "dim"
    TOOL_CALL_BORDER = "blue"
    TOOL_RESULT_BORDER = "yellow"
    ANSWER_BORDER = "green"
    TASK_WRITE_BORDER = "cyan"

    # 折叠阈值：thinking content 超过这个字数时即使非 debug 也展开成 Panel。
    # 兜住模型偶尔不听 prompt、把代码块/长答案塞进工具循环 content 的场景，
    # 避免用户在非 debug 模式下完全看不到内容。
    THINKING_FOLD_MAX_CHARS = 300

    def __init__(self, console: Console, debug: bool = False, cancel_event: asyncio.Event | None = None) -> None:
        self.console = console
        self.debug = debug
        self.step = 0
        self._cancel_event = cancel_event
        # 本轮持有的 task_write Live 句柄；finalize 后清成 None
        self._task_live: Live | None = None
        # answer 流式：真·CC "块 commit + 短活动尾部"模型(v2)。
        # _answer_buf 累积全文;已定稿的完整块逐块 console.print 进 scrollback(永久,
        # 不再重绘),_committed_len 记已 commit 的字符数;活动区 Live 只重绘未 commit
        # 的尾部 buf[_committed_len:](永远 < 一屏,故不撞 Live 超屏擦除墙 → 不翻倍不闪)。
        # 落定把尾部也 commit,不再 print 完整定稿(那是 v1 翻倍根源)。
        self._answer_live: Live | None = None
        self._answer_buf: str = ""
        self._committed_len: int = 0
        self._saw_answer_delta: bool = False
        self._answer_step: int = 0

    async def render(self, events: AsyncIterator[dict]) -> None:
        try:
            async for event in events:
                for renderable in self._dispatch(event):
                    self._emit(event, renderable)
                # permission_asked 事件：渲染面板后异步读键盘等应答。
                # _dispatch 已产出 Panel（同步），这里在同一事件的迭代位置 await
                # prompt_and_resolve，此时工具执行挂起在 Future 上，render 循环空闲可读键盘。
                if (
                    event.get("event") == "on_custom_event"
                    and event.get("name") == "permission_asked"
                ):
                    from agent_lg.cli.permission_prompt import prompt_and_resolve
                    from agent_lg.permissions.models import ApprovalReply, ApprovalRequest
                    from agent_lg.permissions.pending import get_pending
                    data = event.get("data") or {}
                    try:
                        req = ApprovalRequest(**data)
                    except Exception:  # noqa: BLE001
                        # 字段缺失 → fail-safe deny，防止 future 永久悬挂
                        rid = data.get("request_id")
                        if rid:
                            get_pending().resolve(rid, ApprovalReply(decision="deny"))
                        _logger.warning("permission_asked 事件字段缺失,fail-safe deny: %s", data)
                    else:
                        await prompt_and_resolve(req, cancel_event=self._cancel_event)
        except BaseException:
            # 异常路径兜底：reflection 节点崩等情况会让 finalize() 不被调用，
            # Live 泄漏会让下一轮终端状态错乱。正常路径不动 _task_live，
            # 留给 finalize() 收尾（这样 REPL 还能在 finalize 前 update Live）。
            if self._task_live is not None:
                try:
                    self._task_live.stop()
                except Exception:
                    pass
                self._task_live = None
            # 活动区正文：异常时 stop 活动区 Live,清状态。已 commit 的完整块天然
            # 留在 scrollback(不受影响);未 commit 尾部**丢弃**——异常时尾部可能半截,
            # 不当有效正文 commit。
            if self._answer_live is not None:
                try:
                    self._answer_live.stop()
                except Exception:
                    pass
            self._reset_answer_state()
            raise

    async def finalize(self) -> None:
        """一轮结束的视觉收束：stop task Live,收尾未完的流式正文,打分隔线。"""
        if self._task_live is not None:
            self._task_live.stop()
            self._task_live = None
        if self._answer_live is not None:
            # end 事件没来就 finalize(回合正常收束)：未 commit 尾部是有效正文,
            # commit 进 scrollback,再 stop 活动区。stop 包 try/except:finalize 在
            # REPL finally 里跑,stop 若抛不该掩盖原 turn 异常。
            try:
                self._commit_answer_tail()
            except Exception:
                _logger.warning("finalize commit answer tail failed", exc_info=True)
            try:
                self._answer_live.stop()
            except Exception:
                pass
            self._reset_answer_state()
        self.console.print(_SEPARATOR, style="dim")

    def _emit(self, event: dict, renderable: ConsoleRenderable) -> None:
        """task_write panel → Live update / start；其他 → console.print。"""
        if self._is_task_write_panel(event, renderable):
            # 互斥：起 task_write Live 前先收尾活动区(单 Live 不变式)。answer 让位给
            # task 面板,但已写的是有效正文——commit 未 commit 尾部进 scrollback,再 stop。
            if self._answer_live is not None:
                self._commit_answer_tail()
                self._answer_live.stop()
                self._reset_answer_state()
            if self._task_live is None:
                self._task_live = Live(
                    renderable,
                    console=self.console,
                    transient=False,
                    auto_refresh=False,
                )
                self._task_live.start()
            else:
                self._task_live.update(renderable, refresh=True)
            return
        self.console.print(renderable)

    def _stop_task_live(self) -> None:
        """同一时刻至多一个 Live：起流式正文前先 stop task_write Live。"""
        if self._task_live is not None:
            self._task_live.stop()
            self._task_live = None

    def _commit_answer_prefix(self) -> None:
        """把 buf 未 commit 尾部里"可 commit 的完整块前缀"print 进 scrollback。

        _split_committable 在未 commit 尾部 buf[_committed_len:] 上算前缀;非空则
        console.print(Markdown(前缀))(永久留 scrollback、高亮、不再重绘),推进
        _committed_len。活动区随后只重绘剩下的未 commit 尾部。
        """
        pending = self._answer_buf[self._committed_len :]
        commit, _tail = _split_committable(pending)
        if not commit:
            return
        # 去掉两端多余空行,让 scrollback 里块间距自然(块本身可能以 \n\n 结尾)
        block = commit.strip("\n")
        if block:
            self.console.print(Markdown(block))
        self._committed_len += len(commit)

    def _flush_overflow_lines(self) -> None:
        """未 commit 尾部仍超屏时,强制把顶部完整行 push 进 scrollback(不靠块边界)。

        块 commit 只在块边界发生;但一个未闭合的长块(如正在写、还没闭合的代码块)
        在闭合前没有边界可 commit,尾部会一直涨到超屏 → 撞 rich Live 超屏擦除墙
        (crop 增量重绘光标越界 → 闪、不下滚、超屏部分看不到)。

        兜底:尾部渲染行数超 (屏高-余量) 时,按 \\n 保留最后 keep 行,之前的整行
        强制 commit 进 scrollback(console.print 纯文本行,永久)。活动区因此永远
        < 一屏 → crop 不越界 → 不闪。视觉即 CC 的"滚出屏幕即定稿、屏内尾部在写"。
        滚出行按当前累积文本渲染(未闭合块的行,逐行代码高亮基本无差)。
        """
        height = self.console.size.height
        # 留 4 行余量:markdown 代码块渲染会加围栏边框行,比纯行数多几行;留够避免
        # 折行/边框把活动区推到贴屏(贴屏 → crop 越界 → 闪)。
        keep = max(1, height - 4)
        pending = self._answer_buf[self._committed_len :]
        lines = pending.split("\n")
        # 只在"行数就超"时才动(渲染折行可能更多,但按行数是保守且稳定的上界判断)
        if len(lines) <= keep:
            return
        n_flush = len(lines) - keep
        flush_lines = lines[:n_flush]
        # 强制 flush 的整行 print 进 scrollback(纯文本,忠实原字符;含 +1 换行)
        flush_text = "\n".join(flush_lines)
        self.console.print(Text(flush_text))
        self._committed_len += len(flush_text) + 1  # +1 = flush 段与保留段之间的 \n

    def _commit_answer_tail(self) -> None:
        """把剩余未 commit 尾部(正在写的最后一块)也 commit 进 scrollback。

        落定 / finalize / task_write 让位时调:此时尾部是有效正文,print 一份进
        scrollback。stop 活动区在调用方做。
        """
        tail = self._answer_buf[self._committed_len :].strip("\n")
        if tail:
            self.console.print(Markdown(tail))
        self._committed_len = len(self._answer_buf)

    def _reset_answer_state(self) -> None:
        """清空一段 answer 的所有流式状态(不含 step,step 下段首块重设)。"""
        self._answer_live = None
        self._answer_buf = ""
        self._committed_len = 0
        self._saw_answer_delta = False

    def _finalize_answer_stream(self, full_text: str) -> None:
        """answer 流落定：commit 剩余尾部块进 scrollback + stop 活动区,不 print 完整定稿。

        v2 真·CC 机制:正文已随流式逐块 commit 进 scrollback(_commit_answer_prefix),
        落定只需把最后一个未 commit 尾部块也 commit(_commit_answer_tail),再 stop
        活动区。**不再 print 完整定稿**——那是 v1 超屏翻倍的根源(Live stop 强制
        visible 重绘完整帧擦不净 + 完整定稿叠加)。
        full_text 参数保留(签名兼容 dispatch),但 v2 正文权威是 _answer_buf(流式逐块
        commit 的源);full_text 仅在 buf 为空时作兜底补一次(极少数只发 end 不发 stream
        却又 _saw_answer_delta 的路径,理论不达,防御)。
        """
        if not self._answer_buf and full_text:
            # 防御:未流过 buf 但有 end 正文(理论不达,因 _saw_answer_delta 门控)
            self._answer_buf = full_text
        self._commit_answer_tail()
        if self._answer_live is not None:
            self._answer_live.stop()
        self._reset_answer_state()

    def _feed_answer_delta(self, text: str) -> None:
        """正文 token 到达：累加 buf → commit 完整块前缀 → 活动区只重绘未 commit 尾部。

        首块:step +1、收尾 task Live、print `step N · answer` label 行进 scrollback
        (label 随第一块留在 scrollback 顶部)、起活动区 Live。
        每块:_commit_answer_prefix 把完整块 print 进 scrollback(永久),活动区 Live
        只 update 未 commit 尾部 Markdown(buf[_committed_len:])。尾部永远 < 一屏
        (超屏部分已被块 commit 逼走),故不撞 Live 超屏擦除墙 → 不翻倍不闪。
        """
        self._saw_answer_delta = True
        self._answer_buf += text
        if self._answer_live is None:
            # 首块：step 归属本条 answer,+1 一次；end 时不再 +1
            self.step += 1
            self._answer_step = self.step
            self._stop_task_live()
            # label 行 print 进 scrollback(随后的 commit 块跟在它下面)
            self.console.print(
                Text.from_markup(f"[dim]step {self._answer_step} · answer[/dim]")
            )
            self._answer_live = Live(
                console=self.console,
                transient=True,
                auto_refresh=False,
                vertical_overflow="crop",
            )
            self._answer_live.start()
        # 先 commit 已完整的块前缀进 scrollback,再对仍超屏的尾部强制行 flush,
        # 保证活动区永远 < 一屏(不撞 Live 超屏擦除墙),最后活动区只渲染剩余尾部
        self._commit_answer_prefix()
        self._flush_overflow_lines()
        tail = self._answer_buf[self._committed_len :]
        self._answer_live.update(Markdown(tail) if tail else Text(""), refresh=True)

    @staticmethod
    def _is_task_write_panel(event: dict, renderable: ConsoleRenderable) -> bool:
        if event.get("event") != "on_tool_end":
            return False
        # LangGraph astream_events v2 把工具名放在顶层 event["name"]；
        # ToolMessage 自己也带 .name。两个来源任一命中即认。
        if event.get("name") == _TASK_WRITE_TOOL_NAME:
            return True
        output = event.get("data", {}).get("output")
        return getattr(output, "name", None) == _TASK_WRITE_TOOL_NAME

    def _dispatch(self, event: dict) -> list[ConsoleRenderable]:
        # 方式 D(2026-07-08 手测修正):子 subagent 内部事件通过 LangChain callback
        # 自动传播到主 turn 事件流。通过 event.metadata.agent_lg_subagent 精确识别,
        # 避免与主 turn 事件双显。
        # - 非 debug: 完全跳过(用户只看 subagent_event start/end 单行摘要 +
        #   ↳ tool_start,主体从 subagent_event phase=start/end 的分流拿)
        # - debug:   加 [subagent:<task_id>] 前缀 走递归 dispatch
        metadata = event.get("metadata", {}) or {}
        if metadata.get("agent_lg_subagent"):
            if not self.debug:
                return []
            # debug 模式: 加前缀,递归调 _dispatch 拿到子事件的 renderables
            task_id = metadata.get("agent_lg_subagent_task_id", "?")
            prefix_text = markup_escape(f"[subagent:{task_id}]")
            prefix = Text.from_markup(f"[dim]{prefix_text}[/dim]")
            # 关键:临时清空 metadata,防递归 dispatch 再进入此分支无限循环
            sub_event = {**event, "metadata": {}}
            sub_renderables = self._dispatch(sub_event)
            if not sub_renderables:
                return []
            return [prefix, *sub_renderables]

        kind = event.get("event")
        if kind == "on_chat_model_stream":
            chunk = event.get("data", {}).get("chunk")
            text = _extract_text(getattr(chunk, "content", "")) if chunk is not None else ""
            if text:
                self._feed_answer_delta(text)
            return []
        if kind == "on_chat_model_end":
            output = event["data"]["output"]
            if self._saw_answer_delta:
                # 流式前言落定换 Markdown（step 不再 +1，首块已加）
                self._finalize_answer_stream(_extract_text(getattr(output, "content", "")))
                # 同条消息可能同时带 tool_call（Anthropic 前言+工具）：前言已渲染，
                # tool_call 行仍需补渲染，否则 tool_result 凭空出现。
                tool_lines = self._render_tool_call_lines(output)
                for r in tool_lines:
                    self.console.print(r)
                return []
            self.step += 1
            return self._render_ai(output)
        if kind == "on_tool_end":
            output = event["data"]["output"]
            # wrap_tools 套出来的工具有嵌套 BaseTool 调用：外层 wrapper 的
            # on_tool_end output 是 _runner 函数的 raw return(str),内层
            # ToolNode 才把 str 包成 ToolMessage。两次事件都到 dispatch,
            # 只渲染最后那次 ToolMessage,跳过中间裸 str(它没 .content)。
            if not isinstance(output, ToolMessage):
                return []
            # 同 _is_task_write_panel：顶层 event["name"] 是 LangGraph 的真实形状，
            # ToolMessage.name 是兜底（测试 fixture 也设了）
            tool_name = event.get("name") or getattr(output, "name", "") or ""
            return self._render_tool(output, tool_name)
        if kind == "on_extension_granted":
            return self._render_extension_granted(event)
        if kind == "on_recursion_limit":
            return self._render_recursion_limit(event)
        if kind == "on_chain_start":
            name = event.get("name")
            if name == "compact":
                return [Text.from_markup("[dim]⏳ 正在压缩上下文…[/dim]")]
            return []
        if kind == "on_chain_end":
            name = event.get("name")
            # compact 面板无论 debug 模式都显示
            if name == "compact":
                return self._render_compact_status(event)
            if self.debug:
                panels = self._render_reflection_if_any(event)
                panels.extend(self._render_prune_if_any(event))
                return panels
        if kind == "on_custom_event":
            if event.get("name") == "permission_asked":
                return self._render_permission_panel(event)
            return self._render_subagent_event(event)
        return []

    def _render_recursion_limit(self, event: dict) -> list[ConsoleRenderable]:
        """runtime 兜住 GraphRecursionError 后 yield 的合成事件。

        新增 reason 字段(spec §6.2): grants_exhausted | hard_ceiling。
        老调用方不传 reason 也能跑(走默认 '已中止')。
        """
        self.step += 1
        data = event.get("data", {}) or {}
        content = data.get("content", "") or "⚠️ 本轮中止。"
        reason = data.get("reason", "")
        reason_label = {
            "grants_exhausted": "grants 已用尽",
            "hard_ceiling": "已达 hard_ceiling",
        }.get(reason, "已中止")
        return _labeled_block(
            f"step {self.step} · ⚠️ {reason_label}",
            Markdown(content),
            label_style="red",
        )

    def _render_permission_panel(self, event: dict) -> list[ConsoleRenderable]:
        """permission_asked custom event → 审批请求 Rich Panel。

        显示：工具名 / args_summary / reason / 操作提示（1/2/3）。
        渲染 Panel 是同步的；读键盘的 prompt_and_resolve 由 render() 在拿到
        这个 event 后 await（Panel 先显示，再等用户输入）。
        """
        data = event.get("data") or {}
        tool_name = str(data.get("tool_name", "?"))
        args_summary = str(data.get("args_summary", ""))
        reason = str(data.get("reason", ""))
        body = (
            f"工具：{markup_escape(tool_name)}\n"
            f"参数：{markup_escape(args_summary)}\n"
            f"原因：{markup_escape(reason)}\n"
            f"\n  [bold]1[/bold] 允许一次  [bold]2[/bold] 本会话允许  [bold]3[/bold] 拒绝"
        )
        title_text = "🔑 审批请求"
        return _labeled_block(title_text, body, label_style="magenta")

    def _render_subagent_event(self, event: dict) -> list[ConsoleRenderable]:
        """处理 subagent 外发的 custom event(Phase 2B §2.8)。

        注意:子 graph 内部事件(on_chat_model_end / on_tool_end 等)通过
        LangChain callback 自动传播到主 turn 事件流。那些事件由 _dispatch 顶部
        方式 D metadata 分流处理(metadata.agent_lg_subagent=True 标记)。
        本方法只处理 executor 主动 adispatch_custom_event 的元数据事件:

        非 debug 模式:
        - phase=start → `▸ [<agent>] running...`(dim 单行)
        - phase=end   → `▸ [<agent>] <steps> steps, <duration>s [<status>]`
        - phase=inner + inner.event=on_tool_start → `  ↳ <tool_name>`
        - 其他 phase / inner event → 返空 list(不显)

        debug 模式:
        - phase=inner + on_tool_start 仍显 ↳ 箭头单行(与非 debug 一致)
        - 其他 inner event 由方式 D metadata 分流在 _dispatch 顶部展开(加前缀)
        - phase=start/end 同非 debug

        非 subagent_event 名字的 custom event → 返空 list(未来别的 dispatch 事件不受影响)。
        """
        if event.get("name") != "subagent_event":
            return []
        data = event.get("data", {}) or {}
        phase = data.get("phase")
        agent_name = data.get("agent_name", "?")

        if phase == "start":
            safe_name = markup_escape(f"[{agent_name}]")
            return [Text.from_markup(f"[dim]▸ {safe_name} running...[/dim]")]

        if phase == "end":
            status = data.get("status", "completed")
            steps = data.get("steps", 0)
            tool_calls = data.get("tool_calls", 0)  # 新字段(向后兼容默认 0)
            duration = data.get("duration_sec", 0.0)
            # status 标记用括号包裹的纯文本,escape 防止被当 markup 标签解析
            safe_name = markup_escape(f"[{agent_name}]")
            safe_status = markup_escape(f"[{status}]")
            return [
                Text.from_markup(
                    f"[dim]▸ {safe_name} {steps} steps, {tool_calls} tool calls, "
                    f"{duration:.1f}s {safe_status}[/dim]"
                )
            ]

        if phase == "inner":
            inner = data.get("inner", {}) or {}
            inner_event = inner.get("event", "")
            # on_tool_start 简化:非 debug + debug 都用 ↳ 箭头单行,给用户 tool 名字流
            # (主 turn 里 on_tool_start 本来也不产生 renderable)
            if inner_event == "on_tool_start":
                tool_name = markup_escape(inner.get("name", "?"))
                return [Text.from_markup(f"[dim]  ↳ {tool_name}[/dim]")]
            # 其他 inner event 由方式 D metadata 分流处理(自动 propagate 到主 turn),
            # 这里直接返 []
            return []

        # 未知 phase(向前兼容,不炸)
        return []

    def _render_extension_granted(self, event: dict) -> list[ConsoleRenderable]:
        """续杯。中性告知, 不打断流式输出。"""
        data = event.get("data", {}) or {}
        grant_no = data.get("grant_no", 0)
        grants_total = data.get("grants_total", 0)
        new_limit = data.get("new_limit", 0)
        step = data.get("step", 0)
        hard_ceiling = data.get("hard_ceiling", 0)
        body = (
            f"第 {grant_no}/{grants_total} 次续杯, "
            f"在 step {step} 自动追加 {new_limit} step\n"
            f"当前总步进: {step}, 触顶 hard_ceiling: {hard_ceiling}"
        )
        return _labeled_block("🟡 自动延展", body, label_style="yellow")

    def _render_reflection_if_any(self, event: dict) -> list[ConsoleRenderable]:
        """LangGraph 节点结束事件里，只有 name=='reflect' 的节点输出我们关心。"""
        if event.get("name") != "reflect":
            return []
        output = event.get("data", {}).get("output") or {}
        events: list[dict] = output.get("reflection_events", []) or []
        result: list[ConsoleRenderable] = []
        for ev in events:
            result.extend(self._render_reflection_panel(ev))
        return result

    def _render_prune_if_any(self, event: dict) -> list[ConsoleRenderable]:
        """LangGraph 节点结束事件里，name=='call_llm' 的 prune_events 才是我们关心的。"""
        if event.get("name") != "call_llm":
            return []
        output = event.get("data", {}).get("output") or {}
        events = output.get("prune_events") or []
        result: list[ConsoleRenderable] = []
        for ev in events:
            result.extend(self._render_prune_panel(ev))
        return result

    def _render_prune_panel(self, ev) -> list[ConsoleRenderable]:
        """ev 是 PruneStats（pydantic BaseModel）。"""
        body_lines = [
            f"[dim]kept[/dim]:        {ev.turns_kept_intact} turns intact",
            f"[dim]truncated[/dim]:   {ev.truncated_tool_messages} tool messages "
            f"(-{ev.chars_saved} chars)",
        ]
        if ev.protected_tools_hit:
            from collections import Counter

            counts = Counter(ev.protected_tools_hit)
            hit_str = ", ".join(f"{name} x{n}" for name, n in counts.items())
            body_lines.append(f"[dim]protected[/dim]:   {hit_str}")
        body = "\n".join(body_lines)
        return _labeled_block(f"step {self.step} · prune", body, label_style="dim")

    def _render_compact_status(self, event: dict) -> list[ConsoleRenderable]:
        output = event.get("data", {}).get("output", {})
        if not isinstance(output, dict):
            return []
        events = output.get("compact_events") or []
        if not events:
            return []
        latest = events[-1]

        if latest.get("breaker_tripped", False):
            streak = latest.get("streak_after", 0)
            breaker_body = (
                f"compact 连续失败 {streak} 次，已熔断本 turn 路由。\n"
                f"建议: 手动 /compact 重置, 或 /reset 重开 turn。"
            )
            return _labeled_block("⛔ Compact 熔断", breaker_body, label_style="red")

        if latest.get("noop", False):
            reason = latest.get("noop_reason")
            budget = latest.get("tail_budget_tokens", 0)
            if reason == "head_empty":
                return [Text.from_markup(
                    f"[yellow]⏭ 跳过压缩 (head_empty: tail_budget={budget} 装下整个 view)[/yellow]"
                )]
            if reason == "tail_too_large":
                return [Text.from_markup(
                    f"[yellow]⏭ 跳过压缩 (tail_too_large: 末步超 budget={budget})[/yellow]"
                )]
            return [Text.from_markup(f"[yellow]⏭ 跳过压缩 ({reason})[/yellow]")]

        tokens_before = latest.get("tokens_before", 0)
        tokens_after = latest.get("tokens_after", 0)
        saved = tokens_before - tokens_after
        line1 = Text.from_markup(
            f"[dim]✓ 上下文压缩完成 ({tokens_before:,} → {tokens_after:,} tokens, "
            f"节省 {saved:,})[/dim]"
        )

        # 第二行:turn 段始终显示,其余 3 段按字段值条件显示
        segments: list[str] = []
        kept_turns = latest.get("kept_turns", 0)
        kept_steps = latest.get("kept_steps", 0)
        tail_tokens = latest.get("tail_tokens", 0)
        tail_k = tail_tokens // 1000
        if kept_steps > 0:
            segments.append(f"保留 {kept_turns} turn + {kept_steps} step ({tail_k}K)")
        else:
            segments.append(f"保留 {kept_turns} turn ({tail_k}K)")

        truncated_n = latest.get("head_tool_results_truncated", 0)
        if truncated_n > 0:
            chars_saved_k = latest.get("head_chars_saved_for_summary", 0) // 1000
            segments.append(f"截 {truncated_n} 条工具(节省 {chars_saved_k}K)")

        if latest.get("has_prior_summary", False):
            old_chars = latest.get("old_summary_chars", 0)
            size_str = f"{old_chars // 1000}K" if old_chars >= 1000 else str(old_chars)
            segments.append(f"mode B (老摘要 {size_str})")

        streak_after = latest.get("streak_after", 0)
        if streak_after > 0:
            segments.append(f"streak {streak_after}")

        line2 = Text.from_markup(f"[dim]  {' | '.join(segments)}[/dim]")
        return [line1, line2]

    def _render_reflection_panel(self, ev: dict) -> list[ConsoleRenderable]:
        body_lines = [
            f"[dim]judgment[/dim]:  {ev['judgment']}",
            f"[dim]reason[/dim]:    {ev['reasoning']}",
            f"[dim]action[/dim]:    {ev['suggested_action']}",
            f"[dim]trigger[/dim]:   {ev['triggered_by']}",
        ]
        if ev.get("hint_message"):
            body_lines.append(f"[dim]hint[/dim]:      {ev['hint_message']}")
        body = "\n".join(body_lines)
        return _labeled_block(f"step {self.step} · reflection", body, label_style="dim")

    def _render_tool_call_lines(self, msg: AIMessage) -> list[ConsoleRenderable]:
        """tool_call 单行列表：每条 tool_call 产出一行 ▸ 工具名 + 参数摘要。

        对无 tool_calls 的消息返回 []（安全调用）。供 _render_ai 和
        on_chat_model_end 流式分支共同复用（DRY）。
        """
        result: list[ConsoleRenderable] = []
        for tc in getattr(msg, "tool_calls", []) or []:
            name = tc.get("name", "?")
            summary = _format_tool_call_summary(name, tc.get("args", {}))
            safe_name = markup_escape(name)
            safe_summary = markup_escape(summary)
            result.append(Text.from_markup(
                f"[dim]step {self.step} ·[/dim] [blue]▸ {safe_name}[/blue]  {safe_summary}"
            ))
        return result

    def _render_ai(self, msg: AIMessage) -> list[ConsoleRenderable]:
        panels: list[ConsoleRenderable] = []
        text_content = _extract_text(msg.content)
        has_content = bool(text_content)
        has_tool_calls = bool(msg.tool_calls)

        if has_content and has_tool_calls:
            n_chars = len(text_content)
            if self.debug or n_chars > self.THINKING_FOLD_MAX_CHARS:
                # 展开：去框，标签 + 缩进纯文本
                panels.extend(_labeled_block(
                    f"step {self.step} · thinking", text_content,
                ))
            else:
                panels.append(Text.from_markup(
                    f"[dim]💭 思考 ({n_chars} 字)[/dim]"
                ))
        if has_tool_calls:
            panels.extend(self._render_tool_call_lines(msg))
        elif has_content:
            # answer 去框：标签 + 缩进 Markdown 正文
            panels.extend(_labeled_block(
                f"step {self.step} · answer", Markdown(text_content),
            ))
        return panels

    def _render_tool(self, msg: ToolMessage, tool_name: str = "") -> list[ConsoleRenderable]:
        content = _extract_text(msg.content)
        if tool_name == _TASK_WRITE_TOOL_NAME:
            parts = _labeled_block(f"step {self.step} · 📋 任务清单", content)
            return [Group(*parts)]
        display = self._truncate_tool_content(content)
        return _labeled_block(
            f"step {self.step} · tool_result", display,
        )

    def _truncate_tool_content(self, content: str) -> str:
        """超过 _TOOL_RESULT_MAX_LINES 行时截断，debug 模式直接返回原文。"""
        if self.debug:
            return content
        lines = content.splitlines()
        if len(lines) <= _TOOL_RESULT_MAX_LINES:
            return content
        kept = lines[:_TOOL_RESULT_MAX_LINES]
        omitted = len(lines) - _TOOL_RESULT_MAX_LINES
        kept.append(f"[dim]... (共 {len(lines)} 行，省略 {omitted} 行)[/dim]")
        return "\n".join(kept)


def default_renderer_factory(
    console: Console,
    debug: bool = False,
    cancel_event: asyncio.Event | None = None,
) -> RendererFactory:
    """返回一个零参工厂，每次调都产出新 PanelRenderer 实例（step 自然归零）。

    cancel_event：CLI 主路径传 source.cancel_event，审批 Ctrl+C 走软路径而非抛 KI。
    None（Web renderer / 测试未传）时退化为裸 PromptSession 语义（原有行为）。
    """
    return lambda: PanelRenderer(console, debug=debug, cancel_event=cancel_event)
