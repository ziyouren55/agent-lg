"""上下文组装:ReactState 初始字段的单一权威。无状态纯转换(照 cc appendSystemContext / opencode prepare)。
只吃内存数据,绝不碰 archive_dir/load_session —— 对存储后端无感(线 1 铺路)。

【设计克制记录 2026-07-16】本模块本可再放一个 rebuild_history(parts)
承载"历史读回后的组装",但当下它唯一内容就是转发 archive.sanitize.sanitize_transcript
(已是共享纯函数),属"为薄而薄的抽象",故意不建 —— 见 spec
mydocs/specs/2026-07-16-context-assembly-cohesion-design.md §2.1。
将来触发条件:当"历史组装"出现【第二个】纯步骤(投影前规整/去重/水位对齐等)时,
再抽 rebuild_history 作为它们的家,签名预期 (parts)->(full, appended)。
判据是"出现第二个组装步骤",不是"觉得该有个函数" —— 别忘了这份克制的初衷。
【更新 2026-07-16 线3b】上述"第二个组装步骤"已出现 = build_turn_inputs
(造 turn inputs)。它按真实需求命名/签名(非伏笔预期的 rebuild_history/(parts)),
但兑现了"第二个组装步骤出现即入 assembly"的精神。
"""

from __future__ import annotations

from agent_lg.transcript import FilePart, Part, UserText


def base_state_fields() -> dict[str, object]:
    """ReactState 的 non-transcript 字段默认值 —— 单一权威。

    initial_react_state(新 turn)和 resume 的 apply_to_checkpointer(接续)
    都从这里取,消灭字段清单手抄 drift。不含 transcript —— transcript 由
    调用方按语义填(新 turn 填 [UserText, *attachments];resume 填 loaded.parts)。

    设计见 mydocs/specs/2026-07-16-context-assembly-cohesion-design.md §2.1。
    """
    return {
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
        "compact_events": [],
        "last_input_tokens": 0,
        "compact_failure_streak": 0,
    }


def build_turn_inputs(
    user_input: str,
    attachments: list[FilePart] | None,
    history_parts: list[Part] | None,
    *,
    recall_reminder: str | None = None,
) -> tuple[dict[str, object], list[Part]]:
    """造本轮 run_turn 的 inputs + 定 archive 入口该预写哪些 Part。

    返回 (inputs, entry_archive_parts):
    - inputs: 喂给 app.astream_events 的初始 state dict
    - entry_archive_parts: archive 入口(append_new)预写的本轮新 Part

    策略差异(保留,非消除 —— 见 3a spec Q1 决策):
    - history_parts is None (CLI): inputs.transcript = [UserText, *attachments],
      靠 checkpoint 跨轮累积; archive 入口写这批(= 本轮全部新 Part)。
    - history_parts 非 None (web): inputs.transcript = [*history, UserText, *attachments],
      无状态每 turn 重建; archive 入口只写本轮新 Part(不重写 history,防 archive 二次增长)。

    recall_reminder: 可选。memory 召回结果(已含 <system-reminder> 标签)。
    非空时追加一条 UserText(content=recall_reminder) 在 new_parts 末尾,
    让 LLM 在当前用户消息之后立即看到召回上下文(messages 尾注入,区别于
    system 注入的 A5 路径)。空串 / None 时行为逐字等价原实现。
    调用方负责仅在 memory_enabled=True 且 recall_memories() 返回非空串时传入。

    两分支都用 base_state_fields() 填 non-transcript 字段(单一权威,与
    initial_react_state 同源,字段不 drift)。web 分支不经 initial_react_state
    组装,避免造一个立即被 transcript 键覆盖的废弃对象。

    这是 assembly 的【第二个组装步骤】—— 兑现本模块 docstring 3a 伏笔
    (伏笔预期名 rebuild_history、签名 (parts)->(full, appended);实际第二个
    步骤是"造 turn inputs",输入含 user_input/attachments/history,故命名与
    签名按真实需求定)。设计见
    mydocs/specs/2026-07-16-execution-orchestration-cohesion-design.md §2.1。
    """
    new_parts: list[Part] = [UserText(content=user_input), *(attachments or [])]
    if recall_reminder:
        new_parts.append(UserText(content=recall_reminder))
    if history_parts is not None:
        inputs: dict[str, object] = {
            "transcript": [*history_parts, *new_parts],
            **base_state_fields(),
        }
        return inputs, list(new_parts)
    inputs = {"transcript": list(new_parts), **base_state_fields()}
    return inputs, list(new_parts)
