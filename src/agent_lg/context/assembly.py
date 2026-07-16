"""上下文组装:ReactState 初始字段的单一权威。无状态纯转换(照 cc appendSystemContext / opencode prepare)。
只吃内存数据,绝不碰 archive_dir/load_session —— 对存储后端无感(线 1 铺路)。

【设计克制记录 2026-07-16】本模块本可再放一个 rebuild_history(parts)
承载"历史读回后的组装",但当下它唯一内容就是转发 archive.sanitize.sanitize_transcript
(已是共享纯函数),属"为薄而薄的抽象",故意不建 —— 见 spec
mydocs/specs/2026-07-16-context-assembly-cohesion-design.md §2.1。
将来触发条件:当"历史组装"出现【第二个】纯步骤(投影前规整/去重/水位对齐等)时,
再抽 rebuild_history 作为它们的家,签名预期 (parts)->(full, appended)。
判据是"出现第二个组装步骤",不是"觉得该有个函数" —— 别忘了这份克制的初衷。
"""

from __future__ import annotations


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
