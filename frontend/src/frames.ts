// 对齐后端 src/agent_lg/web/frames.py 的帧协议（Q10 全集 + UserFrame）
export interface FrameBase { session_id: string; seq: number }

export type Frame =
  | (FrameBase & { type: 'user'; text: string })
  | (FrameBase & { type: 'thinking'; text: string | null; n_chars: number })
  | (FrameBase & { type: 'tool_call'; tool_call_id: string; name: string; summary: string })
  | (FrameBase & { type: 'answer_delta'; text: string })
  | (FrameBase & { type: 'answer_end'; markdown: string })
  | (FrameBase & { type: 'tool_result'; tool_call_id: string; name: string; content: string; status: string })
  | (FrameBase & { type: 'compact'; tokens_before: number; tokens_after: number; noop: boolean; breaker_tripped: boolean })
  | (FrameBase & { type: 'subagent'; phase: string; agent_name: string; task_id: string; parent_tool_call_id: string | null; steps: number | null; tool_calls: number | null; duration: number | null; tool_name: string | null })
  | (FrameBase & { type: 'extension_granted'; grant_no: number; grants_total: number; new_limit: number; step: number; hard_ceiling: number })
  | (FrameBase & { type: 'recursion_limit'; content: string; reason: string; step: number })
  | (FrameBase & { type: 'cancelled'; reason: string })
  | (FrameBase & { type: 'permission_asked'; request_id: string; tool_name: string; args_summary: string; reason: string; options: string[] })
  | (FrameBase & { type: 'done' })
  | (FrameBase & { type: 'error'; error_type: string; message: string })
