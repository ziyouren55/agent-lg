import { defineStore } from 'pinia'
import { ref } from 'vue'
import { streamChat } from '../composables/useChat'
import type { Attachment } from '../composables/useChat'
import type { Frame } from '../frames'

export interface ToolCallCard {
  tool_call_id: string
  name: string
  summary: string
  result?: { content: string; status: string }
  /** Populated for spawn_subagent tool calls; contains nested subagent phase frames */
  steps?: SubagentStep[]
}

export interface SubagentStep {
  phase: string
  agent_name: string
  task_id: string
  steps: number | null
  tool_calls: number | null
  duration: number | null
  tool_name: string | null
}

export interface PermissionCard {
  request_id: string
  tool_name: string
  args_summary: string
  reason: string
  options: string[]
  /** 裁决后填,用于禁用按钮 + 显示结果 */
  resolved?: 'allow' | 'deny'
}

export interface Message {
  id: string
  role: 'user' | 'assistant' | 'tool'
  // For user messages
  text?: string
  // For assistant messages
  markdown?: string
  // In-progress delta accumulation
  _delta?: string
  // Tool call cards attached to this assistant message
  toolCalls?: ToolCallCard[]
  // 审批卡(危险工具挂起等裁决)
  permissions?: PermissionCard[]
}

export interface SessionMeta {
  thread_id: string
  title: string
  updated_at: string
  part_count: number
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<Message[]>([])
  const sessions = ref<SessionMeta[]>([])
  const currentSessionId = ref<string | null>(null)
  const isStreaming = ref(false)

  async function loadSessions(): Promise<void> {
    const resp = await fetch('/api/sessions')
    if (!resp.ok) return
    sessions.value = await resp.json()
  }

  async function loadSession(id: string): Promise<void> {
    const resp = await fetch(`/api/sessions/${id}`)
    if (!resp.ok) return
    const data = await resp.json()
    currentSessionId.value = data.session_id
    messages.value = []
    // Replay frames to reconstruct message list
    for (const frame of (data.frames as Frame[])) {
      applyFrame(frame)
    }
  }

  /**
   * Find the ToolCallCard with the given tool_call_id across all messages.
   * Used to locate the spawn_subagent container card for subagent frame nesting.
   */
  function findSubagentCard(toolCallId: string): ToolCallCard | undefined {
    for (const msg of messages.value) {
      if (msg.toolCalls) {
        const card = msg.toolCalls.find(
          (c) => c.tool_call_id === toolCallId && c.name === 'spawn_subagent',
        )
        if (card) return card
      }
    }
    return undefined
  }

  function applyFrame(frame: Frame): void {
    switch (frame.type) {
      case 'user': {
        messages.value.push({
          id: `user-${frame.seq}`,
          role: 'user',
          text: frame.text,
        })
        break
      }
      case 'answer_delta': {
        // Find or create current in-progress assistant message
        const last = messages.value[messages.value.length - 1]
        if (last && last.role === 'assistant' && last._delta !== undefined) {
          last._delta += frame.text
          last.markdown = last._delta
        } else {
          messages.value.push({
            id: `asst-${frame.seq}`,
            role: 'assistant',
            _delta: frame.text,
            markdown: frame.text,
            toolCalls: [],
          })
        }
        break
      }
      case 'answer_end': {
        // Finalize the in-progress assistant message with authoritative markdown
        const last = messages.value[messages.value.length - 1]
        if (last && last.role === 'assistant') {
          last.markdown = frame.markdown
          last._delta = undefined
        } else {
          messages.value.push({
            id: `asst-${frame.seq}`,
            role: 'assistant',
            markdown: frame.markdown,
            toolCalls: [],
          })
        }
        break
      }
      case 'tool_call': {
        // Attach tool call card to current assistant message, or create one
        const card: ToolCallCard = {
          tool_call_id: frame.tool_call_id,
          name: frame.name,
          summary: frame.summary,
        }
        // spawn_subagent gets a steps array for child nesting
        if (frame.name === 'spawn_subagent') {
          card.steps = []
        }
        const last = messages.value[messages.value.length - 1]
        if (last && last.role === 'assistant') {
          if (!last.toolCalls) last.toolCalls = []
          last.toolCalls.push(card)
        } else {
          messages.value.push({
            id: `asst-${frame.seq}`,
            role: 'assistant',
            markdown: '',
            toolCalls: [card],
          })
        }
        break
      }
      case 'tool_result': {
        // Find the tool call card by tool_call_id and attach result
        for (const msg of messages.value) {
          if (msg.toolCalls) {
            const card = msg.toolCalls.find((c) => c.tool_call_id === frame.tool_call_id)
            if (card) {
              card.result = { content: frame.content, status: frame.status }
              break
            }
          }
        }
        break
      }
      case 'subagent': {
        // Nest under parent spawn_subagent card if parent_tool_call_id is set
        if (frame.parent_tool_call_id) {
          const parentCard = findSubagentCard(frame.parent_tool_call_id)
          if (parentCard && parentCard.steps !== undefined) {
            parentCard.steps.push({
              phase: frame.phase,
              agent_name: frame.agent_name,
              task_id: frame.task_id,
              steps: frame.steps,
              tool_calls: frame.tool_calls,
              duration: frame.duration,
              tool_name: frame.tool_name,
            })
          }
        }
        break
      }
      case 'done': {
        if (currentSessionId.value === null) {
          currentSessionId.value = frame.session_id
        }
        // Refresh session list after completion
        void loadSessions()
        break
      }
      case 'permission_asked': {
        const card: PermissionCard = {
          request_id: frame.request_id,
          tool_name: frame.tool_name,
          args_summary: frame.args_summary,
          reason: frame.reason,
          options: frame.options,
        }
        const last = messages.value[messages.value.length - 1]
        if (last && last.role === 'assistant') {
          if (!last.permissions) last.permissions = []
          last.permissions.push(card)
        } else {
          messages.value.push({
            id: `asst-${frame.seq}`,
            role: 'assistant',
            markdown: '',
            toolCalls: [],
            permissions: [card],
          })
        }
        break
      }
      case 'error': {
        messages.value.push({
          id: `error-${frame.seq}`,
          role: 'assistant',
          markdown: `**Error (${frame.error_type}):** ${frame.message}`,
        })
        break
      }
      // Other frame types (thinking, compact, extension_granted, recursion_limit, cancelled) ignored in Phase 1
      default:
        break
    }
  }

  async function send(text: string, attachments?: Attachment[]): Promise<void> {
    if (isStreaming.value || (!text.trim() && (!attachments || attachments.length === 0))) return
    isStreaming.value = true

    // Echo user message immediately
    messages.value.push({
      id: `user-local-${Date.now()}`,
      role: 'user',
      text,
    })

    const controller = new AbortController()
    try {
      await streamChat(
        {
          session_id: currentSessionId.value ?? undefined,
          text,
          ...(attachments && attachments.length > 0 ? { attachments } : {}),
        },
        (frame) => applyFrame(frame),
        controller.signal,
      )
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') {
        messages.value.push({
          id: `err-${Date.now()}`,
          role: 'assistant',
          markdown: `**Connection error:** ${err.message}`,
        })
      }
    } finally {
      isStreaming.value = false
    }
  }

  async function resolvePermission(
    requestId: string,
    decision: 'allow' | 'deny',
    scope: 'once' | 'session',
  ): Promise<void> {
    const resp = await fetch(`/api/permission/${requestId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision, scope }),
    })
    if (!resp.ok) {
      if (resp.status === 404) {
        // 404：future 已失效（超时/进程重启），裁决已无意义，标 resolved 收尾
        for (const msg of messages.value) {
          const card = msg.permissions?.find((c) => c.request_id === requestId)
          if (card) {
            card.resolved = decision
            break
          }
        }
      } else {
        // 5xx 或其他服务端错误：裁决提交失败，保留卡片可重试，不误标 resolved
        console.warn(`[permission] resolvePermission failed: ${resp.status} ${resp.statusText}`)
      }
      return
    }
    // 2xx：裁决成功，标记本地卡已裁决
    for (const msg of messages.value) {
      const card = msg.permissions?.find((c) => c.request_id === requestId)
      if (card) {
        card.resolved = decision
        break
      }
    }
  }

  function clearSession(): void {
    currentSessionId.value = null
    messages.value = []
  }

  return {
    messages,
    sessions,
    currentSessionId,
    isStreaming,
    loadSessions,
    loadSession,
    send,
    resolvePermission,
    clearSession,
    applyFrame,
    findSubagentCard,
  }
})
