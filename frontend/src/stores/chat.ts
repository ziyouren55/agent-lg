import { defineStore } from 'pinia'
import { ref } from 'vue'
import { streamChat } from '../composables/useChat'
import type { Frame } from '../frames'

export interface ToolCallCard {
  tool_call_id: string
  name: string
  summary: string
  result?: { content: string; status: string }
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
        const last = messages.value[messages.value.length - 1]
        if (last && last.role === 'assistant') {
          if (!last.toolCalls) last.toolCalls = []
          last.toolCalls.push({
            tool_call_id: frame.tool_call_id,
            name: frame.name,
            summary: frame.summary,
          })
        } else {
          messages.value.push({
            id: `asst-${frame.seq}`,
            role: 'assistant',
            markdown: '',
            toolCalls: [{
              tool_call_id: frame.tool_call_id,
              name: frame.name,
              summary: frame.summary,
            }],
          })
        }
        break
      }
      case 'tool_result': {
        // Find the tool call card by tool_call_id and attach result
        for (const msg of messages.value) {
          if (msg.toolCalls) {
            const card = msg.toolCalls.find(c => c.tool_call_id === frame.tool_call_id)
            if (card) {
              card.result = { content: frame.content, status: frame.status }
              break
            }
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
      case 'error': {
        messages.value.push({
          id: `error-${frame.seq}`,
          role: 'assistant',
          markdown: `**Error (${frame.error_type}):** ${frame.message}`,
        })
        break
      }
      // Other frame types (thinking, compact, subagent, etc.) are ignored in Phase 1
      default:
        break
    }
  }

  async function send(text: string): Promise<void> {
    if (isStreaming.value || !text.trim()) return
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
        { session_id: currentSessionId.value ?? undefined, text },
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
    clearSession,
  }
})
