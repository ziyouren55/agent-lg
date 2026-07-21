import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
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

export interface SessionState {
  messages: Message[]
  isStreaming: boolean
  abortController: AbortController | null
  draft: string
  pendingAttachments: Attachment[]
}

let idCounter = 0 // 临时 id / 本地 msg id 自增源(替代 Date.now)

export const useChatStore = defineStore('chat', () => {
  const sessions = ref<Map<string, SessionState>>(new Map())
  const currentSessionId = ref<string | null>(null)
  const sessionMetas = ref<SessionMeta[]>([]) // archive 列表(原 sessions ref)

  const messages = computed<Message[]>(() => {
    const id = currentSessionId.value
    if (id === null) return []
    return sessions.value.get(id)?.messages ?? []
  })

  const isStreaming = computed<boolean>(() => {
    const id = currentSessionId.value
    if (id === null) return false
    return sessions.value.get(id)?.isStreaming ?? false
  })

  const currentDraft = computed<string>(() => {
    const id = currentSessionId.value
    if (id === null) return ''
    return sessions.value.get(id)?.draft ?? ''
  })

  const currentAttachments = computed<Attachment[]>(() => {
    const id = currentSessionId.value
    if (id === null) return []
    return sessions.value.get(id)?.pendingAttachments ?? []
  })

  const sessionList = computed<Array<{ id: string; title: string; isStreaming: boolean; isActive: boolean; updated_at?: string }>>(() => {
    const out: Array<{ id: string; title: string; isStreaming: boolean; isActive: boolean; updated_at?: string }> = []
    const seen = new Set<string>()
    // 先放 Map 活跃会话(优先,含活跃态)
    for (const [id, st] of sessions.value) {
      const firstUser = st.messages.find((m) => m.role === 'user')
      const meta = sessionMetas.value.find((m) => m.thread_id === id)
      const title = meta?.title || (firstUser?.text ? firstUser.text.slice(0, 24) : '新会话')
      out.push({ id, title, isStreaming: st.isStreaming, isActive: true, updated_at: meta?.updated_at })
      seen.add(id)
    }
    // 再补 archive-only
    for (const m of sessionMetas.value) {
      if (seen.has(m.thread_id)) continue
      out.push({ id: m.thread_id, title: m.title || m.thread_id.slice(0, 12), isStreaming: false, isActive: false, updated_at: m.updated_at })
    }
    return out
  })

  function ensureSession(id: string): SessionState {
    let st = sessions.value.get(id)
    if (!st) {
      st = { messages: [], isStreaming: false, abortController: null, draft: '', pendingAttachments: [] }
      sessions.value.set(id, st)
    }
    return st
  }

  function _ensureCurrent(): SessionState {
    if (currentSessionId.value === null) {
      const tempId = `draft-${++idCounter}`
      ensureSession(tempId)
      currentSessionId.value = tempId
    }
    return ensureSession(currentSessionId.value!)
  }

  function setDraft(text: string): void { _ensureCurrent().draft = text }

  function addAttachments(atts: Attachment[]): void { _ensureCurrent().pendingAttachments.push(...atts) }

  function removeAttachment(index: number): void {
    const id = currentSessionId.value
    if (id === null) return
    sessions.value.get(id)?.pendingAttachments.splice(index, 1)
  }

  function clearAttachments(): void {
    const id = currentSessionId.value
    if (id === null) return
    const st = sessions.value.get(id)
    if (st) st.pendingAttachments = []
  }

  async function loadSessionMetas(): Promise<void> {
    const resp = await fetch('/api/sessions')
    if (!resp.ok) return
    sessionMetas.value = await resp.json()
  }

  async function loadSession(id: string): Promise<void> {
    const resp = await fetch(`/api/sessions/${id}`)
    if (!resp.ok) return
    const data = await resp.json()
    const st = ensureSession(id)
    st.messages = []
    // Replay frames to reconstruct message list
    for (const frame of (data.frames as Frame[])) {
      applyFrame(id, frame)
    }
    currentSessionId.value = id
  }

  async function switchSession(id: string): Promise<void> {
    if (sessions.value.has(id)) {
      currentSessionId.value = id  // 已在 Map(可能在跑)→ 只换视图,绝不重放/abort
      return
    }
    await loadSession(id)  // 纯 archive 会话 → 拉取重放
  }

  /**
   * Find the ToolCallCard with the given tool_call_id in the specified session.
   * Used to locate the spawn_subagent container card for subagent frame nesting.
   */
  function findSubagentCard(sid: string, toolCallId: string): ToolCallCard | undefined {
    const st = sessions.value.get(sid)
    if (!st) return undefined
    for (const msg of st.messages) {
      if (msg.toolCalls) {
        const card = msg.toolCalls.find(
          (c) => c.tool_call_id === toolCallId && c.name === 'spawn_subagent',
        )
        if (card) return card
      }
    }
    return undefined
  }

  function applyFrame(sid: string, frame: Frame): void {
    const st = ensureSession(sid)
    const msgs = st.messages
    switch (frame.type) {
      case 'user': {
        msgs.push({
          id: `user-${frame.seq}`,
          role: 'user',
          text: frame.text,
        })
        break
      }
      case 'answer_delta': {
        // Find or create current in-progress assistant message
        const last = msgs[msgs.length - 1]
        if (last && last.role === 'assistant' && last._delta !== undefined) {
          last._delta += frame.text
          last.markdown = last._delta
        } else {
          msgs.push({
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
        const last = msgs[msgs.length - 1]
        if (last && last.role === 'assistant') {
          last.markdown = frame.markdown
          last._delta = undefined
        } else {
          msgs.push({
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
        const last = msgs[msgs.length - 1]
        if (last && last.role === 'assistant') {
          if (!last.toolCalls) last.toolCalls = []
          last.toolCalls.push(card)
        } else {
          msgs.push({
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
        for (const msg of msgs) {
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
          const parentCard = findSubagentCard(sid, frame.parent_tool_call_id)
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
        // rekey 归 _handleDone(send 专用); archive 重放遇到 done 直接忽略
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
        const last = msgs[msgs.length - 1]
        if (last && last.role === 'assistant') {
          if (!last.permissions) last.permissions = []
          last.permissions.push(card)
        } else {
          msgs.push({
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
        msgs.push({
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
    // 空输入 guard 先行:在 _ensureCurrent 之前,避免空发送建垃圾临时会话污染 Map/侧边栏
    if (!text.trim() && (!attachments || attachments.length === 0)) return
    // 全新会话或无当前会话:用 _ensureCurrent 建临时 id 占位
    _ensureCurrent()
    const sid = currentSessionId.value!  // _ensureCurrent 已保证非 null
    const st = ensureSession(sid)
    if (st.isStreaming) return
    st.isStreaming = true
    // echo 用户消息(id 用自增 counter)
    st.messages.push({ id: `user-local-${++idCounter}`, role: 'user', text })
    // 清草稿和附件
    st.draft = ''
    st.pendingAttachments = []

    const controller = new AbortController()
    st.abortController = controller
    // resolvedId:done rekey 后指向真 id,供 finally 精确取条目
    let resolvedId = sid
    const bodySessionId = sid.startsWith('draft-') ? undefined : sid
    try {
      await streamChat(
        {
          session_id: bodySessionId,
          text,
          ...(attachments && attachments.length > 0 ? { attachments } : {}),
        },
        (frame) => {
          if (frame.type === 'done') {
            resolvedId = _handleDone(sid, frame)  // 返回 rekey 后真 id
          } else {
            applyFrame(resolvedId, frame)  // 用 resolvedId:done 前 == sid;done 后不再有帧
          }
        },
        controller.signal,
      )
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') {
        const cur = sessions.value.get(resolvedId)
        cur?.messages.push({ id: `err-${++idCounter}`, role: 'assistant', markdown: `**Connection error:** ${err.message}` })
      }
    } finally {
      const cur = sessions.value.get(resolvedId)
      if (cur) { cur.isStreaming = false; cur.abortController = null }
    }
  }

  // done 处理 + rekey:返回 rekey 后的真 id
  function _handleDone(sid: string, frame: Frame & { type: 'done' }): string {
    const realId = frame.session_id
    if (realId && realId !== sid) {
      const sessionState = sessions.value.get(sid)
      if (sessionState) {
        sessions.value.set(realId, sessionState)
        sessions.value.delete(sid)
      }
      if (currentSessionId.value === sid) currentSessionId.value = realId  // 没切走才迁视图
    }
    void loadSessionMetas()
    return realId && realId !== sid ? realId : sid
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

    // Helper: find permission card across all sessions (or just current)
    const markResolved = (): void => {
      for (const [, sessionState] of sessions.value) {
        for (const msg of sessionState.messages) {
          const card = msg.permissions?.find((c) => c.request_id === requestId)
          if (card) {
            card.resolved = decision
            return
          }
        }
      }
    }

    if (!resp.ok) {
      if (resp.status === 404) {
        // 404：future 已失效（超时/进程重启），裁决已无意义，标 resolved 收尾
        markResolved()
      } else {
        // 5xx 或其他服务端错误：裁决提交失败，保留卡片可重试，不误标 resolved
        console.warn(`[permission] resolvePermission failed: ${resp.status} ${resp.statusText}`)
      }
      return
    }
    // 2xx：裁决成功，标记本地卡已裁决
    markResolved()
  }

  function clearSession(): void {
    currentSessionId.value = null
  }

  return {
    sessions,
    sessionMetas,
    currentSessionId,
    messages,
    isStreaming,
    currentDraft,
    currentAttachments,
    sessionList,
    ensureSession,
    loadSessionMetas,
    loadSession,
    switchSession,
    send,
    setDraft,
    addAttachments,
    removeAttachment,
    clearAttachments,
    resolvePermission,
    clearSession,
    applyFrame,
    findSubagentCard,
  }
})
