// frontend/src/stores/chat.test.ts
import { setActivePinia, createPinia } from 'pinia'
import { describe, it, expect, beforeEach, vi } from 'vitest'
import { useChatStore } from './chat'
import type { Frame } from '../frames'
import * as useChatModule from '../composables/useChat'

describe('subagent nesting', () => {
  beforeEach(() => { setActivePinia(createPinia()) })

  it('nests subagent frames under parent tool_call', () => {
    const store = useChatStore()
    const frames: Frame[] = [
      { type: 'tool_call', session_id: 's', seq: 0, tool_call_id: 'p1', name: 'spawn_subagent', summary: 'spawn_subagent(...)' },
      { type: 'subagent', session_id: 's', seq: 1, phase: 'start', agent_name: 'researcher', task_id: 't1', parent_tool_call_id: 'p1', steps: null, tool_calls: null, duration: null, tool_name: null },
      { type: 'subagent', session_id: 's', seq: 2, phase: 'end', agent_name: 'researcher', task_id: 't1', parent_tool_call_id: 'p1', steps: 3, tool_calls: 2, duration: 1.2, tool_name: null },
    ]
    frames.forEach((f) => store.applyFrame(f))
    const card = store.findSubagentCard('p1')
    expect(card).toBeTruthy()
    expect(card!.steps!.length).toBe(2) // start + end
  })

  it('applyFrame creates assistant message with tool_call card for spawn_subagent', () => {
    const store = useChatStore()
    store.applyFrame({ type: 'tool_call', session_id: 's', seq: 0, tool_call_id: 'tc1', name: 'spawn_subagent', summary: 'spawn_subagent(task=foo)' })
    expect(store.messages).toHaveLength(1)
    expect(store.messages[0].toolCalls).toHaveLength(1)
    expect(store.messages[0].toolCalls![0].steps).toEqual([])
  })

  it('applyFrame attaches tool_result to existing tool_call card', () => {
    const store = useChatStore()
    store.applyFrame({ type: 'tool_call', session_id: 's', seq: 0, tool_call_id: 'tc2', name: 'bash', summary: 'bash(cmd=ls)' })
    store.applyFrame({ type: 'tool_result', session_id: 's', seq: 1, tool_call_id: 'tc2', name: 'bash', content: 'file.txt', status: 'ok' })
    const msg = store.messages[0]
    expect(msg.toolCalls![0].result).toEqual({ content: 'file.txt', status: 'ok' })
  })

  it('applyFrame accumulates answer_delta into assistant message', () => {
    const store = useChatStore()
    store.applyFrame({ type: 'answer_delta', session_id: 's', seq: 0, text: 'Hello' })
    store.applyFrame({ type: 'answer_delta', session_id: 's', seq: 1, text: ' world' })
    expect(store.messages).toHaveLength(1)
    expect(store.messages[0].markdown).toBe('Hello world')
  })

  it('findSubagentCard returns undefined for unknown id', () => {
    const store = useChatStore()
    expect(store.findSubagentCard('nonexistent')).toBeUndefined()
  })

  it('subagent frame without parent_tool_call_id is silently ignored', () => {
    const store = useChatStore()
    // Should not throw
    store.applyFrame({ type: 'subagent', session_id: 's', seq: 0, phase: 'start', agent_name: 'x', task_id: 't1', parent_tool_call_id: null, steps: null, tool_calls: null, duration: null, tool_name: null })
    expect(store.messages).toHaveLength(0)
  })
})

describe('send with attachments', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    // Mock fetch to prevent actual network calls during store lifecycle
    vi.stubGlobal('fetch', vi.fn(async () =>
      new Response(JSON.stringify([]), { status: 200 }),
    ))
  })

  it('allows sending with attachments only (empty text)', async () => {
    const store = useChatStore()
    store.currentSessionId = 's1'

    const streamChatMock = vi.fn(async (body: unknown, onFrame: (f: Frame) => void) => {
      // Simulate receiving a done frame to end the stream
      onFrame({ type: 'done', session_id: 's1', seq: 0 })
    })
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(streamChatMock)

    const attachment = { ref: 'ref-1', mime: 'image/png', filename: 'test.png' }
    await store.send('', [attachment])

    // Verify streamChat was called (not filtered by guard)
    expect(streamChatMock).toHaveBeenCalled()
    const callArgs = streamChatMock.mock.calls[0]
    const body = callArgs[0] as { text: string; attachments?: typeof attachment[] }
    expect(body.attachments).toEqual([attachment])
  })

  it('rejects sending when both text and attachments are empty', async () => {
    const store = useChatStore()
    const streamChatMock = vi.fn()
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(streamChatMock)

    await store.send('', undefined)

    // Verify streamChat was NOT called (filtered by guard)
    expect(streamChatMock).not.toHaveBeenCalled()
  })

  it('rejects sending when text is whitespace-only and no attachments', async () => {
    const store = useChatStore()
    const streamChatMock = vi.fn()
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(streamChatMock)

    await store.send('   ', [])

    // Verify streamChat was NOT called (filtered by guard)
    expect(streamChatMock).not.toHaveBeenCalled()
  })
})

describe('permission approval', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
  })

  it('applyFrame(permission_asked) inserts a permission card on the assistant message', () => {
    const store = useChatStore()
    store.applyFrame({ type: 'answer_delta', session_id: 's', seq: 0, text: 'working' } as any)
    store.applyFrame({
      type: 'permission_asked', session_id: 's', seq: 1,
      request_id: 'r1', tool_name: 'run_shell', args_summary: 'rm -rf x',
      reason: '敏感命令', options: ['once', 'session', 'deny'],
    } as any)
    const last = store.messages[store.messages.length - 1]
    expect(last.permissions?.length).toBe(1)
    expect(last.permissions![0].request_id).toBe('r1')
    expect(last.permissions![0].tool_name).toBe('run_shell')
  })

  it('resolvePermission POSTs to /api/permission/{id} and marks card resolved', async () => {
    const fetchMock = vi.fn(async () => ({ ok: true, json: async () => ({ resolved: 'r1' }) }))
    vi.stubGlobal('fetch', fetchMock)
    const store = useChatStore()
    store.applyFrame({ type: 'answer_delta', session_id: 's', seq: 0, text: 'w' } as any)
    store.applyFrame({
      type: 'permission_asked', session_id: 's', seq: 1,
      request_id: 'r1', tool_name: 'run_shell', args_summary: 'x',
      reason: 'r', options: ['once', 'session', 'deny'],
    } as any)
    await store.resolvePermission('r1', 'allow', 'once')
    expect(fetchMock).toHaveBeenCalledWith('/api/permission/r1', expect.objectContaining({
      method: 'POST',
    }))
    const card = store.messages[store.messages.length - 1].permissions![0]
    expect(card.resolved).toBe('allow')
  })

  it('resolvePermission 404 → marks card resolved (future expired)', async () => {
    const fetchMock = vi.fn(async () => ({ ok: false, status: 404, statusText: 'Not Found' }))
    vi.stubGlobal('fetch', fetchMock)
    const store = useChatStore()
    store.applyFrame({ type: 'answer_delta', session_id: 's', seq: 0, text: 'w' } as any)
    store.applyFrame({
      type: 'permission_asked', session_id: 's', seq: 1,
      request_id: 'r2', tool_name: 'run_shell', args_summary: 'y',
      reason: 'r', options: ['once', 'session', 'deny'],
    } as any)
    await store.resolvePermission('r2', 'deny', 'once')
    const card = store.messages[store.messages.length - 1].permissions![0]
    // 404 = future 已失效，UI 仍标 resolved 收尾
    expect(card.resolved).toBe('deny')
  })

  it('resolvePermission 5xx → card NOT marked resolved (keep for retry)', async () => {
    const fetchMock = vi.fn(async () => ({ ok: false, status: 500, statusText: 'Internal Server Error' }))
    vi.stubGlobal('fetch', fetchMock)
    const store = useChatStore()
    store.applyFrame({ type: 'answer_delta', session_id: 's', seq: 0, text: 'w' } as any)
    store.applyFrame({
      type: 'permission_asked', session_id: 's', seq: 1,
      request_id: 'r3', tool_name: 'run_shell', args_summary: 'z',
      reason: 'r', options: ['once', 'session', 'deny'],
    } as any)
    await store.resolvePermission('r3', 'allow', 'once')
    const card = store.messages[store.messages.length - 1].permissions![0]
    // 5xx = 裁决提交失败，卡片保持未裁决状态，供用户重试
    expect(card.resolved).toBeUndefined()
  })
})
