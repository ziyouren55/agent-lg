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
    store.ensureSession('s'); store.currentSessionId = 's'
    const frames: Frame[] = [
      { type: 'tool_call', session_id: 's', seq: 0, tool_call_id: 'p1', name: 'spawn_subagent', summary: 'spawn_subagent(...)' },
      { type: 'subagent', session_id: 's', seq: 1, phase: 'start', agent_name: 'researcher', task_id: 't1', parent_tool_call_id: 'p1', steps: null, tool_calls: null, duration: null, tool_name: null },
      { type: 'subagent', session_id: 's', seq: 2, phase: 'end', agent_name: 'researcher', task_id: 't1', parent_tool_call_id: 'p1', steps: 3, tool_calls: 2, duration: 1.2, tool_name: null },
    ]
    frames.forEach((f) => store.applyFrame('s', f))
    const card = store.findSubagentCard('s', 'p1')
    expect(card).toBeTruthy()
    expect(card!.steps!.length).toBe(2) // start + end
  })

  it('applyFrame creates assistant message with tool_call card for spawn_subagent', () => {
    const store = useChatStore()
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'tool_call', session_id: 's', seq: 0, tool_call_id: 'tc1', name: 'spawn_subagent', summary: 'spawn_subagent(task=foo)' })
    expect(store.messages).toHaveLength(1)
    expect(store.messages[0].toolCalls).toHaveLength(1)
    expect(store.messages[0].toolCalls![0].steps).toEqual([])
  })

  it('applyFrame attaches tool_result to existing tool_call card', () => {
    const store = useChatStore()
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'tool_call', session_id: 's', seq: 0, tool_call_id: 'tc2', name: 'bash', summary: 'bash(cmd=ls)' })
    store.applyFrame('s', { type: 'tool_result', session_id: 's', seq: 1, tool_call_id: 'tc2', name: 'bash', content: 'file.txt', status: 'ok' })
    const msg = store.messages[0]
    expect(msg.toolCalls![0].result).toEqual({ content: 'file.txt', status: 'ok' })
  })

  it('applyFrame accumulates answer_delta into assistant message', () => {
    const store = useChatStore()
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'answer_delta', session_id: 's', seq: 0, text: 'Hello' })
    store.applyFrame('s', { type: 'answer_delta', session_id: 's', seq: 1, text: ' world' })
    expect(store.messages).toHaveLength(1)
    expect(store.messages[0].markdown).toBe('Hello world')
  })

  it('findSubagentCard returns undefined for unknown id', () => {
    const store = useChatStore()
    store.ensureSession('s'); store.currentSessionId = 's'
    expect(store.findSubagentCard('s', 'nonexistent')).toBeUndefined()
  })

  it('subagent frame without parent_tool_call_id is silently ignored', () => {
    const store = useChatStore()
    store.ensureSession('s'); store.currentSessionId = 's'
    // Should not throw
    store.applyFrame('s', { type: 'subagent', session_id: 's', seq: 0, phase: 'start', agent_name: 'x', task_id: 't1', parent_tool_call_id: null, steps: null, tool_calls: null, duration: null, tool_name: null })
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
    store.ensureSession('s1'); store.currentSessionId = 's1'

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
    // guard 先于 _ensureCurrent:空发送不得建垃圾临时会话污染 Map/侧边栏
    expect(store.sessions.size).toBe(0)
    expect(store.currentSessionId).toBeNull()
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
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'answer_delta', session_id: 's', seq: 0, text: 'working' } as any)
    store.applyFrame('s', {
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
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'answer_delta', session_id: 's', seq: 0, text: 'w' } as any)
    store.applyFrame('s', {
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
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'answer_delta', session_id: 's', seq: 0, text: 'w' } as any)
    store.applyFrame('s', {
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
    store.ensureSession('s'); store.currentSessionId = 's'
    store.applyFrame('s', { type: 'answer_delta', session_id: 's', seq: 0, text: 'w' } as any)
    store.applyFrame('s', {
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

describe('multi-session behavior', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify([]), { status: 200 })))
  })

  it('two sessions send concurrently without state leaking', async () => {
    const store = useChatStore()
    // fake streamChat: 推一个 answer_delta 就"挂住"不结束(不发 done)
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(
      async (body: any, onFrame: (f: Frame) => void) => {
        onFrame({ type: 'answer_delta', session_id: body.session_id ?? 'x', seq: 0, text: body.text })
        // 不发 done —— 模拟仍在跑
      },
    )
    // 会话 A:临时 id
    await store.send('task-A')
    const idA = store.currentSessionId!
    // 新建会话 B
    store.clearSession()
    await store.send('task-B')
    const idB = store.currentSessionId!
    expect(idA).not.toBe(idB)
    // A 的 delta 不串进 B
    const aMsgs = store.sessions.get(idA)!.messages
    const bMsgs = store.sessions.get(idB)!.messages
    expect(aMsgs.some((m) => m.markdown === 'task-A')).toBe(true)
    expect(bMsgs.some((m) => m.markdown === 'task-A')).toBe(false)
  })

  it('switchSession does not abort a running stream', async () => {
    const store = useChatStore()
    let capturedSignal: AbortSignal | null = null
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(
      async (_body: any, _onFrame: any, signal?: AbortSignal) => {
        capturedSignal = signal ?? null
        // 挂住不结束
        await new Promise(() => {})
      },
    )
    void store.send('running')
    await Promise.resolve()  // 让 send 跑到 streamChat 调用
    const idA = store.currentSessionId!
    expect(store.sessions.get(idA)!.isStreaming).toBe(true)
    // 切到新会话
    store.clearSession()
    store.ensureSession('other'); store.currentSessionId = 'other'
    // A 未被 abort
    expect(capturedSignal!.aborted).toBe(false)
    expect(store.sessions.get(idA)!.isStreaming).toBe(true)
  })

  it('done frame rekeys temp id to real id', async () => {
    const store = useChatStore()
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(
      async (_body: any, onFrame: (f: Frame) => void) => {
        onFrame({ type: 'answer_delta', session_id: 'real-1', seq: 0, text: 'hi' })
        onFrame({ type: 'done', session_id: 'real-1', seq: 1 })
      },
    )
    await store.send('go')
    // rekey 后:临时 id 没了,real-1 在,currentSessionId 迁到 real-1
    expect(store.currentSessionId).toBe('real-1')
    expect(store.sessions.has('real-1')).toBe(true)
    const tempKeys = [...store.sessions.keys()].filter((k) => k.startsWith('draft-'))
    expect(tempKeys).toHaveLength(0)
    expect(store.sessions.get('real-1')!.messages.some((m) => m.markdown === 'hi')).toBe(true)
    expect(store.sessions.get('real-1')!.isStreaming).toBe(false)
  })

  it('done rekey does not yank view when user switched away', async () => {
    const store = useChatStore()
    let release: (() => void) | null = null
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(
      async (_body: any, onFrame: (f: Frame) => void) => {
        onFrame({ type: 'answer_delta', session_id: 'real-2', seq: 0, text: 'x' })
        await new Promise<void>((r) => { release = () => { onFrame({ type: 'done', session_id: 'real-2', seq: 1 }); r() } })
      },
    )
    const sendPromise = store.send('go')
    await Promise.resolve()
    const tempId = store.currentSessionId!
    // 用户切走到别的会话
    store.ensureSession('elsewhere'); store.currentSessionId = 'elsewhere'
    // 现在 done 到达
    release!()
    await sendPromise  // 等 send 完整跑完(含 finally),再断言 isStreaming 清理
    // rekey 发生但视图不被拽回
    expect(store.sessions.has('real-2')).toBe(true)
    expect(store.sessions.has(tempId)).toBe(false)
    expect(store.currentSessionId).toBe('elsewhere')
    // finally 用 resolvedId(rekey 后真 id)清 isStreaming —— 即使用户已切走,
    // 也必须清对 rekeyed 条目而非当前视图条目(闭包+finally 契约命门)
    expect(store.sessions.get('real-2')!.isStreaming).toBe(false)
    expect(store.sessions.get('real-2')!.abortController).toBeNull()
  })

  it('switch back to a running session preserves in-flight messages', async () => {
    const store = useChatStore()
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(
      async (_body: any, onFrame: (f: Frame) => void) => {
        onFrame({ type: 'answer_delta', session_id: 'x', seq: 0, text: 'partial' })
        await new Promise(() => {})  // 挂住
      },
    )
    void store.send('go')
    await Promise.resolve()
    const idA = store.currentSessionId!
    store.ensureSession('b'); store.currentSessionId = 'b'
    // 切回 A —— 不重放 archive,直接用内存态
    await store.switchSession(idA)
    expect(store.messages.some((m) => m.markdown === 'partial')).toBe(true)
    expect(store.isStreaming).toBe(true)
  })

  it('switchSession to unknown (archive) session loads and replays', async () => {
    const store = useChatStore()
    const frames: Frame[] = [
      { type: 'user', session_id: 'arch-1', seq: 0, text: 'old q' } as Frame,
      { type: 'answer_end', session_id: 'arch-1', seq: 1, markdown: 'old a' } as Frame,
    ]
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url.includes('/api/sessions/arch-1')) {
        return new Response(JSON.stringify({ session_id: 'arch-1', frames }), { status: 200 })
      }
      return new Response(JSON.stringify([]), { status: 200 })
    }))
    await store.switchSession('arch-1')
    expect(store.currentSessionId).toBe('arch-1')
    expect(store.sessions.has('arch-1')).toBe(true)
    expect(store.messages.some((m) => m.text === 'old q')).toBe(true)
    expect(store.messages.some((m) => m.markdown === 'old a')).toBe(true)
  })
})

describe('per-session draft & attachments', () => {
  beforeEach(() => { setActivePinia(createPinia()) })

  it('draft is isolated per session and survives switching', () => {
    const store = useChatStore()
    store.setDraft('draft for A')          // null → 建临时会话
    const idA = store.currentSessionId!
    expect(store.currentDraft).toBe('draft for A')
    // 新建 B
    store.clearSession()
    store.setDraft('draft for B')
    const idB = store.currentSessionId!
    expect(idA).not.toBe(idB)
    expect(store.currentDraft).toBe('draft for B')
    // 切回 A
    store.currentSessionId = idA
    expect(store.currentDraft).toBe('draft for A')
  })

  it('setDraft on null session creates a temp session', () => {
    const store = useChatStore()
    expect(store.currentSessionId).toBeNull()
    store.setDraft('x')
    expect(store.currentSessionId).not.toBeNull()
    expect(store.currentSessionId!.startsWith('draft-')).toBe(true)
  })

  it('attachments are per-session', () => {
    const store = useChatStore()
    store.setDraft('')  // 建会话
    const idA = store.currentSessionId!
    store.addAttachments([{ ref: 'r1', mime: 'image/png' }])
    expect(store.currentAttachments).toHaveLength(1)
    store.clearSession()
    store.setDraft('')
    expect(store.currentAttachments).toHaveLength(0)  // B 独立
    store.currentSessionId = idA
    expect(store.currentAttachments).toHaveLength(1)  // A 还在
  })

  it('currentDraft is empty string when no current session', () => {
    const store = useChatStore()
    expect(store.currentDraft).toBe('')
    expect(store.currentAttachments).toEqual([])
  })
})

describe('sessionList merge', () => {
  beforeEach(() => { setActivePinia(createPinia()) })

  it('merges archive metas and active map sessions, dedup by id', () => {
    const store = useChatStore()
    store.sessionMetas = [
      { thread_id: 'real-1', title: 'Archived One', updated_at: '2026-07-20T10:00:00Z', part_count: 4 },
      { thread_id: 'real-2', title: 'Archived Two', updated_at: '2026-07-20T09:00:00Z', part_count: 2 },
    ]
    // real-1 也在 Map 且在跑
    const st = store.ensureSession('real-1'); st.isStreaming = true
    // 临时新会话(未 archive)
    const tmp = store.ensureSession('draft-9')
    tmp.messages.push({ id: 'u1', role: 'user', text: 'brand new task here' })
    const list = store.sessionList
    const ids = list.map((x) => x.id)
    expect(ids).toContain('real-1')
    expect(ids).toContain('real-2')
    expect(ids).toContain('draft-9')
    // 去重:real-1 只出现一次
    expect(ids.filter((i) => i === 'real-1')).toHaveLength(1)
    // real-1 活跃态来自 Map
    expect(list.find((x) => x.id === 'real-1')!.isStreaming).toBe(true)
    // 临时会话 title 取首条 user 消息前缀
    expect(list.find((x) => x.id === 'draft-9')!.title.length).toBeGreaterThan(0)
  })

  it('archive-only session is not marked streaming', () => {
    const store = useChatStore()
    store.sessionMetas = [{ thread_id: 'a', title: 'A', updated_at: '2026-07-20T10:00:00Z', part_count: 1 }]
    const list = store.sessionList
    expect(list.find((x) => x.id === 'a')!.isStreaming).toBe(false)
  })

  it('after send→rekey→loadSessionMetas refresh, the session appears exactly once', async () => {
    // 端到端锁住 rekey+刷新去重契约:done 回填真 id 后 loadSessionMetas 拉回
    // 含该真 id 的 archive 列表,Map(真 id)与 archive(真 id)不得在 sessionList 双列。
    const store = useChatStore()
    // /api/sessions 返回含 real-7 的 archive(模拟 done 后落盘再刷新)
    vi.stubGlobal('fetch', vi.fn(async () =>
      new Response(
        JSON.stringify([{ thread_id: 'real-7', title: 'Persisted', updated_at: '2026-07-20T11:00:00Z', part_count: 2 }]),
        { status: 200 },
      ),
    ))
    vi.spyOn(useChatModule, 'streamChat').mockImplementation(
      async (_body: any, onFrame: (f: Frame) => void) => {
        onFrame({ type: 'answer_delta', session_id: 'real-7', seq: 0, text: 'hi' })
        onFrame({ type: 'done', session_id: 'real-7', seq: 1 })
      },
    )
    await store.send('go')
    // loadSessionMetas 是 fire-and-forget,await 微任务让其 fetch 落地
    await Promise.resolve(); await Promise.resolve()
    const ids = store.sessionList.map((x) => x.id)
    expect(ids.filter((i) => i === 'real-7')).toHaveLength(1)  // Map(真id)优先,archive 同 id 去重
    expect(ids.filter((i) => i.startsWith('draft-'))).toHaveLength(0)  // 临时 id 已 rekey 删除
  })
})

describe('per-session store structure', () => {
  beforeEach(() => { setActivePinia(createPinia()) })

  it('ensureSession creates an empty session entry', () => {
    const store = useChatStore()
    const st = store.ensureSession('sess-a')
    expect(st.messages).toEqual([])
    expect(st.isStreaming).toBe(false)
    expect(st.abortController).toBeNull()
    expect(st.draft).toBe('')
    expect(st.pendingAttachments).toEqual([])
  })

  it('messages computed reflects current session only', () => {
    const store = useChatStore()
    store.ensureSession('a')
    store.ensureSession('b')
    store.applyFrame('a', { type: 'answer_delta', session_id: 'a', seq: 0, text: 'in-a' })
    store.applyFrame('b', { type: 'answer_delta', session_id: 'b', seq: 0, text: 'in-b' })
    store.currentSessionId = 'a'
    expect(store.messages).toHaveLength(1)
    expect(store.messages[0].markdown).toBe('in-a')
    store.currentSessionId = 'b'
    expect(store.messages[0].markdown).toBe('in-b')
  })

  it('messages computed is empty when no current session', () => {
    const store = useChatStore()
    expect(store.messages).toEqual([])
    expect(store.isStreaming).toBe(false)
  })

  it('applyFrame writes to the target session, not the current view', () => {
    const store = useChatStore()
    store.ensureSession('a'); store.ensureSession('b')
    store.currentSessionId = 'b'  // 视图在 b
    store.applyFrame('a', { type: 'answer_delta', session_id: 'a', seq: 0, text: 'bg' })  // 写 a
    expect(store.sessions.get('a')!.messages[0].markdown).toBe('bg')
    expect(store.sessions.get('b')!.messages).toHaveLength(0)
  })
})
