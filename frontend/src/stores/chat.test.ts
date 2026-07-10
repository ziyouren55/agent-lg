// frontend/src/stores/chat.test.ts
import { setActivePinia, createPinia } from 'pinia'
import { describe, it, expect, beforeEach } from 'vitest'
import { useChatStore } from './chat'
import type { Frame } from '../frames'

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
