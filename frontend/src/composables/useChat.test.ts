// frontend/src/composables/useChat.test.ts
import { describe, it, expect, vi } from 'vitest'
import { streamChat } from './useChat'
import type { Frame } from '../frames'

function mockSseResponse(lines: string[]): Response {
  const body = lines.join('\n') + '\n'
  const stream = new ReadableStream({
    start(c) { c.enqueue(new TextEncoder().encode(body)); c.close() },
  })
  return new Response(stream, { status: 200 })
}

describe('streamChat', () => {
  it('parses data: frames and invokes onFrame', async () => {
    const frames: Frame[] = []
    vi.stubGlobal('fetch', vi.fn(async () =>
      mockSseResponse([
        'data: {"type":"answer_delta","session_id":"s1","seq":0,"text":"hi"}',
        'data: {"type":"done","session_id":"s1","seq":1}',
      ]),
    ))
    await streamChat({ text: 'q' }, (f) => frames.push(f))
    expect(frames.map((f) => f.type)).toEqual(['answer_delta', 'done'])
  })
})
