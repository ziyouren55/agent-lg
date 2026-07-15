// frontend/src/composables/useChat.test.ts
import { describe, it, expect, vi } from 'vitest'
import { streamChat, uploadFile } from './useChat'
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

  it('passes attachments in request body when provided', async () => {
    const frames: Frame[] = []
    const fetchMock = vi.fn(async () =>
      mockSseResponse(['data: {"type":"done","session_id":"s1","seq":0}']),
    )
    vi.stubGlobal('fetch', fetchMock)
    const attachments = [{ ref: 'r1', mime: 'image/png', filename: 'test.png' }]
    await streamChat({ text: 'q', attachments }, (f) => frames.push(f))
    const calls = fetchMock.mock.calls as unknown as Array<[string, RequestInit]>
    const body = JSON.parse(calls[0][1].body as string)
    expect(body.attachments).toEqual(attachments)
  })

  it('omits attachments key when not provided', async () => {
    const fetchMock = vi.fn(async () =>
      mockSseResponse(['data: {"type":"done","session_id":"s1","seq":0}']),
    )
    vi.stubGlobal('fetch', fetchMock)
    await streamChat({ text: 'q' }, () => {})
    const calls = fetchMock.mock.calls as unknown as Array<[string, RequestInit]>
    const body = JSON.parse(calls[0][1].body as string)
    expect(body.attachments).toBeUndefined()
  })
})

describe('uploadFile', () => {
  it('returns attachment ref on success', async () => {
    const attachment = { ref: 'ref-abc', mime: 'image/png', filename: 'photo.png' }
    vi.stubGlobal('fetch', vi.fn(async () =>
      new Response(JSON.stringify(attachment), { status: 200 }),
    ))
    const result = await uploadFile(new File(['data'], 'photo.png', { type: 'image/png' }))
    expect(result).toEqual(attachment)
  })

  it('throws on non-2xx response with detail', async () => {
    vi.stubGlobal('fetch', vi.fn(async () =>
      new Response(JSON.stringify({ detail: 'unsupported type' }), { status: 400 }),
    ))
    await expect(
      uploadFile(new File(['data'], 'bad.exe', { type: 'application/octet-stream' })),
    ).rejects.toThrow('unsupported type')
  })

  it('throws on non-2xx response with statusText fallback', async () => {
    vi.stubGlobal('fetch', vi.fn(async () =>
      new Response('', { status: 500, statusText: 'Internal Server Error' }),
    ))
    await expect(
      uploadFile(new File(['data'], 'x.png', { type: 'image/png' })),
    ).rejects.toThrow('Internal Server Error')
  })
})
