import type { Frame } from '../frames'

// SSE 解析：从 fetch response stream 读 data: 行，逐帧回调。
export async function streamChat(
  body: { session_id?: string; text: string },
  onFrame: (f: Frame) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!resp.body) throw new Error('no response body')
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const lines = buf.split('\n')
    buf = lines.pop() ?? ''
    for (const line of lines) {
      if (line.startsWith('data: ')) {
        const payload = line.slice('data: '.length).trim()
        if (payload) onFrame(JSON.parse(payload) as Frame)
      }
    }
  }
}
