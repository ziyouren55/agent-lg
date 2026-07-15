import type { Frame } from '../frames'

export interface Attachment {
  ref: string
  mime: string
  filename?: string
}

/** Upload a file to /api/upload, returns the attachment ref metadata. */
export async function uploadFile(file: File): Promise<Attachment> {
  const form = new FormData()
  form.append('file', file)
  const resp = await fetch('/api/upload', { method: 'POST', body: form })
  if (!resp.ok) {
    let detail = resp.statusText
    try {
      const json = await resp.json() as { detail?: string }
      if (json.detail) detail = json.detail
    } catch { /* ignore parse errors */ }
    throw new Error(`Upload failed: ${detail}`)
  }
  return resp.json() as Promise<Attachment>
}

// SSE 解析：从 fetch response stream 读 data: 行，逐帧回调。
export async function streamChat(
  body: { session_id?: string; text: string; attachments?: Attachment[] },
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
