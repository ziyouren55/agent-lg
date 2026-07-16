// frontend/src/rag/api.ts
// RAG 检索 API 封装。独立于 chat 的 composables/useChat —— 零共享。
export interface RagSearchHit {
  source: string
  section: string
  text: string
  score: number
}

export interface RagSearchResponse {
  query: string
  hits: RagSearchHit[]
}

export async function searchRag(
  query: string,
  topK: number | null,
): Promise<RagSearchResponse> {
  const body: { query: string; top_k?: number } = { query }
  if (topK != null) body.top_k = topK
  const resp = await fetch('/api/rag/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!resp.ok) {
    let detail = `请求失败 (${resp.status})`
    try {
      const err = await resp.json()
      if (err?.detail) detail = err.detail
    } catch {
      /* 非 JSON 错误体,用默认 detail */
    }
    throw new Error(detail)
  }
  return (await resp.json()) as RagSearchResponse
}
