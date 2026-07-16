// frontend/src/rag/api.test.ts
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { searchRag } from './api'

describe('searchRag', () => {
  beforeEach(() => { vi.restoreAllMocks() })

  it('POSTs query and parses hits', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        query: 'apples',
        hits: [{ source: 'a.md', section: 'Intro', text: 'body', score: 0.1 }],
      }),
    })
    vi.stubGlobal('fetch', fetchMock)

    const res = await searchRag('apples', null)
    expect(res.hits).toHaveLength(1)
    expect(res.hits[0].source).toBe('a.md')

    const [url, opts] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/rag/search')
    expect(JSON.parse(opts.body as string)).toEqual({ query: 'apples' })
  })

  it('includes top_k when provided', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true, json: async () => ({ query: 'q', hits: [] }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await searchRag('q', 3)
    const [, opts] = fetchMock.mock.calls[0]
    expect(JSON.parse(opts.body as string)).toEqual({ query: 'q', top_k: 3 })
  })

  it('throws with detail on non-ok', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false, status: 503,
      json: async () => ({ detail: 'RAG 检索失败: chroma missing' }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await expect(searchRag('q', null)).rejects.toThrow('chroma missing')
  })
})
