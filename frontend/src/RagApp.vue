<template>
  <div class="rag-layout">
    <header class="rag-header">
      <h1>RAG 检索</h1>
      <div class="search-row">
        <input
          v-model="query"
          class="query-box"
          placeholder="输入查询… (Enter 搜索)"
          :disabled="loading"
          @keydown.enter.prevent="doSearch"
        />
        <input
          v-model.number="topK"
          type="number"
          min="1"
          class="topk-box"
          placeholder="top_k"
          :disabled="loading"
        />
        <button class="search-btn" :disabled="loading || !query.trim()" @click="doSearch">
          {{ loading ? '…' : '搜索' }}
        </button>
      </div>
      <div v-if="error" class="error-box">{{ error }}</div>
    </header>

    <main class="results">
      <p v-if="searched && !loading && hits.length === 0 && !error" class="empty">
        未找到相关文档。
      </p>
      <div v-for="(hit, i) in hits" :key="i" class="hit-card">
        <div class="hit-head">
          <span class="hit-source">[{{ i + 1 }}] {{ hit.source }}</span>
          <span v-if="hit.section" class="hit-section"> · {{ hit.section }}</span>
          <span class="hit-score">score {{ hit.score.toFixed(4) }}</span>
        </div>
        <p class="hit-text">
          {{ expanded.has(i) || hit.text.length <= 300 ? hit.text : hit.text.slice(0, 300) + '…' }}
        </p>
        <button v-if="hit.text.length > 300" class="expand-btn" @click="toggle(i)">
          {{ expanded.has(i) ? '收起' : '展开' }}
        </button>
      </div>
    </main>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { searchRag, type RagSearchHit } from './rag/api'

const query = ref('')
const topK = ref<number | null>(null)
const hits = ref<RagSearchHit[]>([])
const loading = ref(false)
const error = ref<string | null>(null)
const searched = ref(false)
const expanded = ref<Set<number>>(new Set())

async function doSearch(): Promise<void> {
  const q = query.value.trim()
  if (!q || loading.value) return
  loading.value = true
  error.value = null
  expanded.value = new Set()
  try {
    const res = await searchRag(q, topK.value)
    hits.value = res.hits
    searched.value = true
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
    hits.value = []
  } finally {
    loading.value = false
  }
}

function toggle(i: number): void {
  const next = new Set(expanded.value)
  next.has(i) ? next.delete(i) : next.add(i)
  expanded.value = next
}
</script>

<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body, #app {
  height: 100%;
  background: #181825;
  color: #cdd6f4;
  font-family: system-ui, -apple-system, sans-serif;
}
</style>

<style scoped>
.rag-layout { max-width: 860px; margin: 0 auto; padding: 24px 20px; }
.rag-header h1 { font-size: 1.3rem; margin-bottom: 14px; color: #89b4fa; }
.search-row { display: flex; gap: 8px; }
.query-box {
  flex: 1; background: #313244; border: 1px solid #45475a; border-radius: 8px;
  color: #cdd6f4; font-size: 0.9rem; padding: 8px 12px; outline: none;
}
.query-box:focus { border-color: #89b4fa; }
.topk-box {
  width: 84px; background: #313244; border: 1px solid #45475a; border-radius: 8px;
  color: #cdd6f4; font-size: 0.9rem; padding: 8px 10px; outline: none;
}
.search-btn {
  background: #89b4fa; color: #1e1e2e; border: none; border-radius: 8px;
  padding: 8px 18px; font-weight: 600; cursor: pointer;
}
.search-btn:disabled { opacity: 0.4; cursor: not-allowed; }
.error-box { margin-top: 10px; color: #f38ba8; font-size: 0.85rem; }
.results { margin-top: 20px; display: flex; flex-direction: column; gap: 12px; }
.empty { color: #6c7086; }
.hit-card {
  background: #1e1e2e; border: 1px solid #313244; border-radius: 10px; padding: 12px 14px;
}
.hit-head { font-size: 0.85rem; margin-bottom: 6px; }
.hit-source { color: #a6e3a1; font-weight: 600; }
.hit-section { color: #94e2d5; }
.hit-score { color: #6c7086; float: right; }
.hit-text { font-size: 0.9rem; line-height: 1.5; white-space: pre-wrap; }
.expand-btn {
  margin-top: 6px; background: none; border: none; color: #89b4fa;
  cursor: pointer; font-size: 0.8rem; padding: 0;
}
</style>
