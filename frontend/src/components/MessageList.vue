<template>
  <div class="message-list" ref="listEl">
    <div v-if="store.messages.length === 0" class="empty-state">
      Start a conversation...
    </div>
    <div
      v-for="msg in store.messages"
      :key="msg.id"
      :class="['message', msg.role === 'user' ? 'user-message' : 'assistant-message']"
    >
      <!-- User bubble -->
      <template v-if="msg.role === 'user'">
        <div class="bubble user-bubble">{{ msg.text }}</div>
      </template>

      <!-- Assistant message: tool calls + markdown -->
      <template v-else>
        <!-- Tool call cards -->
        <div
          v-for="card in (msg.toolCalls ?? [])"
          :key="card.tool_call_id"
          class="tool-card"
        >
          <div class="tool-card-header">
            <span class="tool-icon">⚙</span>
            <span class="tool-name">{{ card.name }}</span>
            <span
              v-if="card.result"
              :class="['tool-status', card.result.status === 'ok' ? 'status-ok' : 'status-error']"
            >{{ card.result.status }}</span>
          </div>
          <div class="tool-summary">{{ card.summary }}</div>
          <div v-if="card.result" class="tool-result">
            <pre>{{ card.result.content.slice(0, 400) }}{{ card.result.content.length > 400 ? '…' : '' }}</pre>
          </div>
        </div>

        <!-- Markdown answer -->
        <div
          v-if="msg.markdown"
          class="bubble assistant-bubble markdown-body"
          v-html="renderMarkdown(msg.markdown)"
        />
      </template>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, watch, nextTick } from 'vue'
import MarkdownIt from 'markdown-it'
import { useChatStore } from '../stores/chat'

const store = useChatStore()
const listEl = ref<HTMLElement | null>(null)
const md = new MarkdownIt({ html: false, linkify: true, typographer: true })

function renderMarkdown(text: string): string {
  return md.render(text)
}

// Auto-scroll to bottom when messages change
watch(
  () => store.messages,
  async () => {
    await nextTick()
    if (listEl.value) {
      listEl.value.scrollTop = listEl.value.scrollHeight
    }
  },
  { deep: true },
)
</script>

<style scoped>
.message-list {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.empty-state {
  text-align: center;
  color: #6c7086;
  margin-top: 40px;
  font-size: 0.9rem;
}

.message {
  display: flex;
  flex-direction: column;
}

.user-message {
  align-items: flex-end;
}

.assistant-message {
  align-items: flex-start;
}

.bubble {
  max-width: 75%;
  padding: 10px 14px;
  border-radius: 12px;
  font-size: 0.9rem;
  line-height: 1.5;
  word-break: break-word;
}

.user-bubble {
  background: #89b4fa;
  color: #1e1e2e;
  border-bottom-right-radius: 4px;
}

.assistant-bubble {
  background: #313244;
  color: #cdd6f4;
  border-bottom-left-radius: 4px;
}

.tool-card {
  background: #1e1e2e;
  border: 1px solid #45475a;
  border-radius: 8px;
  padding: 8px 12px;
  margin-bottom: 6px;
  max-width: 75%;
  font-size: 0.82rem;
}

.tool-card-header {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}

.tool-icon {
  color: #f38ba8;
}

.tool-name {
  font-weight: 600;
  color: #cba6f7;
}

.tool-status {
  margin-left: auto;
  font-size: 0.75rem;
  padding: 1px 6px;
  border-radius: 10px;
}

.status-ok {
  background: #a6e3a1;
  color: #1e1e2e;
}

.status-error {
  background: #f38ba8;
  color: #1e1e2e;
}

.tool-summary {
  color: #a6adc8;
  font-size: 0.8rem;
}

.tool-result {
  margin-top: 6px;
  border-top: 1px solid #45475a;
  padding-top: 6px;
}

.tool-result pre {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-all;
  color: #bac2de;
  font-size: 0.78rem;
}

/* Markdown body reset for assistant bubble */
.markdown-body :deep(p) {
  margin: 0 0 8px;
}

.markdown-body :deep(p:last-child) {
  margin-bottom: 0;
}

.markdown-body :deep(code) {
  background: #1e1e2e;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 0.85em;
}

.markdown-body :deep(pre) {
  background: #1e1e2e;
  padding: 10px;
  border-radius: 6px;
  overflow-x: auto;
  font-size: 0.82rem;
}

.markdown-body :deep(pre code) {
  background: none;
  padding: 0;
}

.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  padding-left: 20px;
  margin: 4px 0;
}
</style>
