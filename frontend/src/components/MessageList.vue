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

      <!-- Assistant message: tool call cards (inline in order) + markdown -->
      <template v-else>
        <!-- Tool call cards (includes spawn_subagent with nested subagent steps) -->
        <ToolCallCard
          v-for="card in (msg.toolCalls ?? [])"
          :key="card.tool_call_id"
          :name="card.name"
          :summary="card.summary"
          :result="card.result"
          :steps="card.steps"
        />

        <!-- Permission approval cards (inline) -->
        <PermissionCard
          v-for="card in (msg.permissions ?? [])"
          :key="card.request_id"
          :request_id="card.request_id"
          :tool_name="card.tool_name"
          :args_summary="card.args_summary"
          :reason="card.reason"
          :options="card.options"
          :resolved="card.resolved"
          @resolve="(d, s) => store.resolvePermission(card.request_id, d, s)"
        />

        <!-- Markdown answer (may be empty string for pure tool-call messages) -->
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
import ToolCallCard from './ToolCallCard.vue'
import PermissionCard from './PermissionCard.vue'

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
