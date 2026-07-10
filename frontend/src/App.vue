<template>
  <div class="app-layout">
    <SessionSidebar class="sidebar" />
    <div class="main-panel">
      <MessageList class="message-area" />
      <div class="input-area">
        <textarea
          ref="inputEl"
          v-model="draft"
          class="input-box"
          placeholder="Message… (Enter to send, Shift+Enter for newline)"
          rows="1"
          :disabled="store.isStreaming"
          @keydown.enter.exact.prevent="submit"
          @input="autoResize"
        />
        <button
          class="send-btn"
          :disabled="store.isStreaming || !draft.trim()"
          @click="submit"
        >
          {{ store.isStreaming ? '…' : 'Send' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import SessionSidebar from './components/SessionSidebar.vue'
import MessageList from './components/MessageList.vue'
import { useChatStore } from './stores/chat'

const store = useChatStore()
const draft = ref('')
const inputEl = ref<HTMLTextAreaElement | null>(null)

async function submit(): Promise<void> {
  const text = draft.value.trim()
  if (!text || store.isStreaming) return
  draft.value = ''
  resetResize()
  await store.send(text)
}

function autoResize(): void {
  const el = inputEl.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 200) + 'px'
}

function resetResize(): void {
  const el = inputEl.value
  if (!el) return
  el.style.height = 'auto'
}
</script>

<style>
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}

html, body, #app {
  height: 100%;
  background: #181825;
  color: #cdd6f4;
  font-family: system-ui, -apple-system, sans-serif;
}
</style>

<style scoped>
.app-layout {
  display: flex;
  height: 100vh;
  overflow: hidden;
}

.sidebar {
  flex-shrink: 0;
}

.main-panel {
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.message-area {
  flex: 1;
  overflow-y: auto;
}

.input-area {
  display: flex;
  gap: 8px;
  padding: 12px 16px;
  border-top: 1px solid #333;
  background: #1e1e2e;
  align-items: flex-end;
}

.input-box {
  flex: 1;
  background: #313244;
  border: 1px solid #45475a;
  border-radius: 8px;
  color: #cdd6f4;
  font-size: 0.9rem;
  padding: 8px 12px;
  resize: none;
  outline: none;
  line-height: 1.5;
  min-height: 38px;
  max-height: 200px;
  overflow-y: auto;
}

.input-box:focus {
  border-color: #89b4fa;
}

.input-box:disabled {
  opacity: 0.5;
}

.send-btn {
  background: #89b4fa;
  color: #1e1e2e;
  border: none;
  border-radius: 8px;
  padding: 8px 18px;
  font-weight: 600;
  cursor: pointer;
  font-size: 0.9rem;
  height: 38px;
  white-space: nowrap;
}

.send-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.send-btn:not(:disabled):hover {
  background: #b4d0fa;
}
</style>
