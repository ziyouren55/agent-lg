<template>
  <div class="app-layout">
    <SessionSidebar class="sidebar" />
    <div class="main-panel">
      <MessageList class="message-area" />
      <div class="input-area" @dragover.prevent @drop.prevent="onDrop">
        <div v-if="pendingAttachments.length > 0" class="attachment-list">
          <span
            v-for="(att, i) in pendingAttachments"
            :key="att.ref"
            class="attachment-chip"
          >
            {{ att.filename ?? att.ref }}
            <button class="chip-remove" @click="removeAttachment(i)">×</button>
          </span>
        </div>
        <div v-if="uploadError" class="upload-error">{{ uploadError }}</div>
        <div class="input-row">
          <!-- hidden file input -->
          <input
            ref="fileInputEl"
            type="file"
            accept="image/*,application/pdf"
            multiple
            style="display: none"
            @change="onFileChange"
          />
          <button
            class="attach-btn"
            :disabled="store.isStreaming || isUploading"
            title="Attach image or PDF"
            @click="fileInputEl?.click()"
          >
            {{ isUploading ? '⏳' : '📎' }}
          </button>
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
            :disabled="store.isStreaming || (!draft.trim() && pendingAttachments.length === 0)"
            @click="submit"
          >
            {{ store.isStreaming ? '…' : 'Send' }}
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import SessionSidebar from './components/SessionSidebar.vue'
import MessageList from './components/MessageList.vue'
import { useChatStore } from './stores/chat'
import { uploadFile } from './composables/useChat'
import type { Attachment } from './composables/useChat'

const store = useChatStore()
const draft = ref('')
const inputEl = ref<HTMLTextAreaElement | null>(null)
const fileInputEl = ref<HTMLInputElement | null>(null)
const pendingAttachments = ref<Attachment[]>([])
const isUploading = ref(false)
const uploadError = ref<string | null>(null)

async function submit(): Promise<void> {
  const text = draft.value.trim()
  if ((!text && pendingAttachments.value.length === 0) || store.isStreaming) return
  const attachments = pendingAttachments.value.length > 0 ? [...pendingAttachments.value] : undefined
  draft.value = ''
  pendingAttachments.value = []
  uploadError.value = null
  resetResize()
  await store.send(text, attachments)
}

async function handleFiles(files: FileList | File[]): Promise<void> {
  uploadError.value = null
  isUploading.value = true
  try {
    const results = await Promise.allSettled(
      Array.from(files).map((f) => uploadFile(f)),
    )
    for (const r of results) {
      if (r.status === 'fulfilled') {
        pendingAttachments.value.push(r.value)
      } else {
        uploadError.value = r.reason instanceof Error ? r.reason.message : String(r.reason)
      }
    }
  } finally {
    isUploading.value = false
    // reset so re-selecting same file fires change event again
    if (fileInputEl.value) fileInputEl.value.value = ''
  }
}

function onFileChange(evt: Event): void {
  const input = evt.target as HTMLInputElement
  if (input.files && input.files.length > 0) {
    void handleFiles(input.files)
  }
}

function onDrop(evt: DragEvent): void {
  if (evt.dataTransfer?.files && evt.dataTransfer.files.length > 0) {
    void handleFiles(evt.dataTransfer.files)
  }
}

function removeAttachment(index: number): void {
  pendingAttachments.value.splice(index, 1)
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
  flex-direction: column;
  gap: 6px;
  padding: 12px 16px;
  border-top: 1px solid #333;
  background: #1e1e2e;
}

.input-row {
  display: flex;
  gap: 8px;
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

.attach-btn {
  background: #313244;
  color: #cdd6f4;
  border: 1px solid #45475a;
  border-radius: 8px;
  padding: 0 10px;
  font-size: 1rem;
  height: 38px;
  cursor: pointer;
  flex-shrink: 0;
}

.attach-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.attach-btn:not(:disabled):hover {
  border-color: #89b4fa;
}

.attachment-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.attachment-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  background: #313244;
  border: 1px solid #45475a;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 0.8rem;
  color: #a6e3a1;
  max-width: 200px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chip-remove {
  background: none;
  border: none;
  color: #6c7086;
  cursor: pointer;
  font-size: 1rem;
  padding: 0;
  line-height: 1;
  flex-shrink: 0;
}

.chip-remove:hover {
  color: #f38ba8;
}

.upload-error {
  font-size: 0.8rem;
  color: #f38ba8;
  padding: 0 2px;
}
</style>
