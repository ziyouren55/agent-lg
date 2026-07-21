<template>
  <div class="session-sidebar">
    <div class="sidebar-header">
      <h2>Sessions</h2>
      <button class="new-btn" @click="store.clearSession()">+ New</button>
    </div>
    <ul class="session-list">
      <li
        v-for="s in store.sessionList"
        :key="s.id"
        :class="['session-item', { active: s.id === store.currentSessionId }]"
        @click="store.switchSession(s.id)"
      >
        <span class="session-title">
          <span v-if="s.isStreaming" class="streaming-dot" title="运行中">●</span>
          {{ s.title }}
        </span>
        <span class="session-meta">{{ s.updated_at ? formatDate(s.updated_at) : '' }}</span>
      </li>
    </ul>
  </div>
</template>

<script setup lang="ts">
import { onMounted } from 'vue'
import { useChatStore } from '../stores/chat'

const store = useChatStore()

onMounted(() => {
  void store.loadSessionMetas()
})

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString()
  } catch {
    return ''
  }
}
</script>

<style scoped>
.session-sidebar {
  display: flex;
  flex-direction: column;
  width: 220px;
  min-width: 180px;
  background: #1e1e2e;
  border-right: 1px solid #333;
  height: 100%;
  overflow: hidden;
}

.sidebar-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 14px;
  border-bottom: 1px solid #333;
}

.sidebar-header h2 {
  margin: 0;
  font-size: 0.9rem;
  color: #ccc;
  font-weight: 600;
}

.new-btn {
  background: #313244;
  border: none;
  color: #cdd6f4;
  padding: 4px 8px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 0.8rem;
}

.new-btn:hover {
  background: #45475a;
}

.session-list {
  list-style: none;
  margin: 0;
  padding: 8px 0;
  overflow-y: auto;
  flex: 1;
}

.session-item {
  padding: 8px 14px;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 2px;
  border-radius: 4px;
  margin: 2px 6px;
}

.session-item:hover {
  background: #313244;
}

.session-item.active {
  background: #45475a;
}

.session-title {
  font-size: 0.85rem;
  color: #cdd6f4;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.session-meta {
  font-size: 0.7rem;
  color: #6c7086;
}

.streaming-dot {
  color: #a6e3a1;
  font-size: 0.6rem;
  margin-right: 4px;
  animation: pulse 1.5s infinite;
}

@keyframes pulse {
  0%,
  100% {
    opacity: 1;
  }
  50% {
    opacity: 0.3;
  }
}
</style>
