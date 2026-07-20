<template>
  <div class="permission-card">
    <div class="pc-header">
      <span class="pc-icon">🔐</span>
      <span class="pc-name">{{ tool_name }}</span>
      <span class="pc-badge">需要授权</span>
    </div>
    <div class="pc-reason">{{ reason }}</div>
    <div class="pc-args"><pre>{{ args_summary }}</pre></div>
    <div v-if="!resolved" class="pc-actions">
      <button class="pc-btn allow" @click="emitResolve('allow', 'once')">允许一次</button>
      <button class="pc-btn allow-session" @click="emitResolve('allow', 'session')">本会话允许</button>
      <button class="pc-btn deny" @click="emitResolve('deny', 'once')">拒绝</button>
    </div>
    <div v-else :class="['pc-resolved', resolved === 'allow' ? 'r-allow' : 'r-deny']">
      {{ resolved === 'allow' ? '✓ 已允许' : '✗ 已拒绝' }}
    </div>
  </div>
</template>

<script setup lang="ts">
defineProps<{
  request_id: string
  tool_name: string
  args_summary: string
  reason: string
  options: string[]
  resolved?: 'allow' | 'deny'
}>()
const emit = defineEmits<{
  (e: 'resolve', decision: 'allow' | 'deny', scope: 'once' | 'session'): void
}>()
function emitResolve(decision: 'allow' | 'deny', scope: 'once' | 'session'): void {
  emit('resolve', decision, scope)
}
</script>

<style scoped>
.permission-card {
  background: #1e1e2e;
  border-radius: 8px;
  padding: 10px 12px;
  margin-bottom: 6px;
  max-width: 75%;
  font-size: 0.82rem;
  border-left: 3px solid #f9e2af;
}
.pc-header { display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }
.pc-icon { color: #f9e2af; }
.pc-name { font-weight: 600; color: #cba6f7; }
.pc-badge { margin-left: auto; font-size: 0.72rem; padding: 1px 6px; border-radius: 10px; background: #f9e2af; color: #1e1e2e; }
.pc-reason { color: #a6adc8; margin-bottom: 4px; }
.pc-args { border-top: 1px solid #45475a; padding-top: 6px; }
.pc-args pre { margin: 0; white-space: pre-wrap; word-break: break-all; color: #bac2de; font-size: 0.78rem; }
.pc-actions { display: flex; gap: 8px; margin-top: 8px; }
.pc-btn { border: none; border-radius: 6px; padding: 4px 12px; cursor: pointer; font-size: 0.78rem; font-weight: 600; }
.pc-btn.allow { background: #a6e3a1; color: #1e1e2e; }
.pc-btn.allow-session { background: #89b4fa; color: #1e1e2e; }
.pc-btn.deny { background: #f38ba8; color: #1e1e2e; }
.pc-resolved { margin-top: 8px; font-size: 0.78rem; }
.r-allow { color: #a6e3a1; }
.r-deny { color: #f38ba8; }
</style>
