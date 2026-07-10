<template>
  <div :class="['tool-call-card', resultStatusClass]">
    <!-- Header: tool name + status badge -->
    <div class="tcc-header" @click="toggleExpanded">
      <span class="tcc-icon">⚙</span>
      <span class="tcc-name">{{ name }}</span>
      <span v-if="result" :class="['tcc-status', result.status === 'ok' ? 'status-ok' : 'status-error']">
        {{ result.status }}
      </span>
      <span v-else class="tcc-status status-pending">running…</span>
      <span class="tcc-chevron">{{ expanded ? '▾' : '▸' }}</span>
    </div>

    <!-- Summary line (always visible) -->
    <div class="tcc-summary">{{ summary }}</div>

    <!-- Result content (collapsible) -->
    <div v-if="result && expanded" class="tcc-result">
      <pre>{{ truncated }}</pre>
    </div>

    <!-- Subagent steps (for spawn_subagent cards) -->
    <div v-if="steps && steps.length > 0" class="tcc-subagent-steps">
      <SubagentCard
        v-for="(step, idx) in steps"
        :key="idx"
        :step="step"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue'
import type { ToolCallCard, SubagentStep } from '../stores/chat'
import SubagentCard from './SubagentCard.vue'

const props = defineProps<{
  name: string
  summary: string
  result?: ToolCallCard['result']
  steps?: SubagentStep[]
}>()

const expanded = ref(false)

function toggleExpanded() {
  if (props.result) expanded.value = !expanded.value
}

const resultStatusClass = computed(() => {
  if (!props.result) return 'card-pending'
  return props.result.status === 'ok' ? 'card-ok' : 'card-error'
})

const truncated = computed(() => {
  if (!props.result) return ''
  const c = props.result.content
  return c.length > 600 ? c.slice(0, 600) + '…' : c
})
</script>

<style scoped>
.tool-call-card {
  background: #1e1e2e;
  border-radius: 8px;
  padding: 8px 12px;
  margin-bottom: 6px;
  max-width: 75%;
  font-size: 0.82rem;
  border-left: 3px solid #45475a;
}

.card-ok {
  border-left-color: #a6e3a1;
}

.card-error {
  border-left-color: #f38ba8;
}

.card-pending {
  border-left-color: #fab387;
}

.tcc-header {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  user-select: none;
  margin-bottom: 4px;
}

.tcc-icon {
  color: #f38ba8;
}

.tcc-name {
  font-weight: 600;
  color: #cba6f7;
}

.tcc-status {
  margin-left: auto;
  font-size: 0.72rem;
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

.status-pending {
  background: #45475a;
  color: #a6adc8;
}

.tcc-chevron {
  font-size: 0.75rem;
  color: #6c7086;
}

.tcc-summary {
  color: #a6adc8;
  font-size: 0.8rem;
}

.tcc-result {
  margin-top: 6px;
  border-top: 1px solid #45475a;
  padding-top: 6px;
}

.tcc-result pre {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-all;
  color: #bac2de;
  font-size: 0.78rem;
}

.tcc-subagent-steps {
  margin-top: 6px;
  padding-left: 8px;
  border-left: 2px solid #313244;
}
</style>
