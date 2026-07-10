<template>
  <div :class="['subagent-card', phaseClass]">
    <span class="sa-icon">{{ phaseIcon }}</span>
    <span class="sa-label">{{ label }}</span>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { SubagentStep } from '../stores/chat'

const props = defineProps<{
  step: SubagentStep
}>()

const phaseClass = computed(() => {
  switch (props.step.phase) {
    case 'start': return 'phase-start'
    case 'end': return 'phase-end'
    default: return 'phase-inner'
  }
})

const phaseIcon = computed(() => {
  switch (props.step.phase) {
    case 'start': return '▸'
    case 'end': return '▸'
    default: return '↳'
  }
})

const label = computed(() => {
  const { phase, agent_name, steps, tool_calls, duration, tool_name } = props.step
  if (phase === 'start') {
    return `[${agent_name}] running…`
  }
  if (phase === 'end') {
    const parts: string[] = []
    if (steps !== null) parts.push(`${steps} steps`)
    if (tool_calls !== null) parts.push(`${tool_calls} tool_calls`)
    if (duration !== null) parts.push(`${duration.toFixed(1)}s`)
    return `[${agent_name}] ${parts.join(', ')}`
  }
  // inner phase — may carry tool_name
  if (tool_name) return `↳ tool: ${tool_name}`
  return `[${agent_name}] step`
})
</script>

<style scoped>
.subagent-card {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 3px 6px;
  border-radius: 4px;
  font-size: 0.78rem;
  margin-bottom: 3px;
}

.sa-icon {
  font-size: 0.72rem;
  flex-shrink: 0;
}

.sa-label {
  color: #bac2de;
}

.phase-start {
  color: #89b4fa;
}

.phase-start .sa-icon {
  color: #89b4fa;
}

.phase-end {
  color: #a6e3a1;
}

.phase-end .sa-icon {
  color: #a6e3a1;
}

.phase-inner {
  color: #a6adc8;
  padding-left: 12px;
}

.phase-inner .sa-icon {
  color: #6c7086;
}
</style>
