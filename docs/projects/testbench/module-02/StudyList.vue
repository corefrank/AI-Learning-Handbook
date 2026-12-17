<script setup lang="ts">
import { onMounted, ref } from 'vue'

const props = defineProps<{ name: string, total: string }>()
const key = 'handbook:testbench:' + props.name
const list = ref<HTMLElement>()
const completed = ref(0)
let boxes: HTMLInputElement[] = []

onMounted(() => {
  boxes = Array.from(list.value!.querySelectorAll('input[type=checkbox]'))
  try {
    const flags = JSON.parse(localStorage.getItem(key) || '[]')
    boxes.forEach((box, i) => { box.checked = flags?.[i] === true })
  } catch { /* 浏览器禁用存储时仍允许在当前页练习 */ }
  completed.value = boxes.filter(box => box.checked).length
})

function update() {
  const flags = boxes.map(box => box.checked)
  completed.value = flags.filter(Boolean).length
  try { localStorage.setItem(key, JSON.stringify(flags)) } catch { /* 仅保存在当前页 */ }
}
</script>

<template>
  <section ref="list" class="study" @change="update">
    <header aria-live="polite">
      <strong>{{ name.endsWith('recall') ? '已掌握' : '已完成' }} {{ completed }}/{{ total }}</strong>
      <progress aria-label="练习进度" :value="completed" :max="total" />
    </header>
    <slot />
  </section>
</template>

<style scoped>
.study { margin: 1em 0; accent-color: var(--blue) }
header { display: flex; gap: 1em; align-items: center; color: var(--blue); margin-bottom: .8em }
progress { flex: 1; min-width: 0; height: .65em }
.study :deep(label) { display: flex; align-items: center; gap: .55em; cursor: pointer; font-size: .94em; min-height: 38px }
.study :deep(input) { width: 17px; height: 17px; flex: none }
.study :deep(p:has(>label)) { margin: 0 }
.study :deep(details.quiz) { margin-bottom: .1em }
</style>
