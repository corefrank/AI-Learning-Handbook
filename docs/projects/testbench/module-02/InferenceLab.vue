<script setup lang="ts">
import { computed, ref } from 'vue'

defineProps<{ mode: 'batch' | 'dimensions' | 'contract' | 'backend' | 'score' | 'sessions' | 'windows' }>()
const batch = ref(1)
const input = ref(32)
const output = ref(32)
const backend = ref('PyTorch')
const cases = [
  ['正常输入', 'kpi', '[32,1,96]', 'float32', '通过全部检查'],
  ['张量名称错误', 'other', '[32,1,96]', 'float32', 'ValueError · tensor names'],
  ['数据类型错误', 'kpi', '[32,1,96]', 'float64', 'TypeError · dtype expected float32'],
  ['缺少 Batch 维度', 'kpi', '[1,96]', 'float32', 'ValueError · rank'],
  ['空 Batch', 'kpi', '[0,1,96]', 'float32', 'ValueError · shape'],
  ['窗口长度错误', 'kpi', '[32,1,48]', 'float32', 'ValueError · shape'],
  ['包含 NaN', 'kpi', '[32,1,96]', 'float32', 'ValueError · nonfinite tensor']
]
const selected = ref(0)
const tensor = computed(() => cases[selected.value])
const actual = ref(2)
const reconstructed = ref(0.5)
const threshold = 1.428100347518921
const score = computed(() => (actual.value - reconstructed.value) ** 2)
const requests = ref(0)
const loaded = ref<string[]>([])
function session(name: string) {
  requests.value++
  if (!loaded.value.includes(name)) loaded.value.push(name)
}
const length = ref(2880)
const windows = computed(() => length.value - 96 + 1)
</script>

<template>
  <section class="lab" :data-lab="mode">
    <template v-if="mode === 'batch'">
      <div class="controls">
        <button v-for="b in [1,4,32]" :key="b" type="button" :aria-pressed="batch === b" @click="batch = b">B = {{ b }}</button>
      </div>
      <output>输入 Shape [{{ batch }}, 1, 96] → 输出 Shape [{{ batch }}, 1, 96]<br>
        {{ batch * 96 }} 个输入元素 · FP32 共 {{ batch * 96 * 4 }} B</output>
      <small>每个窗口 96 个时间点。未计入模型权重、中间张量及运行时开销。</small>
    </template>
    <template v-else-if="mode === 'dimensions'">
      <div class="controls">
        <label>输入 Batch <select v-model="input"><option v-for="b in [1,16,32]" :key="b" :value="b">{{ b }}</option></select></label>
        <label>输出 Batch <select v-model="output"><option v-for="b in [1,16,32]" :key="b" :value="b">{{ b }}</option></select></label>
      </div>
      <output>输入检查 → dims = { "batch": {{ input }} }<br>
        输出检查 → expected = {{ input }}，size = {{ output }}<br>
        <strong>{{ input === output ? '通过' : '失败' }} · 输入与输出 Batch {{ input === output ? '一致' : '不一致' }}</strong>
      </output>
    </template>
    <template v-else-if="mode === 'contract'">
      <label>测试输入 <select v-model="selected"><option v-for="(item,i) in cases" :key="i" :value="i">{{ item[0] }}</option></select></label>
      <output>名称 {{ tensor[1] }} · Shape {{ tensor[2] }} · Dtype {{ tensor[3] }}<br><strong>{{ tensor[4] }}</strong></output>
    </template>
    <template v-else-if="mode === 'backend'">
      <div class="controls">
        <button v-for="b in ['PyTorch','ONNX Runtime']" :key="b" type="button" :aria-pressed="backend === b" @click="backend = b">{{ b }}</button>
      </div>
      <output>统一输入 TensorDict · kpi: ndarray [32,1,96]<br>Backend.infer() → check()<br>
        <strong v-if="backend === 'PyTorch'">PyTorchBackend.run() → torch.from_numpy(x["kpi"]) → Autoencoder.forward() → out.numpy()</strong>
        <strong v-else>ONNXRuntimeBackend.run() → session.run(["reconstruction"], x)</strong>
        <br>Backend.infer() → check()<br>统一输出 TensorDict · reconstruction: ndarray [32,1,96]
      </output>
    </template>
    <template v-else-if="mode === 'score'">
      <label>标准化真实值 {{ actual.toFixed(2) }}<input v-model.number="actual" type="range" min="-5" max="5" step="0.01"></label>
      <label>模型重构值 {{ reconstructed.toFixed(2) }}<input v-model.number="reconstructed" type="range" min="-5" max="5" step="0.01"></label>
      <output>s = ({{ actual.toFixed(2) }} − ({{ reconstructed.toFixed(2) }}))² = {{ score.toFixed(4) }}<br>
        {{ score.toFixed(4) }} {{ score > threshold ? '>' : '≤' }} {{ threshold.toFixed(4) }} · <strong>预测为异常 {{ score > threshold ? 'True' : 'False' }}</strong>
      </output>
    </template>
    <template v-else-if="mode === 'sessions'">
      <div class="controls">
        <button v-for="b in ['torch','ort']" :key="b" type="button" @click="session(b)">session("{{ b }}")</button>
        <button type="button" @click="requests = 0; loaded = []">重新开始模拟</button>
      </div>
      <output>会话请求次数 {{ requests }} · 实际模型加载次数 {{ loaded.length }}<br>self.sessions 的键 {{ JSON.stringify(loaded) }}</output>
      <small>教学模拟，不执行真实模型加载或性能测试。</small>
    </template>
    <template v-else>
      <label>原始序列长度 {{ length }}<input v-model.number="length" type="range" min="96" max="2880"></label>
      <output>窗口长度 96 · 有效窗口数 n = {{ windows }}<br>raw.shape = ({{ length }},)<br>
        x["kpi"].shape = ({{ windows }}, 1, 96)<br>predictions.shape = ({{ windows }},)<br>y[:{{ windows }}].shape = ({{ windows }},)</output>
    </template>
    <details><summary>查看原文静态示例</summary><slot /></details>
  </section>
</template>

<style scoped>
.lab { padding: 1em; background: var(--nav); border: 1px solid var(--line); border-radius: 12px; margin: 1em 0; overflow-wrap: anywhere }
.controls { display: flex; flex-wrap: wrap; gap: .6em }
button, select { font: inherit; font-size: .92em; background: var(--bg); color: var(--title); border: 1px solid var(--line); border-radius: 8px; padding: .4em .75em; cursor: pointer; min-height: 40px }
button[aria-pressed=true], button:hover { color: var(--blue); background: var(--accent); border-color: var(--blue) }
label { display: flex; gap: .5em; align-items: center; flex-wrap: wrap; min-height: 40px }
input { flex: 1 1 9em; min-width: 0; accent-color: var(--blue) }
output { display: block; margin: .85em 0; background: var(--bg); padding: .8em; border-radius: 8px; font-size: .93em; line-height: 1.8 }
output strong { color: var(--blue) }
small { color: var(--muted) }
.lab details { margin: .65em 0 0; font-size: .91em }
</style>
