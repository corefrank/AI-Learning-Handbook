<script setup lang="ts">
import {computed, ref} from 'vue'
import {SquareTerminal} from 'lucide-vue-next'
const prepare=ref(true),smoke=ref(false),out=ref('')
const command=computed(()=>['python scripts/run_tests.py',prepare.value?'--prepare':'',smoke.value?'--smoke':'',out.value?'--out "'+out.value+'"':''].filter(Boolean).join(' '))
const result=computed(()=>"Namespace(\n    prepare="+(prepare.value?'True':'False')+",\n    out=WindowsPath('"+(out.value||'reports').replaceAll('\\','/').replaceAll("'","\\'")+"'),\n    smoke="+(smoke.value?'True':'False')+"\n)")
</script>
<template>
  <section class="sim">
    <strong><SquareTerminal/> argparse 参数解析模拟器</strong>
    <div class="fields">
      <label><input type="checkbox" v-model="prepare"/> --prepare</label>
      <label><input type="checkbox" v-model="smoke"/> --smoke</label>
      <label>--out <input type="text" placeholder="reports" v-model.trim="out"/></label>
    </div>
    <pre>{{command}}</pre>
    <pre>{{result}}</pre>
    <small>仅模拟参数解析，不执行命令。</small>
  </section>
</template>
