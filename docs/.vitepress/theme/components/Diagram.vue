<script lang="ts">
import {withBase} from 'vitepress'
type Mermaid = {initialize:(config:object)=>void,render:(id:string,source:string)=>Promise<{svg:string}>}
let ready:Promise<Mermaid>|undefined, serial=0
function load(){
  return ready??=new Promise<Mermaid>((resolve,reject)=>{
    const script=document.createElement('script')
    script.src=withBase('/mermaid.min.js')
    script.onload=()=>resolve((window as any).mermaid)
    script.onerror=reject
    document.head.append(script)
  })
}
</script>
<script setup lang="ts">
import {onMounted,ref,watch} from 'vue'
import {useData} from 'vitepress'
const props=defineProps<{source:string}>()
const {isDark}=useData()
const svg=ref(''),error=ref(false)
onMounted(()=>watch([isDark,()=>props.source],async()=>{
  error.value=false
  try{
    const engine=await load()
    engine.initialize({startOnLoad:false,securityLevel:'strict',theme:isDark.value?'dark':'neutral',suppressErrorRendering:true})
    svg.value=(await engine.render('graph'+(++serial),props.source)).svg
  }catch{error.value=true}
},{immediate:true}))
</script>
<template>
  <div class="diagram">
    <template v-if="error"><strong>图表渲染失败，以下为原文</strong><pre>{{source}}</pre></template>
    <div v-else-if="svg" v-html="svg"></div>
    <small v-else>正在绘制流程图…</small>
  </div>
</template>
