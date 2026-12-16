<script setup lang="ts">
import {computed,ref,nextTick} from 'vue'
import {X,Search,FileText,CornerDownLeft} from 'lucide-vue-next'
import type {Entry} from '../library.data'
const props=defineProps<{pages:Entry[],recent:string[],saved:string[]}>()
const emit=defineEmits<{read:[page:Entry,query:string]}>()
const box=ref<HTMLDialogElement>(),input=ref<HTMLInputElement>()
const mode=ref(''),query=ref(''),selected=ref(0)
function show(name:string){
  mode.value=name;query.value='';selected.value=0
  box.value?.showModal()
  nextTick(()=>input.value?.focus())
}
defineExpose({show})
const hits=computed(()=>{
  const keys=mode.value==='最近阅读'?props.recent:mode.value==='我的收藏'?props.saved:null
  const pages=keys?keys.map(k=>props.pages.find(p=>p.key===k)).filter((x):x is Entry=>!!x):props.pages
  const q=query.value.toLowerCase().trim()
  return pages.map(p=>{
    const pos=p.text.toLowerCase().indexOf(q)
    const score=!q?0:(p.title+' '+p.name).toLowerCase().includes(q)?2:pos>=0?1:-1
    const text=q&&pos>=0?p.text.slice(Math.max(0,pos-30),pos+q.length+55):p.key
    return {...p,score,snippet:text}
  }).filter(r=>r.score>=0).sort((a,b)=>b.score-a.score)
})
function move(delta:number){
  const n=hits.value.length
  if(!n)return
  selected.value=(selected.value+delta+n)%n
  nextTick(()=>box.value?.querySelector('.chosen')?.scrollIntoView({block:'nearest'}))
}
function go(index=selected.value){
  const page=hits.value[index]
  if(page){box.value?.close();emit('read',page,query.value.trim())}
}
</script>
<template>
  <dialog ref="box" class="library" @click.self="box?.close()" @keydown.esc.prevent="box?.close()" @keydown.down.prevent="move(1)" @keydown.up.prevent="move(-1)">
    <section>
      <div class="dialogtitle"><strong>{{mode}}</strong><button aria-label="关闭" @click="box?.close()"><X/></button></div>
      <label><Search/><input ref="input" type="search" v-model="query" @input="selected=0" @keydown.enter.prevent="go()" placeholder="搜索标题、正文或代码…"/></label>
      <div class="results">
        <p v-if="!hits.length">{{query?'未找到匹配的章节':'这里还没有章节'}}</p>
        <a v-for="(item,i) in hits" :class="{chosen:i===selected}" :key="item.key" :href="item.url" @click.prevent.stop="go(i)">
          <FileText/><span>{{item.title}}<small>{{item.snippet}}</small></span><CornerDownLeft v-if="selected===i"/>
        </a>
      </div>
    </section>
  </dialog>
</template>
