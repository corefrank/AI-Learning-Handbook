<script setup lang="ts">
import type {Entry} from '../library.data'
import {ChevronRight,Folder,FolderOpen,Layers3,BookOpen,FileCode2,FileText} from 'lucide-vue-next'
defineProps<{nodes:Entry[],depth:number,opened:Record<string,boolean>,current:string}>()
</script>
<template>
  <ul class="tree">
    <li v-for="node in nodes" :key="node.key">
      <div :class="['row',{selected:node.key===current,branch:node.children,ancestor:current.startsWith(node.key+'/')}]">
        <button v-if="node.children" :aria-expanded="!!opened[node.key]" :aria-label="node.name" @click="opened[node.key]=!opened[node.key]">
          <ChevronRight class="arrow" :class="{down:opened[node.key]}"/>
          <component :is="depth===0?(opened[node.key]?FolderOpen:Folder):depth===1?Layers3:BookOpen"/>
          <span v-if="!node.url">{{node.name}}</span>
        </button>
        <a v-if="node.url" :href="node.url" :aria-current="node.key===current?'page':undefined">
          <component v-if="!node.children" :is="/\.\w+$/.test(node.name)?FileCode2:FileText"/>
          <span>{{node.name}}</span>
        </a>
      </div>
      <Branch v-if="node.children&&opened[node.key]" :nodes="node.children" :depth="depth+1" :opened="opened" :current="current"/>
    </li>
  </ul>
</template>
