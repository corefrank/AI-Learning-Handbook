<script setup lang="ts">
import {ref} from 'vue'
import {withBase} from 'vitepress'
import {FileBox,X,Download} from 'lucide-vue-next'
const publicEdition=withBase('/')!=='/'
const props=defineProps<{file:string}>()
const dialog=ref<HTMLDialogElement>(),doc=ref(''),error=ref(false)
async function show(){
  dialog.value?.showModal()
  try{
    const res=await fetch(props.file)
    if(!res.ok)throw Error()
    const raw=new DOMParser().parseFromString(await res.text(),'text/html')
    raw.querySelectorAll('script,base,meta[http-equiv],iframe,object,embed,form[action],link').forEach(n=>n.remove())
    // srcdoc inherits the chapter URL. Keep relative attachments beside the Markdown.
    for(const image of raw.querySelectorAll('img[src]')){
      const src=image.getAttribute('src')!
      if(/^\/(?!\/)/.test(src))image.setAttribute('src',withBase(src))
    }
    raw.querySelectorAll('a[href]').forEach(n=>{if(!n.getAttribute('href')?.startsWith('#'))n.removeAttribute('href')})
    const policy="default-src 'none'; style-src 'unsafe-inline'; img-src data: "+location.origin+"; base-uri 'none'; form-action 'none'"
    doc.value='<meta http-equiv="Content-Security-Policy" content="'+policy+'">'+raw.documentElement.outerHTML
  }catch{error.value=true}
}
</script>
<template>
  <button class="archive" @click="show"><FileBox/>{{publicEdition?'公开版 HTML':'原始 HTML'}}</button>
  <dialog ref="dialog" class="original" @click.self="dialog?.close()">
    <div class="dialogtitle">隔离预览 · 脚本已禁用<a :href="file" :download="file.split('/').pop()?.replace(/\.txt$/,'')"><Download/>{{publicEdition?'下载公开版':'下载原件'}}</a><button @click="dialog?.close()" aria-label="关闭"><X/></button></div>
    <p v-if="error">原件读取失败，请检查附件路径。</p>
    <iframe v-else-if="doc" title="原始 HTML" sandbox="" :srcdoc="doc"></iframe>
  </dialog>
</template>
