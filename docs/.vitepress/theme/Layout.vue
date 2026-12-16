<script setup lang="ts">
import {computed,reactive,ref,watch,onMounted,onBeforeUnmount,nextTick} from 'vue'
import {useData,onContentUpdated,useRouter,withBase} from 'vitepress'
import {
  PanelLeft,PanelRight,House,ChevronRight,ChevronLeft,ChevronDown,Search,Bookmark,History,
  Sun,Moon,Monitor,Maximize2,File,ChevronsDownUp,List,ArrowUp,Link2,BookOpen,AlignJustify
} from 'lucide-vue-next'
import {data as entries,type Entry} from './library.data'
import Branch from './components/Branch.vue'
import Library from './components/Library.vue'
import Archive from './components/Archive.vue'
const {page,frontmatter:fm,isDark,site}=useData()
const router=useRouter()
// Prefix links once for every consumer, including the tree and search dialog.
// Chapter identity stays relative to docs so existing saved positions remain valid.
function siteEntries(list:Entry[]):Entry[]{
  return list.map(entry=>({
    ...entry,
    url:entry.url?withBase(entry.url):'',
    children:entry.children && siteEntries(entry.children)
  }))
}
const data=siteEntries(entries)
const home=withBase('/?home')
const storageKey=site.value.base==='/'?'handbook-v1':'handbook-v1:'+site.value.base
let pendingQuery=''
function focusResult(query:string){
  const el=Array.from(document.querySelectorAll<HTMLElement>('.article :is(h2,h3,h4,p,li,td,th,.line,summary)'))
    .find(item=>item.textContent?.toLowerCase().includes(query.toLowerCase()))
  if(!el){ window.scrollTo(0,0); return }
  const details=el.closest('details')
  if(details)details.open=true
  const heading=[...nodes].reverse().find(h=>!!(h.compareDocumentPosition(el)&Node.DOCUMENT_POSITION_FOLLOWING))
  if(heading&&el.getBoundingClientRect().top-heading.getBoundingClientRect().top<innerHeight*.55)
    heading.scrollIntoView()
  else el.scrollIntoView({block:'center'})
  el.animate([{backgroundColor:'#ffbd375c'},{backgroundColor:'transparent'}],{duration:2400})
}
function read(page:Entry,query:string){
  if(page.key!==key.value){
    pendingQuery=query
    router.go(page.url)
  }else if(query){
    history.replaceState(history.state,'',location.pathname)
    focusResult(query)
  }
}
const library=ref<InstanceType<typeof Library>>()
const headings=ref<{id:string,text:string,level:number,group:number}[]>([])
const active=ref(0),progress=ref(0),showAll=ref(false),mobile=ref(false),compact=ref(false)
const overlay=ref(''),zoom=ref<HTMLDialogElement>(),photo=ref(''),themeMenu=ref(false)
const state=reactive({
  width:'标宽',theme:'跟随系统',left:true,right:true,opened:{} as Record<string,boolean>,
  saved:[] as string[],recent:[] as string[],levels:{} as Record<string,string>,positions:{} as Record<string,[string,number]>
})
const themes={'浅色':Sun,'深色':Moon,'跟随系统':Monitor}
const widths={'标宽':AlignJustify,'全宽':Maximize2,'纸张':File}
const root=computed(()=>flatten(data))
function flatten(list:Entry[]):Entry[]{return list.flatMap(e=>[e,...flatten(e.children||[])])}
const pages=computed(()=>root.value.filter(x=>x.url&&!x.children))
const all=computed(()=>root.value.filter(x=>x.url))
const key=computed(()=>page.value.relativePath.replace(/(\/index)?\.md$/,''))
const current=computed(()=>root.value.find(p=>p.key===key.value))
const crumbs=computed(()=>root.value.filter(p=>key.value.startsWith(p.key+'/')))
const index=computed(()=>pages.value.findIndex(p=>p.key===key.value))
const saved=computed(()=>state.saved.includes(key.value))
const left=computed(()=>mobile.value?overlay.value==='left':state.left)
const right=computed(()=>compact.value?overlay.value==='right':state.right)
const section=computed(()=>headings.value[active.value]?.group)
function save(){
  if(saved.value)state.saved=state.saved.filter(k=>k!==key.value)
  else state.saved.unshift(key.value)
}
function toggle(side:'left'|'right'){
  if(side==='left'?mobile.value:compact.value)overlay.value=overlay.value===side?'':side
  else state[side]=!state[side]
}
function collapse(){
  const expand=!root.value.some(n=>n.children&&state.opened[n.key])
  root.value.forEach(n=>{if(n.children)state.opened[n.key]=expand})
}
function windowTop(){
  history.replaceState(null,'',location.pathname)
  window.scrollTo(0,0)
}
function resize(){
  mobile.value=innerWidth<850;compact.value=innerWidth<1130
  overlay.value=''
}
function shortcuts(e:KeyboardEvent){
  if(e.key==='Escape'){overlay.value='';themeMenu.value=false}
  if((e.key==='/'||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'))&&
    !document.querySelector('dialog[open]')&&!(e.target as HTMLElement).matches('input,textarea,select')){
    e.preventDefault();library.value?.show('全站搜索')
  }
}
let nodes:HTMLElement[]=[],pending=false,ready=false,timer:number
function scan(){
  nodes=Array.from(document.querySelectorAll('.article :is(h2,h3,h4,h5,h6)[id]'))
  let group=-1
  headings.value=nodes.map(el=>{
    if(el.tagName==='H2'||group<0)group++
    return {id:el.id,text:el.innerText.replace(/\u200b/g,'').trim(),level:+el.tagName[1],group}
  })
  scroll()
}
function scroll(){
  if(pending)return
  pending=true
  requestAnimationFrame(()=>{
    pending=false
    const max=document.documentElement.scrollHeight-innerHeight
    progress.value=max<=0?0:Math.max(0,Math.min(100,Math.round(scrollY/max*100)))
    let i=0
    for(let n=0;n<nodes.length;n++){
      if(nodes[n].getBoundingClientRect().top>115)break
      i=n
    }
    active.value=max>0&&scrollY>=max-2?Math.max(0,nodes.length-1):i
    if(ready && current.value){
      const el=nodes[i]
      state.positions[key.value]=el&&el.getBoundingClientRect().top<=115?[el.id,el.getBoundingClientRect().top]:['',scrollY]
    }
  })
}
watch(active,async()=>{
  await nextTick()
  const link=document.querySelector<HTMLElement>('.outline a.active')
  if(link && (link.getBoundingClientRect().top<130||link.getBoundingClientRect().bottom>innerHeight-60))
    link.parentElement!.scrollTop+=link.getBoundingClientRect().top-innerHeight/2
})
function enter(initial=false){
  overlay.value=''
  ready=false
  clearTimeout(timer)
  if(!current.value)return
  for(const p of crumbs.value)if(state.opened[p.key]===undefined||state.recent[0]!==key.value)state.opened[p.key]=true
  state.recent=[key.value,...state.recent.filter(k=>k!==key.value)].slice(0,40)
  const pos=state.positions[key.value]
  const reloading=initial&&(performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming)?.type==='reload'
  const hash=reloading&&pos?'':location.hash.slice(1)
  const query=pendingQuery
  pendingQuery=''
  nextTick(()=>{
    scan()
    document.querySelector('.row.selected')?.scrollIntoView({block:'nearest'})
    const restore=()=>{
      const el=document.getElementById(hash?decodeURIComponent(hash):pos?.[0]||'')
      if(el)window.scrollBy(0,el.getBoundingClientRect().top-(hash?88:pos![1]))
      else if(!hash&&pos)window.scrollTo(0,pos[1])
    }
    let tries=0
    const finish=()=>{
      if((query||hash||pos)&&document.querySelector('.diagram small')&&tries++<150){timer=window.setTimeout(finish,60);return}
      if(query)focusResult(query)
      else restore()
      ready=true;scroll()
    }
    timer=window.setTimeout(finish,80)
  })
}
function articleClick(e:MouseEvent){
  const el=e.target as HTMLElement
  if(el instanceof HTMLImageElement&&!el.closest('a')){photo.value=el.src;zoom.value?.showModal()}
}
function setTheme(){
  isDark.value=state.theme==='深色'||(state.theme==='跟随系统'&&matchMedia('(prefers-color-scheme: dark)').matches)
}
onContentUpdated(()=>{nextTick(scan)})
onMounted(()=>{
  try{Object.assign(state,JSON.parse(localStorage.getItem(storageKey)||'{}'))}catch{}
  if(page.value.relativePath==='index.md' && !location.search && pages.value.length){
    location.replace(pages.value[0].url);return
  }
  watch(state,()=>{try{localStorage.setItem(storageKey,JSON.stringify(state))}catch{}})
  resize();setTheme();enter(true)
  watch(()=>state.theme,setTheme)
  watch(key,()=>enter(),{flush:'post'})
  window.addEventListener('keydown',shortcuts)
  window.addEventListener('resize',resize)
  window.addEventListener('scroll',scroll,{passive:true})
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change',setTheme)
})
onBeforeUnmount(()=>{
  clearTimeout(timer)
  window.removeEventListener('keydown',shortcuts)
  window.removeEventListener('resize',resize)
  window.removeEventListener('scroll',scroll)
  matchMedia('(prefers-color-scheme: dark)').removeEventListener('change',setTheme)
})
</script>

<template>
  <div class="reader" :class="{left,right,wide:state.width==='全宽',paper:state.width==='纸张'}" @click="themeMenu=false">
    <header class="toolbar">
      <a class="brand" :href="home" title="学习首页">
        <svg viewBox="0 0 36 36" fill="none" aria-hidden="true">
          <rect width="36" height="36" rx="10" fill="#3069ed"/>
          <path d="M7 10Q12 9 17 12V27Q12 24 7 25Z" fill="white"/>
          <path d="M29 10Q24 9 19 12V27Q24 24 29 25Z" fill="#cfe4ff"/>
          <path d="M21 13L26 11V19L23.5 18L21 20Z" fill="#3069ed"/>
        </svg>
        <span>AI Learning Handbook</span>
      </a>
      <button class="icon" title="课程侧栏" aria-label="课程侧栏" @click="toggle('left')"><PanelLeft/></button>
      <nav class="crumbs">
        <a :href="home" aria-label="首页"><House/></a>
        <template v-for="p in crumbs" :key="p.key">
          <ChevronRight/><a v-if="p.url" :href="p.url">{{p.name}}</a><span v-else>{{p.name}}</span>
        </template>
      </nav>
      <div class="tools">
        <button class="icon find" aria-label="全站搜索" @click="library?.show('全站搜索')"><Search/></button>
        <div class="widths">
          <button v-for="(icon,name) in widths" :key="name" :title="name" :aria-label="name" :aria-pressed="state.width===name" @click="state.width=name"><component :is="icon"/><span>{{name}}</span></button>
        </div>
        <div class="themes" @click.stop>
          <button class="icon" aria-label="切换主题" :title="state.theme" @click="themeMenu=!themeMenu"><Moon v-if="isDark"/><Sun v-else/></button>
          <div v-if="themeMenu" class="popover">
            <button v-for="(icon,name) in themes" :key="name" :aria-pressed="state.theme===name" @click="state.theme=name;themeMenu=false"><component :is="icon"/>{{name}}</button>
          </div>
        </div>
        <button class="icon" title="本章目录" aria-label="本章目录" @click="toggle('right')"><PanelRight/></button>
      </div>
      <div class="progress" :style="{width:progress+'%'}"></div>
    </header>
    <button class="veil" v-if="overlay" aria-label="关闭侧栏" @click="overlay=''"></button>
    <aside class="sidebar" v-if="left">
      <button class="search" @click="library?.show('全站搜索')"><Search/>搜索课程…<kbd>Ctrl K</kbd></button>
      <button class="shortcut" @click="library?.show('我的收藏')"><Bookmark/>我的收藏</button>
      <button class="shortcut" @click="library?.show('最近阅读')"><History/>最近阅读</button>
      <div class="tree-title">课程目录<button title="全部展开或收起" aria-label="全部展开或收起" @click="collapse"><ChevronsDownUp/></button></div>
      <nav class="tree-area" @click="($event.target as HTMLElement).closest('a')&&(overlay='')">
        <Branch :nodes="data" :current="key" :depth="0" :opened="state.opened"/>
      </nav>
      <div class="meter"><div><BookOpen/>阅读进度<b>{{progress}}%</b></div><div><i :style="{width:progress+'%'}"></i></div></div>
    </aside>
    <main>
      <article v-if="current" :key="key">
        <h1>{{current.title}}</h1>
        <div class="meta">
          <span v-for="tag in fm.tags" :key="tag" class="tag">{{tag}}</span>
          <div class="actions">
            <a v-if="fm.source" :href="withBase(fm.source)" target="_blank" rel="noopener noreferrer" title="查看来源"><Link2/></a>
            <Archive v-if="fm.archive" :file="withBase(fm.archive)"/>
            <label class="level"><i :class="{started:state.levels[key]&&state.levels[key]!=='未学习'}"></i>{{state.levels[key]||'未学习'}}<ChevronDown/>
              <select v-model="state.levels[key]" aria-label="学习状态"><option v-for="x in ['未学习','学习中','已理解','已掌握']" :key="x">{{x}}</option></select>
            </label>
            <button :aria-pressed="saved" title="收藏章节" aria-label="收藏章节" @click="save"><Bookmark :fill="saved?'currentColor':'none'"/></button>
          </div>
        </div>
        <Content class="article" @click="articleClick"/>
        <nav class="neighbors" v-if="index>=0&&pages.length>1">
          <a v-if="pages[index-1]" :href="pages[index-1].url"><ChevronLeft/>上一章 · {{pages[index-1].name}}</a>
          <a v-if="pages[index+1]" class="next" :href="pages[index+1].url">下一章 · {{pages[index+1].name}}<ChevronRight/></a>
        </nav>
      </article>
      <article v-else class="home">
        <h1>{{page.isNotFound?'未找到章节':'学习首页'}}</h1>
        <Content/>
        <p v-if="!all.length">请使用 npm run course -- --help 查看课程导入方式。</p>
        <a v-for="p in all" :key="p.key" :href="p.url"><BookOpen/>{{p.title}}<ChevronRight/></a>
      </article>
    </main>
    <aside class="outline" v-if="right&&current">
      <div class="outline-title"><List/>本章目录<button :title="showAll?'收起子标题':'展开子标题'" @click="showAll=!showAll"><ChevronsDownUp/></button></div>
      <nav>
        <template v-for="(h,i) in headings" :key="h.id">
          <a v-if="showAll||h.level===2||section===h.group" :class="{active:active===i}" :aria-current="active===i?'location':undefined" :href="'#'+h.id" :style="{paddingLeft:(14+12*(h.level-2))+'px'}" @click="overlay=''">{{h.text}}</a>
        </template>
      </nav>
      <button class="top" @click="overlay='';windowTop()"><ArrowUp/>返回顶部</button>
    </aside>
    <Library ref="library" :pages="all" :recent="state.recent" :saved="state.saved" @read="read"/>
    <dialog ref="zoom" class="zoom" @click="zoom?.close()"><img :src="photo||undefined" alt="图片放大预览"/></dialog>
  </div>
</template>
