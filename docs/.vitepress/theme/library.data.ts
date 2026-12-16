import {readFileSync} from 'node:fs'
import {relative,resolve} from 'node:path'
import {splitPage} from '../../../scripts/content.mjs'
export interface Entry {
  key:string
  name:string
  title:string
  url:string
  order:number
  text:string
  children?:Entry[]
}
declare const data:Entry[]
export {data}
const source=process.env.HANDBOOK_PUBLIC_SRC || resolve('docs')
export default {
  watch:[source.replaceAll('\\','/')+'/**/*.md'],
  load(files:string[]){
    const root:Entry[]=[]
    for(const file of files){
      const key=relative(source,file).replaceAll('\\','/').replace(/\.md$/,'')
      if(key==='index'||/(^|\/)(\.|assets\/|public\/)/.test(key)) continue
      const {meta,body}=splitPage(readFileSync(file,'utf8'))
      const parts=key.split('/')
      const index=parts.at(-1)==='index'
      if(index) parts.pop()
      const projects=parts[0]==='projects'&&parts.length>1
      if(projects) parts.shift()
      let list=root, id=projects?'projects':'', node:Entry|undefined
      for(const [i,name] of parts.entries()){
        id+=(id?'/':'')+name
        node=list.find(x=>x.key===id)
        const folder=index||i<parts.length-1
        if(!node){
          node={key:id,name,title:name,url:'',order:999999,text:'',children:folder?[]:undefined}
          list.push(node)
        }
        if(Boolean(node.children)!==folder) throw Error('目录与章节同名 '+id)
        list=node.children||[]
      }
      if(!node) continue
      const title=String(meta.title||body.match(/^# (.+)$/m)?.[1]||node.name)
      // Keys are stable across deployments. Layout resolves the URL against the site base.
      const route='/'+id.split('/').map(encodeURIComponent).join('/')
      Object.assign(node,{title,name:String(meta.label||title),url:meta.group?'':route+(index?'/':'.html'),
        order:Number(meta.order??999999),text:[meta.tags,body].join('\n')})
    }
    function sort(list:Entry[]){
      list.sort((a,b)=>a.order-b.order||a.key.localeCompare(b.key,'zh-CN',{numeric:true}))
      list.forEach(e=>e.children&&sort(e.children))
    }
    sort(root)
    return root
  }
}
