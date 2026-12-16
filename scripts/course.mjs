import fs from 'node:fs'
import path from 'node:path'
import {parseArgs} from 'node:util'
import MarkdownIt from 'markdown-it'
import {splitPage,pageText,wiki} from './content.mjs'

const docs=path.resolve('docs')
const help = [
 'npm run course -- group projects/my-project --title 项目名 --order 1',
 'npm run course -- add projects/my-project/m1/l1/chapter --md imports/post.md --html imports/post.html --title 标题 --order 1 --source https://... --asset imports/assets --dry-run',
 'npm run course -- append projects/my-project/m1/l1/chapter --md imports/more.md',
 'group 创建目录，add 新建章节，append 追加。路径相对 docs，不含扩展名。--asset 可重复。'
].join('\n')

function safe(rel) {
  if(!rel || rel.split('/').some(s=>!s || s.startsWith('.') || /[\\:*?"<>|#%\x00-\x1f]|[ .]$/.test(s) || /^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(s))) throw Error('无效路径 '+rel)
  let file=docs
  for(const part of rel.split('/')){
    file=path.join(file,part)
    if(fs.existsSync(file) && fs.lstatSync(file).isSymbolicLink()) throw Error('不允许符号链接 '+file)
  }
  return file
}
function read(file) {
  return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(fs.readFileSync(file))
}
function main(){
  const options=Object.fromEntries(['md','html','title','order','source','tags','label'].map(x=>[x,{type:'string'}]))
  const {values:v,positionals:[op,raw,extra]}=parseArgs({allowPositionals:true,options:{
    ...options,asset:{type:'string',multiple:true,default:[]},'dry-run':{type:'boolean'},help:{type:'boolean'}
  }})
  if(v.help || !op) return console.log(help)
  const group=op==='group', append=op==='append'
  if(!['group','append','add'].includes(op)||!raw||extra) throw Error(help)
  const slug=raw.replaceAll('\\','/').replace(/\.md$/i,'')
  if(/(^|\/)(index|assets|public)$/i.test(slug)) throw Error('请避开保留名 index、assets 和 public')
  const target=safe(slug+(group?'/index.md':'.md'))
  const dir=path.dirname(target)
  if(fs.existsSync(target)!==append) throw Error(append?'找不到待追加的章节':'同名章节或目录介绍已存在，拒绝覆盖')
  if(!group && fs.existsSync(safe(slug))) throw Error('同名目录冲突')
  for(let p=dir;p!==docs;p=path.dirname(p)){
    if(fs.existsSync(p+'.md') || (fs.existsSync(p)&&!fs.statSync(p).isDirectory())) throw Error('上级路径冲突 '+p)
  }
  if(append && (!v.md||v.html||v.order||v.title||v.tags||v.label)) throw Error('append 仅接受 --md、--asset、--source、--dry-run')
  if(v.order!==undefined && !Number.isFinite(Number(v.order))) throw Error('排序必须是数字')
  if(v.source && (!/^https?:\/\/[^\s<>"]+$/i.test(v.source)||!URL.canParse(v.source))) throw Error('无效来源链接')
  if(v.md && !/\.md$/i.test(v.md)) throw Error('请提供 .md')
  if(v.html && !/\.html?$/i.test(v.html)) throw Error('请提供 HTML')
  const incoming=v.md ? splitPage(read(v.md)) : {meta:{},body:''}
  const original=append?read(target):''
  const {meta,body}=append?splitPage(original):incoming
  if(append && Object.keys(incoming.meta).length) throw Error('追加文件含元数据，请先单独处理 Frontmatter')
  let content=body
  if(!append) {
    meta.title=v.title||meta.title||body.match(/^# (.+)$/m)?.[1]||path.basename(slug)
    if(group && !v.md && !v.html) meta.group=true
    if(v.label) meta.label=v.label
    if(v.order!==undefined) meta.order=Number(v.order)
    if(v.tags) meta.tags=v.tags.split(',').map(x=>x.trim())
    if(v.source) meta.source=v.source
  } else {
    content+='\n\n'+(v.source?'[追加来源](<'+v.source+'>)\n\n':'')+incoming.body
  }
  const writes=new Map()
  function add(file,data){
    const rel=path.relative(docs,file).split(path.sep).join('/')
    safe(rel)
    const other=[...writes.keys()].find(f=>f.toLowerCase()===file.toLowerCase())
    if(other || fs.existsSync(file)){
      if((other ? writes.get(other) : fs.readFileSync(file)).equals(data)) return
      throw Error('附件冲突 '+rel)
    }
    writes.set(file,data)
  }
  function asset(source,dest){
    const stat=fs.lstatSync(source)
    if(stat.isSymbolicLink()) throw Error('拒绝链接文件 '+source)
    if(stat.isDirectory()){
      for(const sub of fs.readdirSync(source)) asset(path.join(source,sub),path.join(dest,sub))
    } else {
      if(/\.(?:m?js|cjs|css)$/i.test(dest) && v.html){
        dest+='.txt'
        console.warn('脚本或样式仅作文本附件存档，预览不加载 '+dest)
      }else if(/\.(?:m?js|cjs|html?|vue|md|ts|css)$/i.test(dest)) throw Error('可执行文件或文档请单独审查导入 '+source)
      add(dest,fs.readFileSync(source))
    }
  }
  for(const file of v.asset) asset(file,path.join(dir,path.basename(file)))
  const missing=new Set()
  function link(ref,source,media=false){
    if(!ref||ref.startsWith('#')||/^(data:|mailto:|tel:)/i.test(ref)) return
    if(/^(https?:)?\/\//i.test(ref)){
      if(media) console.warn('外部资源，离线不可用 '+ref)
      return
    }
    if(/^[a-z]+:/i.test(ref)) throw Error('不支持的链接 '+ref)
    const name=decodeURIComponent(ref.split(/[?#]/)[0])
    if(!name) return
    const dest=path.resolve(name.startsWith('/')?docs:dir,name.replace(/^\//,''))
    if(dest===target) return
    safe(path.relative(docs,dest).split(path.sep).join('/'))
    if(writes.has(dest)) return
    const src=path.resolve(path.dirname(source),name)
    if(!name.startsWith('/') && !name.split(/[\\/]/).includes('..') && fs.existsSync(src) && fs.statSync(src).isFile() && !/\.md$/i.test(name)) return asset(src,dest)
    if(!fs.existsSync(dest) && !fs.existsSync(dest+'.md')) missing.add(ref)
  }
  const htmlLinks=(s,src)=> {
    for(const m of s.matchAll(/\b(src|href|poster)\s*=\s*["']([^"']+)["']/gi)) link(m[2],src,m[1]!=='href')
  }
  if(v.md) {
    const md=new MarkdownIt({html:true})
    const visit=ts=>ts.forEach(t=>{
      if(t.type==='image') link(t.attrGet('src'),v.md,true)
      if(t.type==='link_open') link(t.attrGet('href'),v.md)
      if(t.type.startsWith('html')) {
        if(/<(?:script|iframe|object|embed|style|link|base)\b|\s(?:on\w+|v-\S+|@\w+)\s*=/i.test(t.content)) throw Error('Markdown 含活动 HTML，请审查后改为独立 HTML 附件')
        htmlLinks(t.content,v.md)
      }
      if(t.children) visit(t.children)
    })
    visit(md.parse(wiki(incoming.body),{}))
    if(/{{|<\w+\b|!\[\[/.test(incoming.body)) console.warn('含模板、嵌入或 HTML 标记，请仅使用可信 Markdown 并核对渲染。')
  }
  if(v.html){
    const html=read(v.html)
    console.warn('HTML 逐字节存档，隔离预览禁用脚本、表单和外部资源。动态链接、CSS 资源和交互需人工核对。')
    meta.archive='assets/'+path.basename(slug)+'.html.txt'
    add(path.resolve(dir,meta.archive),fs.readFileSync(v.html))
    htmlLinks(html,v.html)
    if(!v.md) content='原始 HTML 已作为附件保存，请通过「原始 HTML」查看。\n'
  }
  if(missing.size) throw Error('无效链接或缺失附件 '+[...missing].join(', '))
  const output=append?original+content.slice(body.length):pageText(meta,content)
  console.log(append?'追加':'创建',path.relative('.',target),meta.title)
  for(const f of writes.keys()) console.log('附件',path.relative('.',f))
  if(v['dry-run']) return console.log('预览结束，未写入')
  for(const [file,data] of writes){
    fs.mkdirSync(path.dirname(file),{recursive:true})
    fs.writeFileSync(file,data,{flag:'wx'})
  }
  fs.mkdirSync(dir,{recursive:true})
  if(append){
    if(read(target)!==original) throw Error('章节在导入期间被修改，已取消追加')
    const tmp=target+'.'+process.pid+'.tmp'
    fs.writeFileSync(tmp,output,{flag:'wx'})
    fs.renameSync(tmp,target)
  } else fs.writeFileSync(target,output,{flag:'wx'})
}
try {main()} catch(e){console.error('导入失败：'+e.message);process.exitCode=1}
