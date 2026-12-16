import {defineConfig} from 'vitepress'
import fs from 'node:fs'
import path from 'node:path'
import katex from '@vscode/markdown-it-katex'
import {wiki} from '../../scripts/content.mjs'

const mermaid = path.resolve('node_modules/mermaid/dist/mermaid.min.js')
const base = process.env.HANDBOOK_BASE || '/'
if (!/^\/(?:[\w-]+\/)*$/.test(base)) throw Error('HANDBOOK_BASE 应为 / 或 /仓库名/')
if (base!=='/' && !process.env.HANDBOOK_PUBLIC_SRC) throw Error('公开版请用 npm run build 生成')
export default defineConfig({
  base,
  srcDir:process.env.HANDBOOK_PUBLIC_SRC || '.',
  title: 'AI Learning Handbook',
  lang:'zh-CN',
  head:[['link',{rel:'icon',href:base+'handbook.svg'}]],
  scrollOffset:88,
  appearance:true,
  lastUpdated:false,
  srcExclude:['**/assets/**','**/.obsidian/**','**/.trash/**'],
  vite:{
    plugins:[{
      name:'local-mermaid',
      configureServer(server){
        server.middlewares.use(base+'mermaid.min.js',(_,res)=>{
          res.setHeader('Content-Type','text/javascript')
          fs.createReadStream(mermaid).pipe(res)
        })
      }
    }]
  },
  async buildEnd({srcDir,outDir}){
    fs.copyFileSync(mermaid,path.join(outDir,'mermaid.min.js'))
    // Retain relative URLs for downloads and sibling files in archived HTML.
    function copy(dir:string){
      for(const item of fs.readdirSync(dir,{withFileTypes:true})){
        if(item.name.startsWith('.')||item.name==='public'||item.isSymbolicLink()) continue
        const file=path.join(dir,item.name)
        if(item.isDirectory()) copy(file)
        else if(!/\.(md|html?|[cm]?js|ts|vue|css)$/i.test(item.name)){
          const dest=path.join(outDir,path.relative(srcDir,file))
          fs.mkdirSync(path.dirname(dest),{recursive:true})
          fs.copyFileSync(file,dest)
        }
      }
    }
    copy(srcDir)
  },
  markdown:{
    theme:{light:'github-dark',dark:'github-dark'},
    lineNumbers:true,
    config(md){
      md.use((katex as any).default ?? katex,{throwOnError:false,strict:false})
      md.core.ruler.before('inline','vault',state=>{
        for(const token of state.tokens){
          if(token.type==='inline') token.content=token.content.split(/(\x60+[^\x60]*\x60+)/).map((s,i)=>i%2?s:wiki(s)).join('')
        }
      })
      md.core.ruler.push('handbook',state=>{
        const ts=state.tokens
        let titleUsed=false
        for(let i=0;i<ts.length;i++){
          const t=ts[i]
          if(!titleUsed && t.type==='heading_open' && t.tag==='h1' && ts[i+1].content===state.env.frontmatter?.title){
            ts.splice(i,3); titleUsed=true; i--; continue
          }
          if(t.type==='html_block' && t.content.trim()==='<!-- SIMULATOR_START -->'){
            t.content='<ArgparseDemo />\n<details class="example"><summary>查看静态示例</summary>\n'
          }
          if(t.type==='html_block' && t.content.trim()==='<!-- SIMULATOR_END -->') t.content='</details>\n'
          if(t.type!=='blockquote_open') continue
          const first=ts[i+2]
          const match=first?.content.match(/^\[!([\w-]+)\]([-+]?)\s*([^\n]*)/)
          if(!match) continue
          let end=i+1
          while(end<ts.length && !(ts[end].type==='blockquote_close' && ts[end].level===t.level)) end++
          if(!ts[end]) continue
          const label=md.utils.escapeHtml(match[3]||match[1])
          t.type=ts[end].type='html_block'
          t.content=match[2]==='-'?'<Quiz question="'+label+'">\n':'<details open><summary>'+label+'</summary>\n'
          ts[end].content=match[2]==='-'?'</Quiz>\n':'</details>\n'
          first.content=first.content.slice(match[0].length).trim()
          first.children=md.parseInline(first.content,state.env)[0].children
        }
      })
      const fence=md.renderer.rules.fence!
      md.renderer.rules.fence=(ts,i,...args)=>{
        const t=ts[i]
        if(t.info.trim()==='mermaid') return '<Diagram source="'+md.utils.escapeHtml(t.content)+'" />\n'
        return fence(ts,i,...args)
      }
    }
  }
})
