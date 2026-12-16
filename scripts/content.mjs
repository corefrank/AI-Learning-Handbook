import {parse, stringify} from 'yaml'

export function splitPage(text) {
  const match = text.match(/^\uFEFF?---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/)
  const meta = match ? parse(match[1]) || {} : {}
  if (typeof meta !== 'object' || Array.isArray(meta)) throw Error('Frontmatter 格式有误')
  return {meta, body: text.slice(match?.[0].length || 0)}
}
export function pageText(meta,body) {
  return '---\n'+stringify(meta)+'---\n'+body
}

// Resolve explicit vault-relative-to-page links without changing source files.
export function wiki(line) {
  return line.replace(/(!?)\[\[([^\]|\n]+)(?:\|([^\]\n]*))?\]\]/g, (_,embed,path,label)=>{
    const [name,anchor] = path.split('#')
    const target = name && !/\.\w+$/.test(name) ? name+'.md' : name
    const image = embed && /\.(png|jpe?g|webp|gif|svg|avif)$/i.test(name)
    return (image?'!':'')+'['+(label||name||anchor)+'](<'+target+(anchor?'#'+anchor:'')+'>)'
  })
}
