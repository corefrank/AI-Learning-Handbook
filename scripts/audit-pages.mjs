import fs from 'node:fs'
import path from 'node:path'

// Report file and category only. Never print possible secrets in Actions logs.
const checks = [
  ['密钥或令牌',/-----BEGIN (?:[\w ]+ )?PRIVATE KEY-----|\b(?:sk-(?:proj-)?|gh[pousr]_|github_pat_|AKIA|AIza)[\w-]{16,}|(?:api[_-]?key|password|access_token|secret_key|authorization)["']?\s*[:=]\s*["'][^"'\s]{8,}/i],
  ['私密链接或 URL 凭据',/https?:\/\/(?:chatgpt\.com|chat\.openai\.com)\/(?:c|share|g|auth)\/|https?:\/\/[^\s/:]+:[^/\s]+@|[?&](?:access_token|api_key|auth_token|signature)=/i],
  ['用户目录或联系信息',/(?:[a-z]:[\\/]+users[\\/]+|\/(?:Users|home)\/)[\w.-]+[\\/]|(?<![\w.])1[3-9]\d{9}(?![\w.])/i],
  ['邮箱地址',/\b[\w.+-]{1,64}@[\w.-]{1,253}\.[a-z]{2,}\b/i, emailText],
  ['个人背景或账号',/爱立信|求职|应聘|招聘|简历|岗位|corefrank|你 GitHub 仓库|目前我重点进行|D:\\+AI-Model-TestBench/i]
]

// A JS bundle can contain a JSON-encoded search index. Its escaped newline
// before @pytest.mark.smoke must not supply the local part of an email.
function emailText(text,file) {
  return /\.(?:[cm]?js|json)$/i.test(file) ? text.replace(/\\+[nrt](?=@)/g,' ') : text
}

const root=process.argv[2]||'docs/.vitepress/dist'
if(!process.argv[2]&&!fs.existsSync(path.join(root,'index.html')))throw Error('请先构建站点')
let count=0, hits=0
for(const file of fs.readdirSync(root,{recursive:true})){
  const absolute=path.join(root,file)
  if(!fs.statSync(absolute).isFile())continue
  count++
  const text=/\.(?:html?|txt|js|mjs|json|xml|css|svg|map|md|csv|ya?ml)$/i.test(file)?fs.readFileSync(absolute,'utf8'):''
  for(const [kind,re,normalize] of checks){
    if(re.test(file)||re.test(normalize ? normalize(text,file) : text)){
      console.error(kind,file)
      hits++
    }
  }
}
console.log('检查发布文件',count,'个，命中',hits,'项。二进制附件及语境仍需人工审核。')
if(hits)process.exitCode=1
