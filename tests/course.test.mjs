import {test} from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import {spawnSync} from 'node:child_process'
import {splitPage} from '../scripts/content.mjs'
import {preparePublic} from '../scripts/public-content.mjs'

test('公开版隔离正文、归档和隐藏目录，审核拒绝敏感文件',t=>{
  const cwd=fs.mkdtempSync(path.join(os.tmpdir(),'handbook-public-'))
  t.after(()=>fs.rmSync(cwd,{recursive:true,force:true}))
  const lesson='projects/testbench/module-01/lesson-01'
  const source=path.join(cwd,'vault'), stage=path.join(cwd,'stage')
  fs.mkdirSync(path.join(source,lesson,'assets'),{recursive:true})
  fs.writeFileSync(path.join(source,'.env'),'ignored')
  const files=['overview.md','assets/overview.html.txt']
  for(const f of files)fs.writeFileSync(path.join(source,lesson,f),'爱立信岗位要求')
  preparePublic(source,stage)
  for(const f of files){
    assert.equal(fs.readFileSync(path.join(source,lesson,f),'utf8'),'爱立信岗位要求')
    assert.equal(fs.readFileSync(path.join(stage,lesson,f),'utf8'),'测试能力')
  }
  assert.ok(!fs.existsSync(path.join(stage,'.env')))
  const check=()=>spawnSync(process.execPath,['scripts/audit-pages.mjs',stage],{encoding:'utf8'})
  assert.equal(check().status,0)
  fs.writeFileSync(path.join(stage,'search.js'),'https://chatgpt.com/c/test-only-id')
  const denied=check()
  assert.equal(denied.status,1)
  assert.doesNotMatch(denied.stderr,/test-only-id/)
})

test('发布审核区分搜索索引中转义换行后的 Python 装饰器和真实邮箱',t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'handbook-index-'))
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}))
  const audit=source=>{
    fs.writeFileSync(path.join(dir,'theme.js'),source)
    return spawnSync(process.execPath,['scripts/audit-pages.mjs',dir],{encoding:'utf8'})
  }
  const code='示例\r\n@pytest.mark.smoke\n@pytest.mark.parametrize("kind", [])\n@pytest.fixture'
  const index=JSON.stringify([{text:code}])
  for(const source of [index,'JSON.parse('+JSON.stringify(index)+')']){
    const result=audit(source)
    assert.equal(result.status,0,result.stderr)
  }
  for(const contact of ['n@example.org','teacher+test@example.org']){
    const result=audit(JSON.stringify(JSON.stringify([{text:code+'\n'+contact}])))
    assert.equal(result.status,1)
    assert.doesNotMatch(result.stderr,/example\.org/)
  }
})

test('原始正文、归档与章节数量',()=>{
  const base='docs/projects/testbench/module-01/lesson-01/'
  const file='imports/TestBench_run_tests_从零讲解.'
  const {body}=splitPage(fs.readFileSync(base+'run-tests.md','utf8'))
  assert.equal(body.match(/^## /gm).length,17)
  assert.equal(body.match(/mermaid\n/g)?.length,4)
  assert.equal(body.match(/\[!question\]-/g).length,6)
  if(fs.existsSync(file+'md'))assert.equal(body,fs.readFileSync(file+'md','utf8'))
  if(fs.existsSync(file+'html'))assert.deepEqual(fs.readFileSync(file+'html'),fs.readFileSync(base+'assets/run-tests.html.txt'))
})
test('预览、创建、附件、追加和冲突保护',t=>{
  const cwd=fs.mkdtempSync(path.join(os.tmpdir(),'handbook-cli-'))
  t.after(()=>fs.rmSync(cwd,{recursive:true,force:true}))
  const run=(...args)=>spawnSync(process.execPath,[path.resolve('scripts/course.mjs'),...args],{cwd,encoding:'utf8'})
  const ok=(...args)=>{const r=run(...args);assert.equal(r.status,0,r.stderr)}
  const bad=(pattern,...args)=>{const r=run(...args);assert.equal(r.status,1);assert.match(r.stderr,pattern)}
  const put=(file,text)=>fs.writeFileSync(path.join(cwd,file),text)
  const chapter='projects/demo/m1/l1/section'
  const target=path.join(cwd,'docs',chapter+'.md')
  for(const p of ['demo','demo/m1','demo/m1/l1'])ok('group','projects/'+p,'--title',p)
  put('a.md','# 内容\n\n![[img.svg]]\n\n[下载](a.txt)')
  const args=['add',chapter,'--md','a.md','--order','2','--source','https://example.com/']
  bad(/缺失附件/, ...args)
  put('img.svg','<svg/>');put('a.txt','教学')
  ok(...args,'--dry-run');assert.ok(!fs.existsSync(target))
  ok(...args)
  assert.equal(fs.readFileSync(path.join(path.dirname(target),'a.txt'),'utf8'),'教学')
  bad(/同名/, ...args)
  put('b.md','后续正文')
  ok('append',chapter,'--md','b.md')
  const {meta,body}=splitPage(fs.readFileSync(target,'utf8'))
  assert.equal(meta.order,2);assert.equal(meta.source,'https://example.com/')
  assert.match(body,/^# 内容[\s\S]*后续正文$/)
  put('a.txt','变动')
  bad(/附件冲突/,'add',chapter+'x','--md','a.md')
  bad(/无效路径/,'add','../escape')
  bad(/路径冲突/,'add',chapter+'/deeper')
  put('b.md','[无效](missing.md)')
  bad(/无效链接/,'append',chapter,'--md','b.md')
  put('b.md','<script>alert(123)</script>')
  bad(/活动 HTML/,'add',chapter+'x','--md','b.md')
  put('page.html','<script>console.log(123)</script>')
  ok('add',chapter+'html','--html','page.html')
})
