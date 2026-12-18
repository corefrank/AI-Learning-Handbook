import {chromium} from 'playwright-core'
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

const dev=process.argv.includes('--dev')
const base=process.env.HANDBOOK_BASE||'/'
const isStatic=process.argv.includes('--static')
// No SPA fallback: a missing chapter must fail on direct access and refresh.
const server=isStatic?await (await import('vite')).preview({
  configFile:false,base,appType:'mpa',build:{outDir:'docs/.vitepress/dist'},
  preview:{host:'127.0.0.1',port:0,open:false}
}):null
const origin=server?'http://127.0.0.1:'+server.httpServer.address().port:
  process.env.URL||'http://127.0.0.1:'+(dev?5173:4173)
const root=origin+base
const browser=await chromium.launch({channel:process.env.BROWSER||'chrome'})
const p=await browser.newPage({viewport:{width:1440,height:900},permissions:['clipboard-read','clipboard-write']})
p.setDefaultTimeout(18000)
const errors=[],external=[]
p.on('pageerror',e=>errors.push(e.message))
await p.route('**/*',r=>{
  if(r.request().url().startsWith(root))return r.continue()
  external.push(r.request().url())
  return r.abort()
})
p.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url())})
p.on('requestfailed',r=>{
  if(!r.failure()?.errorText.includes('ERR_ABORTED'))errors.push(r.url())
})
const el=s=>p.locator(s).first()
const button=name=>p.getByRole('button',{name,exact:true}).first()
const modulePath='projects/testbench/module-01/'
const chapter=base+modulePath+'lesson-01/run-tests.html'
async function archive(file){
  await el('.archive').click()
  await el('iframe').waitFor()
  assert.equal(await el('iframe').getAttribute('sandbox'),'')
  const link=el('.original a')
  const href=await link.evaluate(a=>a.href)
  assert.ok(href.startsWith(root))
  const download=p.waitForEvent('download')
  await link.click()
  const received=await download
  assert.equal(received.suggestedFilename(),path.basename(file)+'.html')
  const expected=path.join(isStatic?'docs/.vitepress/dist':'docs',modulePath,path.dirname(file),'assets',path.basename(file)+'.html.txt')
  assert.deepEqual(fs.readFileSync(await received.path()),fs.readFileSync(expected))
  await p.keyboard.press('Escape')
}
async function loaded(){
  await p.locator('.diagram svg').nth(3).waitFor()
  await p.waitForTimeout(280)
}
async function search(q){
  await p.keyboard.press('Control+k')
  await el('.library input').fill(q)
  await el('.results a').waitFor()
  assert.ok((await el('.results a').innerText()).toLowerCase().includes(q.toLowerCase()))
  await p.keyboard.press('Escape')
}
let temp
try{
  await p.goto(root)
  await el('.outline .active').waitFor()
  assert.ok(p.url().startsWith(root))
  await el('.brand').click()
  await el('.home a').waitFor()
  assert.equal(p.url(),root+'?home')
  const links=await p.locator('.home a').evaluateAll(items=>items.map(a=>a.href))
  for(const url of links){
    assert.ok(url.startsWith(root),url)
    assert.equal((await p.request.get(url)).status(),200,url)
  }
  const icon=await el('link[rel=icon]').evaluate(a=>a.href)
  assert.equal(icon,root+'handbook.svg')
  assert.equal((await p.request.get(icon)).status(),200)
  await el('.home a[href="'+chapter+'"]').click()
  await p.waitForURL(origin+chapter)
  await loaded()
  assert.equal(await p.locator('.article h2').count(),17)
  assert.equal(await p.locator('.outline a').count(),17)
  assert.equal(await p.locator('.katex').count(),2)
  assert.equal(await p.locator('.quiz').count(),6)
  assert.equal(await p.locator('.tree .row.selected').innerText(),'run_tests.py')
  assert.equal(await p.locator('.tree .ancestor').count(),3)
  await button('模块一').press('Enter')
  await p.reload();await loaded()
  assert.equal(await button('模块一').getAttribute('aria-expanded'),'false')
  await button('模块一').click()
  assert.equal(await el('.outline .active').innerText(),'1. 为什么需要这个文件？')
  for(const q of ['冒烟测试','Pytest','load_config'])await search(q)
  console.log('PASS 目录树、折叠记忆、17 节、图表和公式、中英文及标识符搜索')
  await el('button.copy').click()
  await el('.copy.copied').waitFor()
  assert.match(await p.evaluate(()=>navigator.clipboard.readText()),/python scripts\/download_data.py/)
  assert.notEqual(await el('pre .line span').evaluate(x=>getComputedStyle(x).color),await el('pre .line span:nth-child(2)').evaluate(x=>getComputedStyle(x).color))
  await archive('lesson-01/run-tests')
  await button('收藏章节').click()
  await el('.level select').selectOption({label:'学习中'})
  const width=()=>el('article').evaluate(e=>e.clientWidth)
  const normal=await width()
  await button('全宽').click();assert.ok(await width()>normal)
  await button('纸张').click();assert.ok(await width()<normal)
  await button('切换主题').click();await button('深色').click()
  await el('html.dark').waitFor()
  await button('课程侧栏').click()
  assert.equal(await p.locator('.sidebar').count(),0)
  await button('课程侧栏').click()
  await button('本章目录').click()
  assert.equal(await p.locator('.outline').count(),0)
  await button('本章目录').click()
  await p.locator('.outline a').nth(4).click()
  await p.waitForFunction(()=>document.querySelector('.outline .active')?.innerText.startsWith('5.'))
  await el('.sim input[type=text]').fill('results one')
  await p.locator('.sim input').nth(1).check()
  assert.match(await el('.sim').innerText(),/--smoke --out "results one"/)
  assert.match(await el('.sim').innerText(),/smoke=True/)
  await el('.quiz summary').click()
  assert.match(await el('.quiz').innerText(),/资源准备分支/)
  await p.evaluate(()=>document.querySelectorAll('h2')[9].scrollIntoView())
  await p.waitForTimeout(400)
  const percent=await el('.meter b').innerText()
  assert.ok(parseInt(percent)>20)
  await p.reload();await loaded()
  await p.waitForFunction(()=>document.querySelector('.outline .active')?.innerText.startsWith('10.'))
  assert.ok(Math.abs(parseInt(await el('.meter b').innerText())-parseInt(percent))<3)
  assert.equal(await el('.level select').inputValue(),'学习中')
  assert.equal(await button('收藏章节').getAttribute('aria-pressed'),'true')
  assert.equal(await button('纸张').getAttribute('aria-pressed'),'true')
  await el('html.dark').waitFor()
  await p.keyboard.press('Control+k')
  await el('.library input').fill('load_config')
  const resultIndex=await p.locator('.results a').evaluateAll((links,target)=>links.findIndex(a=>a.pathname===target),chapter)
  assert.ok(resultIndex>=0)
  for(let i=0;i<resultIndex;i++)await p.keyboard.press('ArrowDown')
  await p.keyboard.press('Enter')
  await p.waitForFunction(()=>document.querySelector('.outline .active')?.innerText.startsWith('3.'))
  for(const name of ['我的收藏','最近阅读']){
    await button(name).click()
    assert.match(await el('.results a').innerText(),/run_tests/)
    await p.keyboard.press('Escape')
  }
  console.log('PASS 复制、三种宽度、主题、双侧栏、归档、目录定位、模拟器、答案、进度和收藏')
  await button('标宽').click()
  await button('切换主题').click();await button('浅色').click()
  for(const [file,images,graphs,answers,formulae] of [
    ['lesson-01/overview',2,3,4,0],
    ['lesson-02/eon-data',8,2,6,12],
    ['lesson-03/autoencoder',13,2,10,24]
  ]){
    const url=root+modulePath+file+'.html'
    assert.equal((await p.goto(url)).status(),200)
    assert.equal((await p.reload()).status(),200)
    await p.locator('.diagram svg').nth(graphs-1).waitFor()
    await archive(file)
    assert.equal(await p.locator('.article img').count(),images)
    await p.locator('.article img').evaluateAll(list=>Promise.all(list.map(img=>{
      img.loading='eager'
      return img.decode()
    })))
    assert.equal(await p.locator('.article .quiz').count(),answers)
    assert.equal(await p.locator('.article .katex').count(),formulae)
    assert.equal(await p.locator('.article .katex-error').count(),0)
    assert.equal(await p.locator('article h1').count(),1)
    await el('.quiz summary').click()
    await el('.quiz[open]').waitFor()
    await p.setViewportSize({width:390,height:844})
    await p.waitForTimeout(250)
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    await p.setViewportSize({width:1440,height:900})
    console.log('PASS',file,images,'SVG',graphs,'Mermaid',answers,'问答',formulae,'公式')
  }
  for(const [file,graphs,math,quiz,practice] of [
    ['lesson-04/artifacts-onnx',4,5,8,7],
    ['lesson-05/backends',5,2,12,8],
    ['lesson-06/task-adapter',4,7,12,6]
  ]){
    const url=root+'projects/testbench/module-02/'+file+'.html'
    await el('.neighbors .next').click()
    await p.waitForURL(url)
    assert.equal((await p.reload()).status(),200)
    await p.locator('.diagram svg').nth(graphs-1).waitFor()
    assert.equal(await p.locator('.diagram strong,.katex-error').count(),0)
    assert.equal(await p.locator('.katex').count(),math)
    assert.equal(await p.locator('article h1').count(),1)
    assert.equal(await p.locator('.quiz').count(),quiz)
    assert.equal(await p.locator('.study input').count(),quiz+practice)
    await el('.quiz summary').click()
    await el('.quiz[open]').waitFor()
    await el('.study input').check()
    await p.locator('.study input').last().check()
    await p.reload()
    await p.locator('.diagram svg').nth(graphs-1).waitFor()
    assert.ok(await el('.study input').isChecked())
    assert.ok(await p.locator('.study input').last().isChecked())
    assert.match(await el('.study header').innerText(),new RegExp('1/'+practice))
    assert.match(await p.locator('.study header').last().innerText(),new RegExp('1/'+quiz))
    await p.setViewportSize({width:390,height:844})
    await p.waitForTimeout(250)
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    const result=mode=>el('[data-lab="'+mode+'"] output').innerText()
    if(file.includes('lesson-04')){
      await el('[data-lab=batch] button:last-child').click()
      assert.match(await result('batch'),/12288 B/)
    }else if(file.includes('lesson-05')){
      await el('[data-lab=dimensions] select').selectOption('16')
      assert.match(await result('dimensions'),/不一致/)
      await el('[data-lab=contract] select').selectOption({label:'包含 NaN'})
      assert.match(await result('contract'),/nonfinite tensor/)
      await el('[data-lab=backend] button:last-child').click()
      assert.match(await result('backend'),/ONNXRuntimeBackend.run/)
    }else{
      await el('[data-lab=score] input').fill('0.5')
      assert.match(await result('score'),/False/)
      const actions=p.locator('[data-lab=sessions] button')
      for(const i of [0,0,1])await actions.nth(i).click()
      assert.match(await result('sessions'),/请求次数 3 .*加载次数 2/)
      await actions.last().click()
      assert.match(await result('sessions'),/加载次数 0/)
      await el('[data-lab=windows] input').fill('1440')
      assert.match(await result('windows'),/y\[:1345\]/)
    }
    await p.setViewportSize({width:1440,height:900})
    console.log('PASS',file,'前后章、刷新、图表、公式、勾选记忆与手机交互')
  }
  for(const [file,graphs,math,blocks] of [
    ['03/lesson-07/pytest-basics',8,6,105],
    ['03/lesson-08/test-engine',7,9,174],
    ['03/lesson-09/fixtures-cache',2,7,63],
    ['03/lesson-10/model-tests',3,14,49],
    ['04/lesson-11/benchmark',0,12,34],
    ['04/lesson-12/quality-gate',0,1,33],
    ['04/lesson-13/fault-injection',0,0,37],
    ['04/lesson-14/reports-ci',0,0,26],
    ['05/lesson-15/yolox-nano',0,11,56],
    ['05/lesson-16/vision-tests',0,6,36],
    ['05/lesson-17/ort-optimization',1,9,29],
    ['05/lesson-18/cpp-deployment',0,0,48]
  ]){
    const url=root+'projects/testbench/module-'+file+'.html'
    await el('.neighbors .next').click()
    await p.waitForURL(url)
    assert.equal((await p.reload()).status(),200)
    await el('.outline .active').waitFor()
    if(graphs)await p.locator('.diagram svg').nth(graphs-1).waitFor()
    assert.equal(await p.locator('article h1').count(),1)
    assert.equal(await p.locator('.katex-error,.diagram strong').count(),0)
    assert.equal(await p.locator('.katex').count(),math,file)
    assert.equal(await p.locator('button.copy').count(),blocks,file)
    await p.setViewportSize({width:390,height:844})
    await p.waitForTimeout(250)
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),file)
    await p.setViewportSize({width:1440,height:900})
    console.log('PASS',file,graphs,'Mermaid',math,'公式',blocks,'代码块')
  }
  await search('质量门禁')
  await el('.sidebar .search').click()
  await el('.library input').fill('动态维度契约演示')
  const backendPage=base+'projects/testbench/module-02/lesson-05/backends.html'
  await el('.results a[href="'+backendPage+'"]').click()
  await p.waitForURL(origin+backendPage)
  await search('滑动窗口')
  await p.keyboard.press('Control+k')
  await el('.library input').fill('run_tests.py')
  await el('.results a[href="'+chapter+'"]').click()
  await p.waitForURL(origin+chapter)
  await loaded()
  await el('.neighbors .next').click()
  await p.waitForURL(root+modulePath+'lesson-02/eon-data.html')
  await el('.tree a[href="'+chapter+'"]').click()
  await p.waitForURL(origin+chapter)
  await loaded()
  const stateKey=base==='/'?'handbook-v1':'handbook-v1:'+base
  assert.ok(await p.evaluate(key=>JSON.parse(localStorage.getItem(key)).saved.includes('projects/testbench/module-01/lesson-01/run-tests'),stateKey))
  const svg=modulePath+'lesson-01/assets/kpi.svg'
  const attachment=await p.request.get(root+svg)
  assert.equal(attachment.status(),200)
  assert.deepEqual(await attachment.body(),fs.readFileSync('docs/'+svg))
  assert.ok(await p.evaluate(()=>[...document.fonts].some(f=>f.family.includes('KaTeX')&&f.status==='loaded')))
  console.log('PASS 首页、导航、刷新、跨章搜索、字体、附件下载、HTML 沙箱和下载',root)
  if(dev){
    temp=fs.mkdtempSync(path.resolve('docs/projects/zz-check-'))
    const id='projects/'+path.basename(temp)
    const root=id+'/m1/l1/deep'
    const input=fs.mkdtempSync(path.resolve('imports/check-'))
    const write=(name,text)=>fs.writeFileSync(path.join(input,name),text)
    const add=(...args)=>{
      const r=spawnSync(process.execPath,['scripts/course.mjs',...args],{encoding:'utf8'})
      assert.equal(r.status,0,r.stderr)
    }
    try{
      write('demo.svg','<svg xmlns="http://www.w3.org/2000/svg" width="100" height="30"><rect width="90" height="20" fill="red"/></svg>')
      write('dot.png',Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=','base64'))
      write('temp.md',[
        '# 临时验收','## 临时标题','测试词 ValidateSearchXYZ','![[demo.svg]]','![点](dot.png)',
        '公式 $x^2$','[[../index|课程介绍]]',
        '~~~mermaid\nsequenceDiagram\nA->>B: Hello\n~~~',
        '<Quiz question="手动复习">\n\n独立答案\n\n</Quiz>'
      ].join('\n\n'))
      add('group',id,'--title','临时项目','--order','9999999')
      add('group',id+'/m1','--title','临时模块')
      add('group',id+'/m1/l1','--title','临时课程')
      add('add',root+'/sample','--md',path.join(input,'temp.md'))
      await p.waitForTimeout(2000)
      await p.goto(origin+base+'?home')
      const sampleLink=el('.home a[href="'+base+root+'/sample.html"]')
      await sampleLink.waitFor()
      const previous=await sampleLink.evaluate(a=>a.previousElementSibling.href)
      await search('ValidateSearchXYZ')
      await p.goto(previous)
      await el('.neighbors .next').click()
      await p.waitForURL('**/sample.html')
      await el('.article img').waitFor()
      await el('.article .diagram svg').waitFor()
      await el('.article .katex').waitFor()
      assert.match(await el('.article a:not(.header-anchor)').innerText(),/课程介绍/)
      await el('.quiz summary').click()
      assert.match(await el('.quiz').innerText(),/独立答案/)
      assert.equal(await p.locator('.tree .ancestor').count(),4)
      assert.equal(await p.locator('.article img').count(),2)
      await p.waitForFunction(()=>[...document.querySelectorAll('.article img')].every(i=>i.naturalWidth>0))
      await el('.article img').click()
      await el('.zoom[open]').waitFor()
      await p.keyboard.press('Escape')
      fs.appendFileSync(path.join(temp,'m1/l1/deep/sample.md'),'\n\n热更新校验XYZ\n')
      await p.locator('.article').getByText('热更新校验XYZ').waitFor()
      await search('热更新校验XYZ')
      await el('.neighbors a').click()
      await p.waitForURL(previous)
      console.log('PASS 增量导入、五级目录、前后章、PNG、SVG、放大、Markdown 热更新和索引')
    }finally{fs.rmSync(input,{recursive:true,force:true})}
  }
  await p.setViewportSize({width:390,height:844})
  await p.waitForTimeout(400)
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  await button('本章目录').click()
  await el('.outline').waitFor()
  await p.keyboard.press('Escape')
  await button('课程侧栏').click()
  await el('.sidebar').waitFor()
  await p.keyboard.press('Escape')
  await button('全站搜索').click()
  await el('.library input').fill('自动化测试的总入口')
  await el('.results a[href="'+chapter+'"]').click()
  await p.waitForURL(origin+chapter)
  assert.deepEqual(external,[])
  assert.deepEqual(errors,[])
  console.log('PASS 手机布局，无站外请求、无脚本异常',origin)
}catch(e){
  console.error('URL',p.url(),'Errors',errors,'External',external)
  await p.screenshot({path:'test-results/failure.png'})
  throw e
}finally{
  await browser.close()
  server?.httpServer.close()
  if(temp)fs.rmSync(temp,{recursive:true,force:true})
}
