import fs from 'node:fs'
import path from 'node:path'

// These substitutions apply only to the reviewed lessons and their matching
// HTML archives. New content is checked separately, never silently rewritten.
const substitutions = [
  ['假设爱立信的一名算法工程师','假设一名算法工程师'],
  ['前者是算法项目，后者才是爱立信招聘的岗位所需要的工程项目。','前者侧重算法，后者侧重测试工程。'],
  ['这是爱立信岗位最核心的 Pipeline。','这是测试平台的核心 Pipeline。'],
  ['这是岗位最核心的 Pipeline。','这是测试平台的核心 Pipeline。'],
  ['这一部分对应爱立信 JD 中非常重要的一句话','这一部分的工程目标是'],
  ['与爱立信 JD 的对应关系','测试能力与项目实现的对应关系'],
  ['项目与岗位之间','项目与测试能力之间'],
  ['爱立信岗位要求','测试能力'],
  ['岗位要求','测试能力'],
  ['我使用 CNN','使用 CNN'],
  ['我构建了一套','构建了一套'],
  ['我开展了一个面向 AI 模型的自动化测试与推理性能验证平台项目，','该自动化测试与推理性能验证平台面向 AI 模型，'],
  ['项目采用了 AI 辅助开发，目前我重点进行源码学习、实验复现和独立扩展。','项目采用了 AI 辅助开发。'],
  ['你提到的这些知识','这些知识'],
  ['这部分直接对应爱立信岗位的测试能力要求。','这部分涉及数据质量测试。'],
  ['并不是爱立信规定的标准','并非通用标准'],
  ['这些知识如何服务于爱立信测试岗位','如何将这些知识用于数据质量测试'],
  ['由于我们的主要目标是应聘爱立信 AI 测试平台开发岗位，','从 AI 测试平台开发的角度看，'],
  ['这部分对于爱立信岗位非常重要。','这部分对于模型测试非常重要。'],
  ['这正是爱立信 JD 所要求的','测试设计需要做到'],
  ['个人技术学习笔记','技术学习笔记'],
  ['你 GitHub 仓库','项目仓库'],
  ['你的项目','该项目'],
  ['你的模型','该模型'],
  ['你的本地环境','本地环境'],
  ['你的 P0 项目','该 P0 项目'],
  ['你的实际源码','项目实际源码'],
  ['你的真实模型源码','实际模型源码'],
  ['你的当前 Autoencoder','当前 Autoencoder'],
  ['你的 ',' '],
  ['D:\\AI-Model-TestBench\\','C:\\example\\AI-Model-TestBench\\']
]

export function publicLesson(text) {
  return substitutions.reduce((s,[before,after])=>s.replaceAll(before,after),text)
    .replace(/你简历中的 P0 行覆盖率[^。\n]*。/g,'P0 行覆盖率与分支覆盖率均可通过这类统计获得。')
    .replace(/\[([^\]\n]*)\]\(https:\/\/github\.com\/corefrank\/[^)\n]+\)/gi,'\x60$1\x60')
    .replace(/<a href="https:\/\/github\.com\/corefrank\/[^"]+">([^<]+)<\/a>/gi,'<code>$1</code>')
}

const reviewedLessons = new Set([
  'projects/testbench/module-02/lesson-04/artifacts-onnx.md',
  'projects/testbench/module-02/lesson-05/backends.md',
  'projects/testbench/module-02/lesson-06/task-adapter.md',
  'projects/testbench/module-03/lesson-07/pytest-basics.md',
  'projects/testbench/module-03/lesson-08/test-engine.md',
  'projects/testbench/module-03/lesson-09/fixtures-cache.md',
  'projects/testbench/module-03/lesson-10/model-tests.md',
  'projects/testbench/module-04/lesson-11/benchmark.md',
  'projects/testbench/module-04/lesson-12/quality-gate.md',
  'projects/testbench/module-04/lesson-13/fault-injection.md',
  'projects/testbench/module-04/lesson-14/reports-ci.md',
  'projects/testbench/module-05/lesson-15/yolox-nano.md',
  'projects/testbench/module-05/lesson-16/vision-tests.md',
  'projects/testbench/module-05/lesson-17/ort-optimization.md',
  'projects/testbench/module-05/lesson-18/cpp-deployment.md'
])

function publicReviewedLesson(text) {
  return text
    .replaceAll('对于爱立信岗位','对于模型测试')
    .replaceAll('模型部署岗位','模型部署')
    .replaceAll('爱立信测试平台岗位','测试平台开发')
    .replaceAll('AI 测试平台岗位','AI 测试平台开发')
    .replaceAll('招聘 JD 的核心职责','测试平台的核心职责')
    .replaceAll('阅读岗位最相关的','阅读与测试平台开发最相关的')
    .replaceAll('这些简历上的实验结果','这些实验结果')
    .replaceAll('岗位核心实战','测试平台核心实战')
    .replaceAll('整个项目针对岗位最重要的模块','整个项目中测试平台开发最重要的模块')
    .replaceAll('而不是简历上的数字本身','而不是数字本身')
    .replaceAll('与爱立信 AI 测试平台开发岗位匹配度最高','与 AI 测试平台开发最相关')
    .replace(/\[\x60?([^\]\n\x60]+)\x60?\]\(https:\/\/github\.com\/corefrank\/[^)\n]+\)/gi,'\x60$1\x60')
}

export function preparePublic(source,stage) {
  function visit(dir){
    for(const item of fs.readdirSync(dir,{withFileTypes:true})){
      if(item.name.startsWith('.'))continue
      const file=path.join(dir,item.name)
      const relative=path.relative(source,file).replaceAll('\\','/')
      const target=path.join(stage,relative)
      if(item.isSymbolicLink())throw Error('请先检查符号链接 '+relative)
      if(item.isDirectory()){visit(file);continue}
      fs.mkdirSync(path.dirname(target),{recursive:true})
      if(/^projects\/testbench\/module-01\/lesson-0[123]\/(?:assets\/)?(?:overview|run-tests|eon-data|autoencoder)\.(?:md|html\.txt)$/.test(relative)){
        fs.writeFileSync(target,publicLesson(fs.readFileSync(file,'utf8')))
      }else if(reviewedLessons.has(relative)){
        fs.writeFileSync(target,publicReviewedLesson(fs.readFileSync(file,'utf8')))
      }else fs.copyFileSync(file,target)
    }
  }
  visit(source)
}
