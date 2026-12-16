import fs from 'node:fs'
import path from 'node:path'
import {build} from 'vitepress'
import {preparePublic} from './public-content.mjs'

// Build from a separate tree so VitePress, its data loader and buildEnd all
// see the same files. Never edit the Vault or share inputs with a running dev server.
const publishing = (process.env.HANDBOOK_BASE || '/') !== '/'
delete process.env.HANDBOOK_PUBLIC_SRC
let stage
try {
  if (publishing) {
    fs.mkdirSync('test-results', {recursive:true})
    stage = fs.mkdtempSync(path.resolve('test-results/public-'))
    preparePublic('docs', stage)
    process.env.HANDBOOK_PUBLIC_SRC = stage
  }
  await build('docs')
} finally {
  if (stage) fs.rmSync(stage, {recursive:true, force:true})
}
