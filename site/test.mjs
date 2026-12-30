#!/usr/bin/env node
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync, renameSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const dist = join(root, 'site/dist/index.html')

function runBuild() {
  return spawnSync(process.execPath, [join(root, 'site/build.mjs')], { cwd: root, encoding: 'utf8' })
}

function fail(message) {
  throw new Error(message)
}

function withMissing(path, body) {
  const full = join(root, path)
  const hidden = `${full}.missing`
  if (!existsSync(full)) fail(`${path} is already missing`)
  renameSync(full, hidden)
  try { body() } finally { renameSync(hidden, full) }
}

try {
  const built = runBuild()
  if (built.status !== 0) fail(`the site did not build\n${built.stderr}${built.stdout}`)
  if (!existsSync(dist)) fail('site/dist/index.html is missing')
  const landing = readFileSync(dist, 'utf8')
  if (!landing.includes('The theorems are about the Lean model')) fail('the proof section does not say that the theorems are about the model')
  if (!landing.includes('Differential tests connect it to the code')) fail('the proof section does not say that differential tests connect the model to the code')
  if (!landing.includes('https://huggingface.co')) fail('the content security policy does not allow Hugging Face')
  if (!/connect-src[^"]*huggingface\.co/.test(landing)) fail('connect-src does not include Hugging Face')

  withMissing('spec/axioms.txt', () => {
    const missing = runBuild()
    if (missing.status === 0) fail('the build succeeded without spec/axioms.txt')
    if (!`${missing.stderr}${missing.stdout}`.includes('spec/axioms.txt is missing')) fail('the missing axiom audit did not name spec/axioms.txt')
  })

  withMissing('bench/snapshots/kernels-vectorized.json', () => {
    const missing = runBuild()
    if (missing.status === 0) fail('the build succeeded without bench/snapshots/kernels-vectorized.json')
    if (!`${missing.stderr}${missing.stdout}`.includes('bench/snapshots/kernels-vectorized.json is missing')) {
      fail('the missing snapshot did not name bench/snapshots/kernels-vectorized.json')
    }
  })

  const rebuilt = runBuild()
  if (rebuilt.status !== 0) fail(`the site did not rebuild after the missing-input checks\n${rebuilt.stderr}${rebuilt.stdout}`)
  console.log('site test: ok')
} catch (error) {
  console.error(`site test: ${error.message}`)
  process.exit(1)
}
