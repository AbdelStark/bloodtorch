import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdtempSync, readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { cdp, evaluate, withPage } from './chrome.mjs'
import { writeTiny } from './tiny.mjs'

const root = join(dirname(fileURLToPath(import.meta.url)), '../..')
const dist = join(root, 'site/dist')
const tinyDir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
writeTiny(tinyDir)

function bloodEnv() {
  const env = { ...process.env }
  const clang = '/opt/homebrew/opt/llvm/bin/clang'
  const ld = '/opt/homebrew/bin/wasm-ld'
  if (!env.BLOOD_CC && spawnSync('test', ['-f', clang]).status === 0) env.BLOOD_CC = clang
  if (!env.BLOOD_WASM_LD_REAL && spawnSync('test', ['-f', ld]).status === 0) env.BLOOD_WASM_LD_REAL = ld
  env.BLOOD_WASM_LD = join(root, 'wasm/wasm-ld')
  return env
}

function run(command, args, cwd = root) {
  const result = spawnSync(command, args, { cwd, env: bloodEnv(), encoding: 'utf8' })
  if (result.status !== 0) throw new Error(`${command} ${args.join(' ')} failed\n${result.stdout}${result.stderr}`)
}

function ensureBuild() {
  run('blood', ['build', '--target', 'wasm32-unknown-unknown', '--emit', 'cdylib', '-o', join(root, 'wasm/bloodtorch.wasm'), '--release'], join(root, 'wasm'))
  run('sh', [join(root, 'site/demo/build.sh')])
  run(process.execPath, [join(root, 'site/build.mjs')])
}

function mime(path) {
  return {
    '.html': 'text/html; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.json': 'application/json',
    '.wasm': 'application/wasm',
    '.css': 'text/css; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.woff2': 'font/woff2',
    '.png': 'image/png',
    '.ico': 'image/x-icon',
  }[extname(path)] ?? 'application/octet-stream'
}

function tinyManifest() {
  const files = ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'].map((path) => {
    const bytes = readFileSync(join(tinyDir, path))
    return { path, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }
  })
  return {
    schema: 'bloodtorch.models.v1',
    models: [{
      repo: 'HuggingFaceTB/SmolLM2-135M-Instruct',
      revision: 'test',
      license: 'apache-2.0',
      baseUrl: '/tiny/',
      files,
    }],
  }
}

function startServer() {
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1')
    if (url.pathname === '/data/models.json') {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify(tinyManifest()))
      return
    }
    if (url.pathname.startsWith('/tiny/')) {
      const file = join(tinyDir, url.pathname.slice('/tiny/'.length))
      if (!existsSync(file)) {
        res.writeHead(404)
        res.end()
        return
      }
      res.writeHead(200, { 'content-type': 'application/octet-stream', 'content-length': statSync(file).size })
      createReadStream(file).pipe(res)
      return
    }
    const path = join(dist, url.pathname === '/' ? 'playground.html' : url.pathname.slice(1))
    if (!path.startsWith(dist) || !existsSync(path) || statSync(path).isDirectory()) {
      res.writeHead(404)
      res.end()
      return
    }
    res.writeHead(200, { 'content-type': mime(path) })
    createReadStream(path).pipe(res)
  })
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }))
  })
}

async function waitFor(ws, sessionId, expression, timeout = 30000) {
  const deadline = Date.now() + timeout
  while (Date.now() < deadline) {
    const value = await evaluate(ws, sessionId, expression)
    if (value) return value
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
  const status = await evaluate(ws, sessionId, `document.getElementById('status')?.textContent ?? ''`)
  throw new Error(`timed out waiting for ${expression}: ${status}`)
}

async function key(ws, sessionId, keyName, extras = {}) {
  const text = keyName === 'Enter' ? '\r' : keyName === ' ' ? ' ' : undefined
  await cdp(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', key: keyName, text, ...extras }, sessionId)
  await cdp(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: keyName, ...extras }, sessionId)
}

async function typeText(ws, sessionId, text) {
  for (const char of text) {
    await cdp(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', text: char, key: char }, sessionId)
    await cdp(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: char }, sessionId)
  }
}

async function focusId(ws, sessionId, id) {
  await evaluate(ws, sessionId, `document.getElementById(${JSON.stringify(id)}).focus()`)
}

async function loadTiny(ws, sessionId) {
  await waitFor(ws, sessionId, `document.getElementById('download') && !document.getElementById('download').disabled`)
  await evaluate(ws, sessionId, `document.getElementById('download').click()`)
  await waitFor(ws, sessionId, `document.getElementById('status').textContent.startsWith('Ready:')`)
}

async function generateOnce(ws, sessionId, seed) {
  await evaluate(ws, sessionId, `{
    document.getElementById('prompt').value = 'x';
    document.getElementById('temperature').value = '0';
    document.getElementById('max-new').value = '8';
    document.getElementById('seed').value = ${JSON.stringify(String(seed))};
    document.getElementById('generate').click();
  }`)
  await waitFor(ws, sessionId, `document.getElementById('status').textContent === 'Generation finished.'`)
  return evaluate(ws, sessionId, `({
    text: document.getElementById('output').textContent,
    seed: document.getElementById('seed-out').textContent,
    html: document.getElementById('output').innerHTML,
  })`)
}

async function textWithImgOnerrorRendersAsText(port) {
  await withPage(`http://127.0.0.1:${port}/playground.html`, async ({ ws, sessionId }) => {
    await waitFor(ws, sessionId, `document.getElementById('output')`)
    const report = await evaluate(ws, sessionId, `(async () => {
      const page = await import(new URL('js/playground.mjs', location.href).href);
      const output = document.getElementById('output');
      output.replaceChildren();
      page.insertGenerated(output, '<img src=x onerror="window.__xss=1">');
      return {
        text: output.textContent,
        html: output.innerHTML,
        images: output.querySelectorAll('img').length,
        xss: window.__xss ?? null,
      };
    })()`)
    if (report.images !== 0) throw new Error('generated markup created an image element')
    if (report.xss !== null) throw new Error('generated markup ran a script')
    if (report.text !== '<img src=x onerror="window.__xss=1">') throw new Error(`text was ${report.text}`)
    if (report.html.includes('<img')) throw new Error('output parsed HTML')
  })
  console.log('ok textWithImgOnerrorRendersAsText')
}

async function allControlsWorkByKeyboard(port) {
  await withPage(`http://127.0.0.1:${port}/playground.html`, async ({ ws, sessionId }) => {
    await waitFor(ws, sessionId, `document.getElementById('download') && !document.getElementById('download').disabled`)
    await focusId(ws, sessionId, 'download')
    await key(ws, sessionId, 'Enter', { code: 'Enter', windowsVirtualKeyCode: 13 })
    await waitFor(ws, sessionId, `document.getElementById('status').textContent.startsWith('Ready:')`)
    await focusId(ws, sessionId, 'prompt')
    await evaluate(ws, sessionId, `document.getElementById('prompt').value = ''`)
    await typeText(ws, sessionId, 'x')
    await focusId(ws, sessionId, 'temperature')
    await focusId(ws, sessionId, 'top-p')
    await focusId(ws, sessionId, 'max-new')
    await evaluate(ws, sessionId, `document.getElementById('max-new').value = '4'`)
    await focusId(ws, sessionId, 'seed')
    await evaluate(ws, sessionId, `document.getElementById('seed').value = '3'`)
    await focusId(ws, sessionId, 'generate')
    await key(ws, sessionId, 'Enter', { code: 'Enter', windowsVirtualKeyCode: 13 })
    await waitFor(ws, sessionId, `document.getElementById('status').textContent === 'Generation finished.' || document.getElementById('stop').disabled === false`)
    await focusId(ws, sessionId, 'stop')
    await key(ws, sessionId, ' ', { code: 'Space', windowsVirtualKeyCode: 32 })
    await waitFor(ws, sessionId, `document.getElementById('status').textContent === 'Generation finished.' || document.getElementById('status').textContent.startsWith('Stopping')`)
    await waitFor(ws, sessionId, `document.getElementById('generate').disabled === false`)
    await focusId(ws, sessionId, 'clear')
    await key(ws, sessionId, 'Enter', { code: 'Enter', windowsVirtualKeyCode: 13 })
    await waitFor(ws, sessionId, `document.getElementById('status').textContent === 'Cache cleared.'`)
    const local = await evaluate(ws, sessionId, `document.querySelector('input[name="source"][value="local"]').focus(); document.activeElement.value`)
    if (local !== 'local') throw new Error('local source radio did not take keyboard focus')
  })
  console.log('ok allControlsWorkByKeyboard')
}

async function displayedSeedReproducesARun(port) {
  await withPage(`http://127.0.0.1:${port}/playground.html`, async ({ ws, sessionId }) => {
    await loadTiny(ws, sessionId)
    const first = await generateOnce(ws, sessionId, 11)
    const second = await generateOnce(ws, sessionId, 11)
    if (!first.seed.includes('11') || first.seed !== second.seed) throw new Error(`seed display differed: ${first.seed} vs ${second.seed}`)
    if (first.text !== second.text) throw new Error(`seed 11 diverged: ${first.text} vs ${second.text}`)
    if (!first.text) throw new Error('seeded run produced no text')
  })
  console.log('ok displayedSeedReproducesARun')
}

async function accessibilityCheckReportsNoSeriousIssue(port) {
  await withPage(`http://127.0.0.1:${port}/playground.html`, async ({ ws, sessionId }) => {
    await waitFor(ws, sessionId, `document.getElementById('download')`)
    const issues = await evaluate(ws, sessionId, `(() => {
      const serious = [];
      if (document.documentElement.lang !== 'en') serious.push('html lang is missing');
      const named = (el) => (el.getAttribute('aria-label') || el.getAttribute('aria-labelledby') || el.labels?.[0]?.textContent || el.textContent || el.value || '').trim();
      for (const el of document.querySelectorAll('button, input, textarea, select, a[href]')) {
        if (el.closest('[hidden]')) continue;
        if (!named(el)) serious.push((el.id || el.tagName) + ' has no accessible name');
      }
      for (const img of document.querySelectorAll('img')) {
        if (!img.getAttribute('alt')) serious.push('image missing alt');
      }
      if (!document.getElementById('status')?.getAttribute('aria-live')) serious.push('status is not announced');
      if (!document.getElementById('output')?.getAttribute('aria-live')) serious.push('output is not announced');
      return serious;
    })()`)
    if (issues.length) throw new Error(`accessibility: ${issues.join('; ')}`)
  })
  console.log('ok accessibilityCheckReportsNoSeriousIssue')
}

ensureBuild()
const { server, port } = await startServer()
try {
  await textWithImgOnerrorRendersAsText(port)
  await allControlsWorkByKeyboard(port)
  await displayedSeedReproducesARun(port)
  await accessibilityCheckReportsNoSeriousIssue(port)
  console.log('playground browser tests: ok')
} finally {
  server.close()
}
