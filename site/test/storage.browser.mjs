import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdtempSync, readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { writeTiny } from './tiny.mjs'

const root = join(dirname(fileURLToPath(import.meta.url)), '../..')
const tinyDir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
writeTiny(tinyDir)

function ensureModule() {
  const env = { ...process.env }
  const clang = '/opt/homebrew/opt/llvm/bin/clang'
  const ld = '/opt/homebrew/bin/wasm-ld'
  if (!env.BLOOD_CC && spawnSync('test', ['-f', clang]).status === 0) env.BLOOD_CC = clang
  if (!env.BLOOD_WASM_LD_REAL && spawnSync('test', ['-f', ld]).status === 0) env.BLOOD_WASM_LD_REAL = ld
  env.BLOOD_WASM_LD = join(root, 'wasm/wasm-ld')
  const built = spawnSync('blood', ['build', '--target', 'wasm32-unknown-unknown', '--emit', 'cdylib', '-o', join(root, 'wasm/bloodtorch.wasm'), '--release'], {
    cwd: join(root, 'wasm'),
    env,
    encoding: 'utf8',
  })
  if (built.status !== 0) throw new Error(`wasm build failed\n${built.stdout}${built.stderr}`)
}

function chromePath() {
  const candidates = [
    process.env.CHROME,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean)
  for (const path of candidates) if (existsSync(path)) return path
  throw new Error('Chrome is required for the storage browser tests')
}

function mime(path) {
  return {
    '.html': 'text/html; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.json': 'application/json',
    '.wasm': 'application/wasm',
  }[extname(path)] ?? 'application/octet-stream'
}

function tinyManifest() {
  const files = ['config.json', 'model.safetensors', 'tokenizer.json'].map((path) => {
    const bytes = readFileSync(join(tinyDir, path))
    return { path, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }
  })
  return { repo: 'tiny', revision: 'test', baseUrl: '/tiny/', files }
}

function startServer() {
  let interrupt = false
  const ranges = []
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1')
    if (url.pathname === '/control/reset-interrupt' && req.method === 'POST') {
      interrupt = true
      ranges.length = 0
      res.writeHead(204)
      res.end()
      return
    }
    if (url.pathname === '/control/ranges') {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify(ranges))
      return
    }
    if (url.pathname === '/tiny/manifest.json') {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify(tinyManifest()))
      return
    }
    if (url.pathname.startsWith('/tiny/')) {
      const name = url.pathname.slice('/tiny/'.length)
      const file = join(tinyDir, name)
      if (!existsSync(file)) {
        res.writeHead(404)
        res.end()
        return
      }
      const size = statSync(file).size
      const range = req.headers.range
      if (range) ranges.push(range)
      if (interrupt && name === 'model.safetensors' && !range) {
        interrupt = false
        const cut = Math.max(1, Math.floor(size / 2))
        res.writeHead(200, { 'content-length': size, 'accept-ranges': 'bytes', 'content-type': 'application/octet-stream' })
        const stream = createReadStream(file, { start: 0, end: cut - 1 })
        stream.pipe(res)
        stream.on('end', () => res.destroy())
        return
      }
      let start = 0
      let end = size - 1
      let status = 200
      if (range) {
        const match = /^bytes=(\d+)-(\d+)?$/.exec(range)
        if (!match) {
          res.writeHead(416)
          res.end()
          return
        }
        start = Number(match[1])
        if (match[2]) end = Number(match[2])
        status = 206
      }
      const headers = {
        'content-type': 'application/octet-stream',
        'accept-ranges': 'bytes',
        'content-length': end - start + 1,
      }
      if (status === 206) headers['content-range'] = `bytes ${start}-${end}/${size}`
      res.writeHead(status, headers)
      createReadStream(file, { start, end }).pipe(res)
      return
    }
    const path = join(root, url.pathname === '/' ? 'site/test/storage.html' : url.pathname.slice(1))
    if (!path.startsWith(root) || !existsSync(path) || statSync(path).isDirectory()) {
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

async function cdp(ws, method, params = {}, sessionId) {
  const id = cdp.next++
  ws.send(JSON.stringify({ id, method, params, sessionId }))
  while (true) {
    const message = await ws.next()
    if (message.id === id) {
      if (message.error) throw new Error(`${method}: ${message.error.message}`)
      return message.result
    }
  }
}
cdp.next = 1

function openSocket(url) {
  const ws = new WebSocket(url)
  const inbox = []
  const waiters = []
  ws.addEventListener('message', (event) => {
    const data = JSON.parse(event.data)
    const waiter = waiters.shift()
    if (waiter) waiter(data)
    else inbox.push(data)
  })
  return new Promise((resolve, reject) => {
    ws.addEventListener('open', () => {
      resolve({
        send: (text) => ws.send(text),
        next() {
          if (inbox.length) return Promise.resolve(inbox.shift())
          return new Promise((res) => waiters.push(res))
        },
        close: () => ws.close(),
      })
    })
    ws.addEventListener('error', reject)
  })
}

async function waitForResult(ws, sessionId) {
  const deadline = Date.now() + 60000
  while (Date.now() < deadline) {
    const result = await cdp(ws, 'Runtime.evaluate', {
      expression: 'document.getElementById("out")?.textContent ?? ""',
      returnByValue: true,
    }, sessionId)
    const text = result.result?.value ?? ''
    if (text && text !== 'running') return JSON.parse(text)
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
  throw new Error('browser test timed out')
}

async function runCase(port, name, quota) {
  const userDir = mkdtempSync(join(tmpdir(), 'bt-chrome-'))
  const debugPort = 9200 + Math.floor(Math.random() * 500)
  const chrome = spawn(chromePath(), [
    '--headless=new',
    '--disable-gpu',
    '--no-first-run',
    `--user-data-dir=${userDir}`,
    `--remote-debugging-port=${debugPort}`,
    'about:blank',
  ], { stdio: 'ignore' })
  try {
    let version
    for (let i = 0; i < 50; i++) {
      try {
        version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json()
        break
      } catch {
        await new Promise((resolve) => setTimeout(resolve, 100))
      }
    }
    if (!version) throw new Error('Chrome did not start')
    const ws = await openSocket(version.webSocketDebuggerUrl)
    const { targetId } = await cdp(ws, 'Target.createTarget', { url: 'about:blank' })
    const { sessionId } = await cdp(ws, 'Target.attachToTarget', { targetId, flatten: true })
    await cdp(ws, 'Runtime.enable', {}, sessionId)
    await cdp(ws, 'Page.enable', {}, sessionId)
    if (quota) {
      await cdp(ws, 'Storage.overrideQuotaForOrigin', {
        origin: `http://127.0.0.1:${port}`,
        quotaSize: quota,
      }, sessionId)
    }
    await cdp(ws, 'Page.navigate', { url: `http://127.0.0.1:${port}/site/test/storage.html?case=${name}` }, sessionId)
    const report = await waitForResult(ws, sessionId)
    ws.close()
    if (!report.ok) throw new Error(`${name}: ${report.message}`)
    console.log(`ok ${name}`)
  } finally {
    chrome.kill('SIGKILL')
  }
}

ensureModule()
const { server, port } = await startServer()
try {
  await runCase(port, 'bothSourcesGiveEqualIds')
  await runCase(port, 'interruptedDownloadResumes')
  await runCase(port, 'wrongDigestDeletesTheFile')
  await runCase(port, 'quotaFailureOffersLocalFiles', 8 * 1024)
  await runCase(port, 'clearCacheRemovesStoredFiles')
  console.log('storage browser tests: ok')
} finally {
  server.close()
}
