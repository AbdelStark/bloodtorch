import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, mkdtempSync, readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium, firefox, webkit } from 'playwright'
import { writeTiny } from './tiny.mjs'

const root = join(dirname(fileURLToPath(import.meta.url)), '../..')
const dist = join(root, 'site/dist')
const tinyDir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
const reference = process.argv.includes('--reference')
writeTiny(tinyDir)

function bloodEnv() {
  const env = { ...process.env }
  const clang = '/opt/homebrew/opt/llvm/bin/clang'
  const ld = '/opt/homebrew/bin/wasm-ld'
  if (!env.BLOOD_CC && spawnSync('test', ['-f', clang]).status === 0) env.BLOOD_CC = clang
  if (!env.BLOOD_WASM_LD_REAL && spawnSync('test', ['-f', ld]).status === 0) env.BLOOD_WASM_LD_REAL = ld
  env.BLOOD_WASM_LD = join(root, 'wasm/wasm-ld')
  env.PATH = `${join(process.env.HOME ?? '', '.blood/bin')}:${env.PATH ?? ''}`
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

function nativeBytes(dir, prompt) {
  const result = spawnSync('blood', [
    'run', '--release', 'bt.cli.main', '--', 'run', dir,
    '--prompt', prompt, '--seed', '1', '--max-new-tokens', '8', '--temperature', '0',
  ], { cwd: root, env: bloodEnv(), encoding: 'buffer' })
  if (result.status !== 0) throw new Error(`native run failed\n${result.stderr.toString()}`)
  return result.stdout
}

function idsFromBytes(bytes) {
  return [...bytes]
}

function bytesFromText(text) {
  const bytes = []
  for (const char of text) {
    const code = char.codePointAt(0)
    if (code === 0xfffd) throw new Error('generated text lost a byte to UTF-8 replacement')
    if (code > 255) throw new Error(`generated text has a non-byte scalar ${code}`)
    bytes.push(code)
  }
  return Buffer.from(bytes)
}

async function launch(name) {
  if (name === 'webkit') {
    const dir = mkdtempSync(join(tmpdir(), 'bt-webkit-'))
    const context = await webkit.launchPersistentContext(dir, { headless: true })
    return { context, close: () => context.close() }
  }
  const launcher = name === 'firefox' ? firefox : chromium
  const browser = await launcher.launch({ headless: true })
  const context = await browser.newContext()
  return { context, close: async () => { await context.close(); await browser.close() } }
}

async function withPlayground(name, port, body) {
  const session = await launch(name)
  try {
    const page = session.context.pages()[0] ?? await session.context.newPage()
    const violations = []
    await page.addInitScript(() => {
      window.__csp = []
      document.addEventListener('securitypolicyviolation', (event) => {
        window.__csp.push({
          blockedURI: event.blockedURI,
          violatedDirective: event.violatedDirective,
        })
      })
    })
    page.on('console', (msg) => {
      if (msg.type() === 'error' && /content security policy/i.test(msg.text())) {
        violations.push(msg.text())
      }
    })
    await page.goto(`http://127.0.0.1:${port}/playground.html`)
    await body(page, violations)
    const recorded = await page.evaluate(() => window.__csp ?? [])
    if (recorded.length || violations.length) {
      throw new Error(`${name} CSP: ${JSON.stringify(recorded.concat(violations))}`)
    }
  } finally {
    await session.close()
  }
}

async function waitReady(page) {
  await page.waitForFunction(() => document.getElementById('status')?.textContent.startsWith('Ready:'), null, { timeout: 120000 })
}

async function generate(page) {
  await page.fill('#prompt', 'x')
  await page.fill('#temperature', '0')
  await page.fill('#max-new', '8')
  await page.fill('#seed', '1')
  await page.click('#generate')
  await page.waitForFunction(() => document.getElementById('status')?.textContent === 'Generation finished.', null, { timeout: 180000 })
  return page.locator('#output').textContent()
}

async function loadHub(page) {
  await page.waitForFunction(() => {
    const button = document.getElementById('download')
    return button && !button.disabled
  })
  await page.click('#download')
  await waitReady(page)
}

async function loadLocal(page, dir) {
  await page.check('input[name="source"][value="local"]')
  await page.setInputFiles('#files', [
    join(dir, 'config.json'),
    join(dir, 'model.safetensors'),
    join(dir, 'tokenizer.json'),
    join(dir, 'tokenizer_config.json'),
  ])
  await page.click('#load-local')
  await waitReady(page)
}

async function tinyIdsMatchNative(name, port, source, expected) {
  await withPlayground(name, port, async (page) => {
    if (source === 'hub') await loadHub(page)
    else await loadLocal(page, tinyDir)
    const text = await generate(page)
    const actual = bytesFromText(text)
    if (!actual.equals(expected)) {
      throw new Error(`${name} ${source} text ${actual.toString('hex')} != native ${expected.toString('hex')}`)
    }
    const ids = idsFromBytes(actual)
    const nativeIds = idsFromBytes(expected)
    if (JSON.stringify(ids) !== JSON.stringify(nativeIds)) {
      throw new Error(`${name} ${source} ids ${ids} != native ${nativeIds}`)
    }
    if (ids.length !== 8) throw new Error(`${name} ${source} produced ${ids.length} tokens`)
  })
  console.log(`ok ${name} ${source} ids match native`)
}

async function cspViolationFailsTheTest(port) {
  const session = await launch('chromium')
  try {
    const page = session.context.pages()[0] ?? await session.context.newPage()
    await page.addInitScript(() => {
      window.__csp = []
      document.addEventListener('securitypolicyviolation', (event) => {
        window.__csp.push(event.violatedDirective)
      })
    })
    await page.goto(`http://127.0.0.1:${port}/playground.html`)
    await page.evaluate(() => {
      const script = document.createElement('script')
      script.textContent = 'window.__inline = 1'
      document.body.append(script)
    })
    const recorded = await page.evaluate(() => window.__csp ?? [])
    if (!recorded.length) throw new Error('inline script did not raise a CSP violation')
  } finally {
    await session.close()
  }
  console.log('ok cspViolationFailsTheTest')
}

async function referenceCheckpoint(port) {
  const dir = join(root, '.cache/models/smollm2-135m-instruct')
  for (const name of ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json']) {
    if (!existsSync(join(dir, name))) throw new Error(`${name} is missing from the SmolLM2 cache`)
  }
  const expected = nativeBytes(dir, 'x')
  await withPlayground('chromium', port, async (page) => {
    await loadLocal(page, dir)
    const text = await generate(page)
    if (text !== expected.toString('utf8')) {
      throw new Error(`reference text ${JSON.stringify(text)} != native ${JSON.stringify(expected.toString('utf8'))}`)
    }
    const tokens = await page.locator('#speed').textContent()
    if (!tokens.startsWith('8 tokens')) throw new Error(`reference run reported ${tokens}`)
  })
  console.log('ok reference checkpoint eight greedy tokens')
}

ensureBuild()
const expected = nativeBytes(tinyDir, 'x')
const { server, port } = await startServer()
try {
  await cspViolationFailsTheTest(port)
  for (const name of ['chromium', 'firefox', 'webkit']) {
    await tinyIdsMatchNative(name, port, 'hub', expected)
    await tinyIdsMatchNative(name, port, 'local', expected)
  }
  if (reference) await referenceCheckpoint(port)
  console.log('playground engine tests: ok')
} finally {
  server.close()
}
