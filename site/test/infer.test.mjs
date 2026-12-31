import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { Worker } from 'node:worker_threads'
import assert from 'node:assert/strict'
import test from 'node:test'
import { writeTiny } from './tiny.mjs'

const root = join(dirname(fileURLToPath(import.meta.url)), '../..')
const workerFile = join(root, 'site/js/infer.mjs')
const stoppingWorkerFile = join(root, 'site/test/stopping-worker.mjs')
const moduleFile = join(root, 'wasm/bloodtorch.wasm')

function ensureModule() {
  const env = { ...process.env }
  const clang = '/opt/homebrew/opt/llvm/bin/clang'
  const ld = '/opt/homebrew/bin/wasm-ld'
  if (!env.BLOOD_CC && spawnSync('test', ['-f', clang]).status === 0) env.BLOOD_CC = clang
  if (!env.BLOOD_WASM_LD_REAL && spawnSync('test', ['-f', ld]).status === 0) env.BLOOD_WASM_LD_REAL = ld
  env.BLOOD_WASM_LD = join(root, 'wasm/wasm-ld')
  const built = spawnSync('blood', ['build', '--target', 'wasm32-unknown-unknown', '--emit', 'cdylib', '-o', moduleFile, '--release'], {
    cwd: join(root, 'wasm'),
    env,
    encoding: 'utf8',
  })
  if (built.status !== 0) throw new Error(`wasm build failed\n${built.stdout}${built.stderr}`)
}

function filesFrom(dir) {
  return ['config.json', 'model.safetensors', 'tokenizer.json'].map((name) => ({
    name,
    bytes: new Uint8Array(readFileSync(join(dir, name))),
  }))
}

function startWorker(file = workerFile) {
  const worker = new Worker(file, { type: 'module' })
  const inbox = []
  const waiters = []
  worker.on('message', (msg) => {
    const waiter = waiters.shift()
    if (waiter) waiter(msg)
    else inbox.push(msg)
  })
  worker.on('error', (error) => {
    const waiter = waiters.shift()
    if (waiter) waiter({ type: 'error', code: 'worker', message: error.message, recoverable: false })
  })
  return {
    worker,
    send(msg) { worker.postMessage(msg) },
    next() {
      if (inbox.length) return Promise.resolve(inbox.shift())
      return new Promise((resolve) => waiters.push(resolve))
    },
    async collect(id) {
      const messages = []
      while (true) {
        const msg = await this.next()
        messages.push(msg)
        if (msg.id === id && (msg.type === 'ready' || msg.type === 'done' || msg.type === 'error')) return messages
      }
    },
    async close() { await worker.terminate() },
  }
}

async function loadTiny(session, dir, extra = {}) {
  session.send({ v: 1, type: 'load', id: 'load', source: filesFrom(dir), maxSeq: 64, module: pathToFileURL(moduleFile).href, ...extra })
  const messages = await session.collect('load')
  return messages.at(-1)
}

test('protocol generates tokens from the tiny model', async () => {
  ensureModule()
  const dir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
  writeTiny(dir)
  const session = startWorker()
  try {
    const ready = await loadTiny(session, dir)
    assert.equal(ready.type, 'ready', ready.message)
    assert.equal(ready.name, 'llama')
    session.send({
      v: 1, type: 'generate', id: 'gen', prompt: 'x', raw: true, maxNew: 8, temperature: 0, topP: 1, seed: 1,
    })
    const messages = await session.collect('gen')
    const tokens = messages.filter((msg) => msg.type === 'token')
    const done = messages.at(-1)
    assert.equal(done.type, 'done')
    assert.equal(done.reason, 'length')
    assert.equal(done.tokens, 8)
    assert.equal(tokens.length, 8)
    assert.equal(done.seed, '1')
    assert.equal(done.timings?.schema, 'bloodtorch.timings.v1')
    // More than the first buffer of the worker holds.
    assert.equal(done.timings.layers.length, 11)
    const again = startWorker()
    try {
      const againReady = await loadTiny(again, dir)
      assert.equal(againReady.type, 'ready', againReady.message)
      again.send({
        v: 1, type: 'generate', id: 'gen2', prompt: 'x', raw: true, maxNew: 8, temperature: 0, topP: 1, seed: 1,
      })
      const second = await again.collect('gen2')
      assert.equal(second.at(-1).text, done.text)
    } finally {
      await again.close()
    }
  } finally {
    await session.close()
  }
})

test('stop takes effect within one token', async () => {
  ensureModule()
  const dir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
  writeTiny(dir)
  // The main thread cannot time a `stop`: the tiny model is faster than a message between threads.
  const session = startWorker(stoppingWorkerFile)
  try {
    const loaded = await loadTiny(session, dir)
    assert.equal(loaded.type, 'ready', loaded.message)
    session.send({
      v: 1, type: 'generate', id: 'gen', prompt: 'x', raw: true, maxNew: 64, temperature: 0, topP: 1, seed: 1,
    })
    const messages = await session.collect('gen')
    const done = messages.at(-1)
    assert.equal(done.type, 'done')
    assert.equal(done.reason, 'stop')
    assert.equal(done.tokens, 1)
  } finally {
    await session.close()
  }
})

test('a missing seed is drawn and reported', async () => {
  ensureModule()
  const dir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
  writeTiny(dir)
  const session = startWorker()
  try {
    const loaded = await loadTiny(session, dir)
    assert.equal(loaded.type, 'ready', loaded.message)
    session.send({
      v: 1, type: 'generate', id: 'gen', prompt: 'x', raw: true, maxNew: 2, temperature: 0, topP: 1,
    })
    const done = (await session.collect('gen')).at(-1)
    assert.equal(done.type, 'done')
    assert.match(done.seed, /^[0-9]+$/)
  } finally {
    await session.close()
  }
})

test('an injected trap is recoverable and the next run succeeds', async () => {
  ensureModule()
  const dir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
  writeTiny(dir)
  const trapFile = join(dir, 'trap.wasm')
  writeFileSync(trapFile, Buffer.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00,
    0x07, 0x13, 0x01, 0x0f, ...Buffer.from('bt_abi_version'),
    0x00, 0x00,
    0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b,
  ]))
  const session = startWorker()
  try {
    session.send({ v: 1, type: 'load', id: 'trap', source: filesFrom(dir), maxSeq: 64, module: pathToFileURL(trapFile).href })
    const trapped = (await session.collect('trap')).at(-1)
    assert.equal(trapped.type, 'error')
    assert.equal(trapped.recoverable, true)
    const ready = await loadTiny(session, dir)
    assert.equal(ready.type, 'ready', ready.message)
    session.send({
      v: 1, type: 'generate', id: 'gen', prompt: 'x', raw: true, maxNew: 2, temperature: 0, topP: 1, seed: 1,
    })
    const done = (await session.collect('gen')).at(-1)
    assert.equal(done.type, 'done')
    assert.equal(done.tokens, 2)
  } finally {
    await session.close()
  }
})
