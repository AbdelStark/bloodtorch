import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { Worker } from 'node:worker_threads'
import assert from 'node:assert/strict'
import test from 'node:test'
import { writeTiny } from './tiny.mjs'

const root = join(dirname(fileURLToPath(import.meta.url)), '../..')
const workerFile = join(root, 'site/js/infer.mjs')
const moduleFile = join(root, 'wasm/bloodtorch.wasm')

function startWorker() {
  const worker = new Worker(workerFile, { type: 'module' })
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

test('hub load without OPFS offers local files', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'bt-tiny-'))
  writeTiny(dir)
  const session = startWorker()
  try {
    session.send({
      v: 1,
      type: 'load',
      id: 'hub',
      source: 'hub',
      maxSeq: 64,
      module: pathToFileURL(moduleFile).href,
      manifest: {
        repo: 'tiny',
        revision: 'test',
        baseUrl: pathToFileURL(dir).href,
        files: [{ path: 'config.json', bytes: 1, sha256: '0'.repeat(64) }],
      },
    })
    const result = (await session.collect('hub')).at(-1)
    assert.equal(result.type, 'error')
    assert.equal(result.code, 'opfs')
    assert.match(result.message, /local model files/)
    assert.equal(result.recoverable, true)
  } finally {
    await session.close()
  }
})
