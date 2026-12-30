const out = document.getElementById('out')
const moduleUrl = new URL('/wasm/bloodtorch.wasm', location.href).href
const workerUrl = new URL('/site/js/infer.mjs', location.href).href

function startWorker() {
  const worker = new Worker(workerUrl, { type: 'module' })
  const inbox = []
  const waiters = []
  worker.onmessage = (event) => {
    const waiter = waiters.shift()
    if (waiter) waiter(event.data)
    else inbox.push(event.data)
  }
  worker.onerror = (event) => {
    const waiter = waiters.shift()
    if (waiter) waiter({ type: 'error', code: 'worker', message: event.message, recoverable: false })
  }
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
    close() { worker.terminate() },
  }
}

async function manifest() {
  const response = await fetch('/tiny/manifest.json')
  if (!response.ok) throw new Error('tiny manifest missing')
  return response.json()
}

async function localFiles() {
  const names = ['config.json', 'model.safetensors', 'tokenizer.json']
  const files = []
  for (const name of names) {
    const response = await fetch(`/tiny/${name}`)
    if (!response.ok) throw new Error(`${name} missing`)
    files.push(new File([await response.blob()], name))
  }
  return files
}

async function generate(session, id) {
  session.send({
    v: 1, type: 'generate', id, prompt: 'x', raw: true, maxNew: 8, temperature: 0, topP: 1, seed: 1,
  })
  const done = (await session.collect(id)).at(-1)
  if (done.type !== 'done') throw new Error(done.message ?? 'generate failed')
  return done
}

async function loadHub(session, id, extra = {}) {
  session.send({
    v: 1, type: 'load', id, source: 'hub', maxSeq: 64, module: moduleUrl, manifest: await manifest(), ...extra,
  })
  return (await session.collect(id)).at(-1)
}

async function loadLocal(session, id) {
  session.send({
    v: 1, type: 'load', id, source: await localFiles(), maxSeq: 64, module: moduleUrl,
  })
  return (await session.collect(id)).at(-1)
}

async function storedNames() {
  const root = await navigator.storage.getDirectory()
  try {
    const dir = await root.getDirectoryHandle('bt-models')
    const names = []
    for await (const [name] of dir.entries()) names.push(name)
    return names.sort()
  } catch (error) {
    if (error?.name === 'NotFoundError') return []
    throw error
  }
}

async function storedSize(name) {
  const root = await navigator.storage.getDirectory()
  try {
    const dir = await root.getDirectoryHandle('bt-models')
    const handle = await dir.getFileHandle(name)
    return (await handle.getFile()).size
  } catch (error) {
    if (error?.name === 'NotFoundError') return 0
    throw error
  }
}

const tests = {
  async bothSourcesGiveEqualIds() {
    const hub = startWorker()
    const local = startWorker()
    try {
      const hubReady = await loadHub(hub, 'hub')
      if (hubReady.type !== 'ready') throw new Error(hubReady.message ?? 'hub load failed')
      const localReady = await loadLocal(local, 'local')
      if (localReady.type !== 'ready') throw new Error(localReady.message ?? 'local load failed')
      const a = await generate(hub, 'gen-hub')
      const b = await generate(local, 'gen-local')
      if (a.text !== b.text) throw new Error(`ids diverged: ${a.text} vs ${b.text}`)
      if (a.tokens !== 8 || b.tokens !== 8) throw new Error('expected 8 tokens')
    } finally {
      hub.close()
      local.close()
    }
  },

  async interruptedDownloadResumes() {
    await fetch('/control/reset-interrupt', { method: 'POST' })
    const session = startWorker()
    session.send({ v: 1, type: 'clear-cache', id: 'clear' })
    await session.collect('clear')
    try {
      const first = await loadHub(session, 'cut')
      if (first.type !== 'error' || first.code !== 'network') {
        throw new Error(`expected network error, got ${first.type} ${first.code} ${first.message}`)
      }
      const partial = await storedSize('model.safetensors')
      if (partial <= 0) throw new Error('partial download was not kept')
      const second = await loadHub(session, 'resume')
      if (second.type !== 'ready') throw new Error(second.message ?? 'resume load failed')
      const ranges = await (await fetch('/control/ranges')).json()
      if (!ranges.some((value) => value.startsWith('bytes='))) {
        throw new Error('resume did not send a Range request')
      }
      const done = await generate(session, 'gen')
      if (done.tokens !== 8) throw new Error('resume generate failed')
    } finally {
      session.close()
    }
  },

  async wrongDigestDeletesTheFile() {
    const session = startWorker()
    try {
      session.send({ v: 1, type: 'clear-cache', id: 'clear' })
      const cleared = (await session.collect('clear')).at(-1)
      if (cleared.type !== 'done') throw new Error(cleared.message ?? 'clear failed')
      const bad = await manifest()
      bad.files = bad.files.map((file) => file.path === 'config.json'
        ? { ...file, sha256: '0'.repeat(64) }
        : file)
      session.send({
        v: 1, type: 'load', id: 'bad', source: 'hub', maxSeq: 64, module: moduleUrl, manifest: bad,
      })
      const result = (await session.collect('bad')).at(-1)
      if (result.type !== 'error' || result.code !== 'digest') {
        throw new Error(`expected digest error, got ${result.type} ${result.code} ${result.message}`)
      }
      const size = await storedSize('config.json')
      if (size !== 0) throw new Error('mismatched file was not deleted')
    } finally {
      session.close()
    }
  },

  async quotaFailureOffersLocalFiles() {
    const session = startWorker()
    try {
      session.send({ v: 1, type: 'clear-cache', id: 'clear' })
      await session.collect('clear')
      const result = await loadHub(session, 'quota')
      if (result.type !== 'error' || result.code !== 'quota') {
        throw new Error(`expected quota error, got ${result.type} ${result.code} ${result.message}`)
      }
      if (!/local model files/.test(result.message)) throw new Error('quota error did not offer local files')
      const local = await loadLocal(session, 'local')
      if (local.type !== 'ready') throw new Error(local.message ?? 'local files failed after quota')
    } finally {
      session.close()
    }
  },

  async clearCacheRemovesStoredFiles() {
    const session = startWorker()
    try {
      const ready = await loadHub(session, 'hub')
      if (ready.type !== 'ready') throw new Error(ready.message ?? 'hub load failed')
      if ((await storedNames()).length === 0) throw new Error('download stored nothing')
      session.send({ v: 1, type: 'clear-cache', id: 'clear' })
      const cleared = (await session.collect('clear')).at(-1)
      if (cleared.type !== 'done' || cleared.reason !== 'cleared') throw new Error('clear did not finish')
      if ((await storedNames()).length !== 0) throw new Error('clear cache left files behind')
    } finally {
      session.close()
    }
  },
}

const selected = new URLSearchParams(location.search).get('case')
const names = selected ? [selected] : Object.keys(tests)
const results = []
try {
  if (!navigator.storage?.getDirectory) throw new Error('OPFS is missing')
  for (const name of names) {
    await tests[name]()
    results.push({ name, ok: true })
  }
  out.textContent = JSON.stringify({ ok: true, results })
} catch (error) {
  results.push({ name: selected ?? 'suite', ok: false, message: error.message })
  out.textContent = JSON.stringify({ ok: false, results, message: error.message })
}
