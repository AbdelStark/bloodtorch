import {
  StorageError,
  clearCache,
  closeStoredFiles,
  downloadModel,
  loadManifest,
  openStoredFiles,
} from './storage.mjs'

const SIMD = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11)
const DEFAULT_MODULE = new URL('../../wasm/bloodtorch.wasm', import.meta.url)

const port = await connect()
let instance = null
let files = new Map()
let stored = null
let handle = 0n
let stop = false
let busy = false
let poisoned = false

port.listen((data) => {
  if (!data || data.v !== 1) {
    fail(data?.id, 'bad-message', 'The message is not protocol version 1.', true)
    return
  }
  if (data.type === 'stop') {
    stop = true
    return
  }
  queue(data)
})

let pending = Promise.resolve()
function queue(data) {
  pending = pending.then(() => dispatch(data)).catch((error) => {
    fail(data.id, 'internal', error.message, true)
  })
}

async function dispatch(data) {
  if (data.type === 'load') return load(data)
  if (data.type === 'generate') return generate(data)
  if (data.type === 'clear-cache') return clear(data)
  fail(data.id, 'bad-message', `Unknown message type ${data.type}.`, true)
}

async function load(data) {
  stop = false
  poisoned = false
  closeModel()
  instance = null
  closeStoredFiles(stored)
  stored = null
  files = new Map()
  if (!WebAssembly.validate(SIMD)) {
    fail(data.id, 'simd', 'This browser does not support WebAssembly SIMD.', false)
    return
  }
  if (data.source !== 'hub' && !Array.isArray(data.source)) {
    fail(data.id, 'bad-message', 'load.source must be "hub" or a list of files.', true)
    return
  }
  const started = now()
  try {
    closeStoredFiles(stored)
    stored = null
    if (data.source === 'hub') {
      const manifest = await loadManifest(data.manifest)
      const total = manifest.files.reduce((sum, file) => sum + file.bytes, 0)
      port.send({ v: 1, type: 'progress', id: data.id, phase: 'download', loaded: 0, total })
      await downloadModel(manifest, (loaded, all) => {
        port.send({ v: 1, type: 'progress', id: data.id, phase: 'download', loaded, total: all })
      })
      stored = await openStoredFiles(manifest.files.map((file) => file.path))
      files = stored
    } else {
      port.send({ v: 1, type: 'progress', id: data.id, phase: 'load', loaded: 0, total: data.source.length })
      files = await readFiles(data.source)
      port.send({ v: 1, type: 'progress', id: data.id, phase: 'load', loaded: data.source.length, total: data.source.length })
    }
    const bytes = await readModule(data.module)
    instance = await instantiate(bytes)
    if (instance.exports.bt_abi_version() !== 1) {
      throw new Error('The module ABI version is not 1.')
    }
    handle = instance.exports.bt_model_open(data.maxSeq ?? 0)
    if (handle === 0n) {
      const error = lastError()
      closeModel()
      instance = null
      closeStoredFiles(stored)
      stored = null
      files = new Map()
      fail(data.id, error.code ?? 'load', error.message ?? 'The model did not load.', true)
      return
    }
    port.send({
      v: 1,
      type: 'ready',
      id: data.id,
      name: modelName(),
      loadMs: now() - started,
    })
  } catch (error) {
    const trap = takeTrap()
    instance = null
    handle = 0n
    closeStoredFiles(stored)
    stored = null
    files = new Map()
    if (error instanceof StorageError) {
      fail(data.id, error.code, error.message, error.recoverable)
      return
    }
    fail(data.id, trap ? 'trap' : 'load', trap ?? error.message, true)
  }
}

async function clear(data) {
  stop = false
  closeModel()
  instance = null
  closeStoredFiles(stored)
  stored = null
  files = new Map()
  try {
    await clearCache()
    port.send({ v: 1, type: 'done', id: data.id, reason: 'cleared', tokens: 0, text: '', seed: '0' })
  } catch (error) {
    fail(data.id, 'io', error.message, true)
  }
}

async function generate(data) {
  if (poisoned || !instance || handle === 0n) {
    fail(data.id, 'not-ready', 'Load a model before generating.', true)
    return
  }
  if (busy) {
    fail(data.id, 'busy', 'A generation is already running.', true)
    return
  }
  busy = true
  stop = false
  const seed = data.seed === undefined || data.seed === null ? drawSeed() : BigInt(data.seed)
  const started = now()
  let tokens = 0
  let text = ''
  try {
    const prompt = new TextEncoder().encode(data.prompt ?? '')
    const promptPtr = alloc(Math.max(prompt.length, 1))
    if (prompt.length > 0) view().set(prompt, promptPtr)
    const begin = instance.exports.bt_generate_begin(
      handle,
      promptPtr,
      prompt.length,
      data.raw ? 1 : 0,
      data.maxNew ?? 256,
      data.temperature ?? 0,
      data.topP ?? 1,
      seed,
    )
    instance.exports.blood_free(promptPtr, Math.max(prompt.length, 1))
    if (begin < 0) {
      const error = lastError()
      fail(data.id, error.code ?? 'generate', error.message ?? `generate_begin failed with ${begin}`, true)
      return
    }
    let cap = 256
    let outPtr = alloc(cap)
    let reason = 'stop'
    while (true) {
      if (stop) {
        reason = 'stop'
        break
      }
      let status = instance.exports.bt_generate_next(handle, outPtr, cap)
      if (status === -11) {
        instance.exports.blood_free(outPtr, cap)
        cap *= 2
        outPtr = alloc(cap)
        continue
      }
      if (status >= 0) {
        if (status > 0) {
          const piece = new TextDecoder().decode(view().subarray(outPtr, outPtr + status))
          text += piece
          tokens += 1
          port.send({ v: 1, type: 'token', id: data.id, text: piece, elapsedMs: now() - started })
        }
        await yieldLoop()
        continue
      }
      if (status === -1) reason = 'eos'
      else if (status === -2) reason = 'length'
      else if (status === -3) reason = 'context'
      else {
        instance.exports.blood_free(outPtr, cap)
        instance.exports.bt_generate_end(handle)
        const error = lastError()
        fail(data.id, error.code ?? 'generate', error.message ?? `generate_next failed with ${status}`, true)
        return
      }
      break
    }
    instance.exports.blood_free(outPtr, cap)
    instance.exports.bt_generate_end(handle)
    const timings = readTimings()
    port.send({
      v: 1,
      type: 'done',
      id: data.id,
      reason,
      tokens,
      text,
      seed: seed.toString(),
      elapsedMs: now() - started,
      timings,
    })
  } catch (error) {
    const trap = takeTrap()
    poisoned = true
    instance = null
    handle = 0n
    fail(data.id, trap ? 'trap' : 'generate', trap ?? error.message, true)
  } finally {
    busy = false
  }
}

async function instantiate(bytes) {
  const compiled = await WebAssembly.compile(bytes)
  const memory = { current: null }
  const created = await WebAssembly.instantiate(compiled, {
    env: {
      bt_host_file_size(ptr, len) {
        const data = fileBytes(files.get(readName(memory.current, ptr, len)), 0, 0, true)
        return data === null ? -1n : BigInt(data)
      },
      bt_host_file_read(ptr, len, at, dst, dstLen) {
        const start = Number(at)
        const want = dstLen >>> 0
        const data = fileBytes(files.get(readName(memory.current, ptr, len)), start, want, false)
        if (data === null) return -1
        new Uint8Array(memory.current.buffer).set(data, dst >>> 0)
        return want
      },
      bt_host_now_ms() {
        return now()
      },
    },
  })
  memory.current = created.exports.memory
  if (created.exports.__wasm_call_ctors) created.exports.__wasm_call_ctors()
  return created
}

function view() {
  return new Uint8Array(instance.exports.memory.buffer)
}

function readName(memory, ptr, len) {
  return new TextDecoder().decode(new Uint8Array(memory.buffer).subarray(ptr >>> 0, (ptr >>> 0) + Number(len)))
}

function alloc(size) {
  const ptr = instance.exports.blood_alloc(size, 1) >>> 0
  if (ptr === 0) throw new Error(`blood_alloc failed for ${size} bytes`)
  return ptr
}

function lastError() {
  const ptr = alloc(1024)
  const n = instance.exports.bt_last_error(ptr, 1024)
  const text = n >= 0 ? new TextDecoder().decode(view().subarray(ptr, ptr + n)) : ''
  instance.exports.blood_free(ptr, 1024)
  try { return JSON.parse(text) } catch { return { code: 'error', message: text } }
}

function readTimings() {
  // The size grows with the layers of the model.
  for (let cap = 256; ; cap *= 2) {
    const ptr = alloc(cap)
    const n = instance.exports.bt_timings(handle, ptr, cap)
    const text = n >= 0 ? new TextDecoder().decode(view().subarray(ptr, ptr + n)) : ''
    instance.exports.blood_free(ptr, cap)
    if (n === -11) continue
    try { return JSON.parse(text) } catch { return null }
  }
}

function closeModel() {
  if (instance && handle !== 0n && !poisoned) {
    try { instance.exports.bt_model_close(handle) } catch { poisoned = true }
  }
  handle = 0n
}

function takeTrap() {
  if (!instance?.exports.__blood_last_trap_ptr) return null
  try {
    const ptr = instance.exports.__blood_last_trap_ptr() >>> 0
    const code = new DataView(instance.exports.memory.buffer).getUint32(ptr, true)
    return `trap ${code}`
  } catch {
    return null
  }
}

function modelName() {
  const config = files.get('config.json')
  if (!config) return 'model'
  const size = fileBytes(config, 0, 0, true)
  if (size === null) return 'model'
  const bytes = fileBytes(config, 0, size, false)
  if (!bytes) return 'model'
  try { return JSON.parse(new TextDecoder().decode(bytes)).model_type ?? 'model' } catch { return 'model' }
}

function bytePayload(bytes) {
  if (bytes instanceof Uint8Array) return bytes
  if (bytes instanceof ArrayBuffer) return new Uint8Array(bytes)
  if (ArrayBuffer.isView(bytes)) return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  return null
}

async function readFiles(list) {
  const out = new Map()
  for (const item of list) {
    if (!item?.name) throw new Error('A model file is missing its name.')
    const payload = bytePayload(item.bytes)
    if (payload) {
      out.set(item.name, payload)
      continue
    }
    if (typeof FileReaderSync === 'function') out.set(item.name, item)
    else out.set(item.name, new Uint8Array(await item.arrayBuffer()))
  }
  return out
}

function fileBytes(entry, start, want, sizeOnly) {
  if (!entry) return null
  if (entry instanceof Uint8Array) {
    if (sizeOnly) return entry.length
    if (start + want > entry.length) return null
    return entry.subarray(start, start + want)
  }
  if (typeof entry.getSize === 'function' && typeof entry.read === 'function') {
    const size = entry.getSize()
    if (sizeOnly) return size
    if (start + want > size) return null
    const out = new Uint8Array(want)
    const got = entry.read(out, { at: start })
    if (got !== want) return null
    return out
  }
  if (sizeOnly) return entry.size
  if (start + want > entry.size) return null
  return new Uint8Array(new FileReaderSync().readAsArrayBuffer(entry.slice(start, start + want)))
}

async function readModule(module) {
  if (module instanceof Uint8Array) return module
  if (module instanceof ArrayBuffer) return new Uint8Array(module)
  const url = module ? new URL(module, import.meta.url) : DEFAULT_MODULE
  if (url.protocol === 'file:') {
    const { readFile } = await import('node:fs/promises')
    return new Uint8Array(await readFile(url))
  }
  const response = await fetch(url)
  if (!response.ok) throw new Error(`The module did not load from ${url}`)
  return new Uint8Array(await response.arrayBuffer())
}

function drawSeed() {
  const buf = new BigUint64Array(1)
  crypto.getRandomValues(buf)
  return buf[0]
}

function now() {
  return performance.now()
}

function yieldLoop() {
  return new Promise((resolve) => {
    if (typeof setImmediate === 'function') setImmediate(resolve)
    else setTimeout(resolve, 0)
  })
}

function fail(id, code, message, recoverable) {
  port.send({ v: 1, type: 'error', id, code, message, recoverable })
}

async function connect() {
  if (typeof postMessage === 'function') {
    return {
      send: (msg) => postMessage(msg),
      listen: (fn) => { onmessage = (event) => fn(event.data) },
    }
  }
  const { parentPort } = await import('node:worker_threads')
  return {
    send: (msg) => parentPort.postMessage(msg),
    listen: (fn) => parentPort.on('message', fn),
  }
}
