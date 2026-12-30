const SIMD = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11)
const DEFAULT_REPO = 'HuggingFaceTB/SmolLM2-135M-Instruct'

const statusEl = document.getElementById('status')
const outputEl = document.getElementById('output')
const speedEl = document.getElementById('speed')
const seedOutEl = document.getElementById('seed-out')
const downloadNote = document.getElementById('download-note')
const downloadBtn = document.getElementById('download')
const loadLocalBtn = document.getElementById('load-local')
const filesInput = document.getElementById('files')
const generateBtn = document.getElementById('generate')
const stopBtn = document.getElementById('stop')
const clearBtn = document.getElementById('clear')
const hubPanel = document.getElementById('hub-panel')
const localPanel = document.getElementById('local-panel')
const timingsBody = document.querySelector('#timings tbody')

let worker = null
let nextId = 1
let ready = false
let generating = false
let model = null

export function insertGenerated(node, text) {
  node.append(document.createTextNode(text))
}

function setStatus(text) {
  statusEl.textContent = text
}

function formatBytes(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`
  return `${n} B`
}

function licenseName(value) {
  if (value === 'apache-2.0') return 'Apache-2.0'
  return value || 'unknown license'
}

function moduleUrl() {
  return new URL('wasm/bloodtorch.wasm', location.href).href
}

function startWorker() {
  if (worker) worker.terminate()
  worker = new Worker(new URL('./infer.mjs', import.meta.url), { type: 'module' })
  worker.onmessage = (event) => onWorker(event.data)
  worker.onerror = (event) => {
    ready = false
    generating = false
    syncButtons()
    setStatus(event.message || 'The worker failed.')
  }
}

function send(msg) {
  worker.postMessage({ v: 1, ...msg })
}

function syncButtons() {
  generateBtn.disabled = !ready || generating
  stopBtn.disabled = !generating
  downloadBtn.disabled = !model || generating
  loadLocalBtn.disabled = filesInput.files.length === 0 || generating
}

function selectedSource() {
  return document.querySelector('input[name="source"]:checked')?.value ?? 'hub'
}

function showSource() {
  const local = selectedSource() === 'local'
  hubPanel.hidden = local
  localPanel.hidden = !local
}

function readControls() {
  const temperature = Number(document.getElementById('temperature').value)
  const topP = Number(document.getElementById('top-p').value)
  const maxNew = Number(document.getElementById('max-new').value)
  const seedText = document.getElementById('seed').value.trim()
  if (!Number.isFinite(temperature) || temperature < 0) throw new Error('Temperature must be 0 or more.')
  if (temperature > 0 && (!Number.isFinite(topP) || topP <= 0 || topP > 1)) {
    throw new Error('Top-p must be greater than 0 and at most 1.')
  }
  if (!Number.isInteger(maxNew) || maxNew < 1) throw new Error('Maximum tokens must be a positive integer.')
  let seed
  if (seedText) {
    if (!/^[0-9]+$/.test(seedText)) throw new Error('Seed must be a whole number.')
    seed = seedText
  }
  return {
    prompt: document.getElementById('prompt').value,
    raw: false,
    maxNew,
    temperature,
    topP: temperature > 0 ? topP : 1,
    seed,
  }
}

function fillTimings(timings) {
  timingsBody.replaceChildren()
  if (!timings || !Array.isArray(timings.layers)) return
  for (const layer of timings.layers) {
    const row = document.createElement('tr')
    for (const value of [layer.name, String(layer.calls), Number(layer.ms).toFixed(2)]) {
      const cell = document.createElement('td')
      cell.textContent = value
      row.append(cell)
    }
    timingsBody.append(row)
  }
}

function onWorker(msg) {
  if (!msg || msg.v !== 1) return
  if (msg.type === 'progress') {
    const total = msg.total || 1
    setStatus(`${msg.phase}: ${msg.loaded} of ${total}`)
    return
  }
  if (msg.type === 'ready') {
    ready = true
    generating = false
    syncButtons()
    setStatus(`Ready: ${msg.name}, loaded in ${Math.round(msg.loadMs)} ms.`)
    return
  }
  if (msg.type === 'token') {
    insertGenerated(outputEl, msg.text)
    return
  }
  if (msg.type === 'done') {
    generating = false
    syncButtons()
    if (msg.reason === 'cleared') {
      ready = false
      syncButtons()
      setStatus('Cache cleared.')
      return
    }
    const seconds = (msg.elapsedMs ?? 0) / 1000
    const rate = seconds > 0 ? (msg.tokens / seconds) : 0
    speedEl.textContent = `${msg.tokens} tokens, ${rate.toFixed(2)} tokens/s, stop: ${msg.reason}.`
    seedOutEl.textContent = `Seed ${msg.seed}.`
    fillTimings(msg.timings)
    setStatus('Generation finished.')
    return
  }
  if (msg.type === 'error') {
    ready = msg.code === 'busy' || msg.code === 'generate' ? ready : false
    generating = false
    syncButtons()
    if (msg.code === 'opfs' || msg.code === 'quota') {
      document.querySelector('input[name="source"][value="local"]').checked = true
      showSource()
    }
    setStatus(msg.message)
  }
}

async function loadManifest() {
  const response = await fetch(new URL('data/models.json', location.href))
  if (!response.ok) throw new Error('The pinned model list did not load.')
  const body = await response.json()
  const found = (body.models ?? []).find((item) => item.repo === DEFAULT_REPO)
  if (!found) throw new Error('The pinned SmolLM2 checkpoint is missing from models.json.')
  model = found
  const bytes = found.files.reduce((sum, file) => sum + file.bytes, 0)
  downloadNote.textContent = `${found.repo} is ${formatBytes(bytes)}, license ${licenseName(found.license)}. The download stays in this browser.`
  syncButtons()
}

function loadHub() {
  if (!WebAssembly.validate(SIMD)) {
    setStatus('This browser does not support WebAssembly SIMD.')
    return
  }
  if (!navigator.storage?.getDirectory) {
    document.querySelector('input[name="source"][value="local"]').checked = true
    showSource()
    setStatus('This browser cannot store a download. Choose local model files instead.')
    return
  }
  ready = false
  syncButtons()
  setStatus('Downloading.')
  send({ type: 'load', id: `load-${nextId++}`, source: 'hub', maxSeq: 1024, module: moduleUrl() })
}

function loadLocal() {
  if (!WebAssembly.validate(SIMD)) {
    setStatus('This browser does not support WebAssembly SIMD.')
    return
  }
  const files = [...filesInput.files]
  if (files.length === 0) {
    setStatus('Choose local model files.')
    return
  }
  ready = false
  syncButtons()
  setStatus('Loading local files.')
  send({ type: 'load', id: `load-${nextId++}`, source: files, maxSeq: 1024, module: moduleUrl() })
}

function generate() {
  if (!ready || generating) return
  let controls
  try { controls = readControls() } catch (error) {
    setStatus(error.message)
    return
  }
  generating = true
  syncButtons()
  outputEl.replaceChildren()
  speedEl.textContent = ''
  seedOutEl.textContent = ''
  fillTimings(null)
  setStatus('Generating.')
  send({ type: 'generate', id: `gen-${nextId++}`, ...controls })
}

function stop() {
  if (!generating) return
  send({ type: 'stop' })
  setStatus('Stopping after this token.')
}

function clearCache() {
  ready = false
  generating = false
  syncButtons()
  send({ type: 'clear-cache', id: `clear-${nextId++}` })
  setStatus('Clearing cache.')
}

for (const input of document.querySelectorAll('input[name="source"]')) {
  input.addEventListener('change', showSource)
}
downloadBtn.addEventListener('click', loadHub)
loadLocalBtn.addEventListener('click', loadLocal)
filesInput.addEventListener('change', syncButtons)
generateBtn.addEventListener('click', generate)
stopBtn.addEventListener('click', stop)
clearBtn.addEventListener('click', clearCache)

startWorker()
showSource()
syncButtons()
if (!WebAssembly.validate(SIMD)) {
  setStatus('This browser does not support WebAssembly SIMD.')
} else {
  loadManifest().catch((error) => {
    downloadNote.textContent = error.message
    setStatus(error.message)
  })
}
