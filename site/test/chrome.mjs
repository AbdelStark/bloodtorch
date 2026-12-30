import { spawn } from 'node:child_process'
import { existsSync, mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export function chromePath() {
  const candidates = [
    process.env.CHROME,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean)
  for (const path of candidates) if (existsSync(path)) return path
  throw new Error('Chrome is required for the browser tests')
}

function chromeArgs(userDir) {
  const args = [
    '--headless=new',
    '--disable-gpu',
    '--no-first-run',
    '--remote-debugging-address=127.0.0.1',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDir}`,
    'about:blank',
  ]
  if (process.platform === 'linux') args.unshift('--disable-dev-shm-usage', '--no-sandbox')
  return args
}

function collectOutput(stream) {
  let text = ''
  stream.setEncoding('utf8')
  stream.on('data', (chunk) => { text += chunk })
  return () => text
}

export async function startChrome() {
  const userDir = mkdtempSync(join(tmpdir(), 'bt-chrome-'))
  const chrome = spawn(chromePath(), chromeArgs(userDir), { stdio: ['ignore', 'pipe', 'pipe'] })
  const stdout = collectOutput(chrome.stdout)
  const stderr = collectOutput(chrome.stderr)
  const output = () => `${stdout()}${stderr()}`.trim()
  let spawnError = null
  chrome.on('error', (error) => { spawnError = error })
  const deadline = Date.now() + 20000
  try {
    while (Date.now() < deadline) {
      if (spawnError) throw spawnError
      if (chrome.exitCode !== null || chrome.signalCode !== null) {
        throw new Error(`Chrome exited before DevTools started: ${output() || 'no output'}`)
      }
      const match = /DevTools listening on (ws:\/\/\S+)/.exec(output())
      if (match) return { chrome, url: match[1] }
      await new Promise((resolve) => setTimeout(resolve, 50))
    }
    throw new Error(`Chrome did not start: ${output() || 'no DevTools URL'}`)
  } catch (error) {
    chrome.kill('SIGKILL')
    throw error
  }
}

export async function cdp(ws, method, params = {}, sessionId) {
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

export function openSocket(url) {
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

export async function withPage(url, body) {
  const { chrome, url: debugUrl } = await startChrome()
  try {
    const ws = await openSocket(debugUrl)
    const { targetId } = await cdp(ws, 'Target.createTarget', { url: 'about:blank' })
    const { sessionId } = await cdp(ws, 'Target.attachToTarget', { targetId, flatten: true })
    await cdp(ws, 'Runtime.enable', {}, sessionId)
    await cdp(ws, 'Page.enable', {}, sessionId)
    await cdp(ws, 'Page.navigate', { url }, sessionId)
    const result = await body({ ws, sessionId })
    ws.close()
    return result
  } finally {
    chrome.kill('SIGKILL')
  }
}

export async function evaluate(ws, sessionId, expression) {
  const result = await cdp(ws, 'Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
  }, sessionId)
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.text ?? 'evaluation failed')
  }
  return result.result?.value
}
