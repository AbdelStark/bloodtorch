// The inference worker with a `stop` that arrives during its first token, through its event loop.
import { parentPort } from 'node:worker_threads'

const post = parentPort.postMessage.bind(parentPort)
let stopped = false
parentPort.postMessage = (msg) => {
  post(msg)
  if (msg.type !== 'token' || stopped) return
  stopped = true
  setImmediate(() => parentPort.emit('message', { v: 1, type: 'stop', id: 'stop' }))
}

await import('../js/infer.mjs')
