// Runs the demo module. The weights and the reference logits come from fixtures/lean/model.json.
const floats = (bits) => new Float32Array(new Uint32Array(bits.map((b) => parseInt(b, 16))).buffer)
const ready = (async () => {
  const [module, fixture] = await Promise.all([
    WebAssembly.compileStreaming(fetch(new URL('../demo/bloodtorch-site.wasm', import.meta.url))),
    fetch(new URL('../demo/model.json', import.meta.url)).then((r) => r.json()),
  ])
  const reference = fixture.cases[0]
  const parts = reference.inputs.map((t) => floats(t.bits))
  const weights = new Float32Array(parts.reduce((n, p) => n + p.length, 0))
  let at = 0
  for (const part of parts) { weights.set(part, at); at += part.length }
  return { module, weights, ids: reference.attrs.ids, logits: floats(reference.outputs.at(-1).bits) }
})()

onmessage = async ({ data: { ids } }) => {
  try {
    const { module, weights, ids: known, logits: expected } = await ready
    const e = (await WebAssembly.instantiate(module, {})).exports
    e.__wasm_call_ctors()
    const n = ids.length
    const put = (values) => {
      const at = e.blood_alloc(values.byteLength, 16) >>> 0
      new values.constructor(e.memory.buffer, at, values.length).set(values)
      return at
    }
    const sizes = [8 * n * n, 32 * n]
    const w = put(weights)
    const i = put(new Uint32Array(ids))
    const [a, l] = sizes.map((size) => put(new Float32Array(size)))
    const status = e.btsite_run(w, weights.length, i, n, a, sizes[0], l, sizes[1])
    if (status) throw new Error(`The module answered with status ${status}.`)
    const attention = new Float32Array(e.memory.buffer, a, sizes[0]).slice()
    const logits = new Float32Array(e.memory.buffer, l, sizes[1]).slice()
    const same = known.length === n && known.every((id, k) => id === ids[k])
    const difference = same ? logits.reduce((worst, x, k) => Math.max(worst, Math.abs(x - expected[k])), 0) : null
    postMessage({ ids, attention, logits, difference })
  } catch (error) {
    postMessage({ problem: error.message })
  }
}
