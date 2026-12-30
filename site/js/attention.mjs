// Draws the attention weights that the worker computes.
const $ = (id) => document.getElementById(id)
const NS = 'http://www.w3.org/2000/svg'
const worker = new Worker(new URL('worker.mjs', import.meta.url), { type: 'module' })
let ids = [3, 1, 4, 1, 5, 9, 2, 6]
let result
let chosen = null

const picked = (name) => Number(document.querySelector(`[name=${name}]:checked`).value)
const weight = (row, column) => {
  const n = result.ids.length
  return result.attention[((picked('layer') * 4 + picked('head')) * n + row) * n + column]
}
const percent = (x) => `${(100 * x).toFixed(1)}%`

function draw() {
  const n = result.ids.length
  const size = 800 / n
  const nodes = []
  for (let row = 0; row < n; row++) {
    const most = Math.max(...Array.from({ length: row + 1 }, (_, c) => weight(row, c)))
    for (let column = 0; column < n; column++) {
      if (column > row) {
        const dot = document.createElementNS(NS, 'circle')
        for (const [k, v] of Object.entries({ class: 'dark', cx: (column + .5) * size, cy: (row + .5) * size, r: 2.6 })) dot.setAttribute(k, v)
        nodes.push(dot)
        continue
      }
      const cell = document.createElementNS(NS, 'rect')
      const live = row === n - 1 && column === n - 1
      // The brightest square of a row has the full colour, and the scale starts at .12 so that every lit square is visible.
      const light = live ? 1 : .12 + .88 * (weight(row, column) / most) ** 2.2
      for (const [k, v] of Object.entries({ class: live ? 'live' : 'lit', x: column * size + size * .05, y: row * size + size * .05, width: size * .9, height: size * .9, 'fill-opacity': light.toFixed(3) })) cell.setAttribute(k, v)
      cell.dataset.row = row
      cell.dataset.column = column
      nodes.push(cell)
    }
  }
  $('mask').replaceChildren(...nodes)
  $('mask').setAttribute('aria-label', `Attention of ${n} tokens, layer ${picked('layer') + 1}, head ${picked('head') + 1}. Lower left triangle lit, future dark.`)
  const head = document.createElement('tr')
  head.append(document.createElement('td'), ...result.ids.map((id) => cellOf('th', id, 'col')))
  $('numbers').replaceChildren(head, ...result.ids.map((id, row) => {
    const line = document.createElement('tr')
    line.append(cellOf('th', id, 'row'), ...result.ids.map((_, column) => cellOf('td', column > row ? '0' : weight(row, column).toFixed(3))))
    return line
  }))
  read()
}
function cellOf(tag, content, scope) {
  const node = document.createElement(tag)
  node.textContent = content
  if (scope) node.scope = scope
  return node
}
function read() {
  const n = result.ids.length
  const [row, column] = chosen && chosen[0] < n ? chosen : [n - 1, n - 1]
  const who = row === n - 1 ? 'The newest token' : `Token ${row + 1}`
  $('reading').textContent = `${who} gives ${percent(weight(row, column))} of its attention to ${row === column ? 'itself' : `token ${column + 1}`}.`
}
$('mask').addEventListener('pointerover', (e) => { if (e.target.dataset.row) { chosen = [Number(e.target.dataset.row), Number(e.target.dataset.column)]; read() } })
$('mask').addEventListener('pointerleave', () => { chosen = null; if (result) read() })

function fields() {
  $('ids').replaceChildren(...ids.map((id, i) => {
    const input = document.createElement('input')
    Object.assign(input, { type: 'number', min: 0, max: 31, value: id, required: true, ariaLabel: `Token ${i + 1}` })
    input.addEventListener('input', () => { if (input.checkValidity()) { ids[i] = Number(input.value); ask() } })
    return input
  }))
  $('less').disabled = ids.length <= 2
  $('more').disabled = ids.length >= 16
}
let pending = false
let again = false
function ask() {
  if (pending) return void (again = true)
  pending = true
  worker.postMessage({ ids: [...ids] })
}
worker.onmessage = ({ data }) => {
  pending = false
  if (data.problem) return void ($('reading').textContent = data.problem)
  result = data
  draw()
  $('agreement').textContent = data.difference === null ? 'For these tokens there is no reference to compare with.'
    : `The output of the model differs from the Lean reference by at most ${data.difference.toExponential(1)}.`
  if (again) { again = false; ask() }
}
worker.onerror = () => { $('reading').textContent = 'The worker did not start.' }
$('controls').addEventListener('submit', (e) => e.preventDefault())
$('controls').addEventListener('change', (e) => { if (e.target.type === 'radio' && result) draw() })
$('less').addEventListener('click', () => { ids.pop(); fields(); ask() })
$('more').addEventListener('click', () => { ids.push((ids.at(-1) * 7 + 3) % 32); fields(); ask() })
fields()
ask()
