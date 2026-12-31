import assert from 'node:assert/strict'
import test from 'node:test'
import { apiReference } from '../api.mjs'

const item = (name, more = {}) => ({ name, file: 'lib/a.blood', kind: 'fn', visibility: 'pub', sig: `pub fn ${name}()`, doc: 'Does it.', ...more })

test('an item has its signature, text, stability and source under its namespace', () => {
  const text = apiReference([item('bt.nn.Linear.make'), item('bt.zeros')])
  assert.match(text, /^## bt\n\n### bt\.zeros\n[\s\S]*\n## bt\.nn\n\n### bt\.nn\.Linear\.make\n/)
  assert.ok(text.includes('pub fn bt.zeros()\n```\n\nDoes it.\n\nEvolving. [lib/a.blood](../../lib/a.blood)'))
})

test('a public item without documentation is refused', () => {
  assert.throws(() => apiReference([item('bt.zeros', { doc: '' })]), /lib\/a\.blood: bt\.zeros has no documentation comment/)
  assert.throws(() => apiReference([]), /no public item/)
})

test('internal items are absent', () => {
  const text = apiReference([
    item('bt.zeros'), item('bt.hidden', { visibility: 'priv', doc: null }), item('bt.ops.reference.dot'),
    item('bt.kernel_row', { doc: 'Internal.' }), item('bt.DType', { kind: 'impl', doc: null }),
  ])
  assert.deepEqual(text.match(/^#+ .*/gm), ['## bt', '### bt.zeros'])
})
