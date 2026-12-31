import assert from 'node:assert/strict'
import test from 'node:test'
import { benchmarks, chart, checkSnapshot } from '../bench.mjs'

const result = (name, params, median, more = {}) => ({ name, params, unit: 'tokens/s', median, q1: median - 1, q3: median + 1, samples: 5, ...more })
const snapshot = (created, results, more = {}) => ({
  schema: 'bloodtorch.bench.v1', path: 'bench/snapshots/a.json', created, target: 'aarch64-apple-darwin',
  source: { commit: 'a'.repeat(40), dirty: false }, host: { cpu: 'M4', runner: 'local', os: 'Darwin 25', js_engine: null }, results, ...more,
})

test('a dirty or incomplete snapshot is refused', () => {
  const good = snapshot('2026-12-31T00:00:00Z', [result('prefill', { prompt_tokens: 32 }, 100)])
  checkSnapshot('a.json', good)
  const refused = [
    [{ source: { ...good.source, dirty: true } }, /a\.json is dirty/],
    [{ source: { commit: 'a'.repeat(40) } }, /is dirty/],
    [{ host: { runner: 'local' } }, /missing host/],
    [{ results: [{ ...good.results[0], median: null }] }, /no finite prefill result/],
  ]
  for (const [change, why] of refused) assert.throws(() => checkSnapshot('a.json', { ...good, ...change }), why)
})

test('missing and skipped results show as unavailable', () => {
  const text = benchmarks([snapshot('2026-12-31T00:00:00Z', [{ name: 'memory', params: { stage: 'load' }, skipped: 'no counter' }])], 'https://x')
  assert.ok(text.includes('### prefill\n\nUnavailable.'))
  assert.ok(text.includes('| stage load | Unavailable: no counter | | |'))
})

test('the latest snapshot of a target wins, with its conditions', () => {
  const old = snapshot('2026-12-30T00:00:00Z', [result('prefill', { prompt_tokens: 32 }, 50)])
  const recent = snapshot('2026-12-31T00:00:00Z', [result('prefill', { prompt_tokens: 32 }, 100)])
  const text = benchmarks([recent, old], 'https://x')
  assert.ok(text.includes('| prompt tokens 32 | 100 tokens/s | 99.00 to 101.0 | 5 |') && !text.includes('50.0'))
  assert.ok(text.includes('commit [aaaaaaa](https://x/commit/' + 'a'.repeat(40) + '), 2026-12-31, M4, local, Darwin 25.'))
})

test('a chart has a text alternative with every value', () => {
  const svg = chart({ name: 'prefill', rows: [{ label: 'a', median: 100, q1: 99, q3: 101, unit: 'tokens/s' }, { label: 'b', median: 50, q1: 49, q3: 52, unit: 'tokens/s' }] })
  assert.match(svg, /role="img" aria-label="Bar chart of prefill, median\. a: 100 tokens\/s, interquartile range 99\.00 to 101\.0\. b: 50\.0 tokens\/s/)
})
