// The benchmark page as Markdown, from `bloodtorch.bench.v1` snapshots, and its charts as SVG.
import { escape } from './markdown.mjs'

const NAMES = ['prefill', 'decode', 'load', 'encode', 'matmul', 'kernels', 'memory', 'bundle']

/** Throws if `snap` cannot be published. */
export function checkSnapshot(path, snap) {
  const refuse = (why) => { throw new Error(`${path} ${why}`) }
  if (snap.schema !== 'bloodtorch.bench.v1') refuse('is not a bench.v1 snapshot')
  if (snap.source?.dirty !== false) refuse('is dirty')
  if (!/^[0-9a-f]{40}$/.test(snap.source.commit ?? '')) refuse('has no commit')
  if (!snap.host?.cpu || !snap.host.runner || !snap.created) refuse('is missing host or date')
  for (const r of snap.results) {
    if (!r.skipped && ![r.median, r.q1, r.q3].every(Number.isFinite)) refuse(`has no finite ${r.name} result`)
  }
}

const settings = (params) => Object.entries(params).map(([key, value]) => `${key.replaceAll('_', ' ')} ${value}`).join(', ')

// A unit in which the median is easy to read.
function scaled({ unit, median }) {
  if (unit === 'bytes') return [1e-6, 'MB']
  if (unit === 'ms' && median < 0.1) return [1e3, 'µs']
  return [1, unit]
}
const digits = (x) => (x >= 100 ? x.toFixed(0) : x.toPrecision(3))
const range = (r) => `${r.q1.toPrecision(4)} to ${r.q3.toPrecision(4)}`

function row(r) {
  if (r.skipped) return { label: settings(r.params), skipped: r.skipped }
  const [factor, unit] = scaled(r)
  const [median, q1, q3] = [r.median, r.q1, r.q3].map((x) => x * factor)
  return { label: settings(r.params), median, q1, q3, unit, samples: r.samples, p95: r.p95 && r.p95 * factor }
}

function section(name, snap, repo) {
  if (!snap) return `### ${name}\n\nUnavailable. No snapshot of this machine and target has it.`
  const rows = snap.results.filter((r) => r.name === name).map(row)
  const measured = rows.filter((r) => !r.skipped)
  const medians = measured.map((r) => r.median)
  // Bars on one scale say nothing about values that are far apart.
  const comparable = measured.length > 1 && new Set(measured.map((r) => r.unit)).size === 1 && Math.max(...medians) < 20 * Math.min(...medians)
  const commit = snap.source.commit
  return [
    `### ${name}`,
    comparable && `\`\`\`chart\n${JSON.stringify({ name, rows: measured })}\n\`\`\``,
    ['| Settings | Median | Interquartile range | Samples |', '|---|---|---|---|', ...rows.map((r) => r.skipped
      ? `| ${r.label} | Unavailable: ${r.skipped} | | |`
      : `| ${r.label || 'as in the protocol'} | ${digits(r.median)} ${r.unit} | ${range(r)} | ${r.samples} |`)].join('\n'),
    ...measured.filter((r) => r.p95).map((r) => `The 95th percentile is ${digits(r.p95)} ${r.unit}.`),
    `${snap.run ? `[CI run](${snap.run})` : `[${snap.path.split('/').pop()}](../../${snap.path})`}, commit [${commit.slice(0, 7)}](${repo}/commit/${commit}), ${snap.created.slice(0, 10)}, ${snap.host.cpu}, ${snap.host.runner}, ${snap.host.js_engine ?? snap.host.os}.`,
  ].filter(Boolean).join('\n\n')
}

/** The latest result of each benchmark, for each target and machine. */
export function benchmarks(snapshots, repo) {
  const machines = new Map()
  for (const snap of [...snapshots].sort((a, b) => (a.created < b.created ? -1 : 1))) {
    const key = `${snap.target}, ${snap.host.cpu}, ${snap.host.runner}`
    if (!machines.has(key)) machines.set(key, new Map())
    for (const { name } of snap.results) machines.get(key).set(name, snap)
  }
  return [...machines].map(([key, latest]) =>
    [`## ${key}`, ...NAMES.map((name) => section(name, latest.get(name), repo))].join('\n\n')).join('\n\n')
}

/** Horizontal bars for the medians, with a line for the interquartile range. */
export function chart({ name, rows }) {
  const [width, step, bar] = [480, 44, 14]
  const top = Math.max(...rows.map((r) => r.q3))
  const x = (value) => ((value / top) * (width - 1)).toFixed(1)
  const text = (r) => `${r.label}: ${digits(r.median)} ${r.unit}, interquartile range ${range(r)}`
  const bars = rows.map((r, i) => {
    const y = i * step + 22
    const middle = y + bar / 2
    return `<g><title>${escape(text(r))}</title>
<rect class="hit" y="${i * step}" width="${width}" height="${step}"/>
<text y="${y - 7}">${escape(r.label)}</text>
<text class="value" x="${width}" y="${y - 7}">${digits(r.median)} ${escape(r.unit)}</text>
<path class="bar" d="M0 ${y}H${x(r.median) - 4}q4 0 4 4v${bar - 8}q0 4 -4 4H0z"/>
<path class="range" d="M${x(r.q1)} ${middle}H${x(r.q3)}M${x(r.q1)} ${middle - 4}v8M${x(r.q3)} ${middle - 4}v8"/></g>`
  })
  return `<svg class="chart" viewBox="0 0 ${width} ${rows.length * step}" role="img" aria-label="${escape(`Bar chart of ${name}, median. ${rows.map(text).join('. ')}.`)}">
${bars.join('\n')}
</svg>`
}
