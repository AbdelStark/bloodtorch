// The API reference as Markdown, from the items of `blood map lib --sig --docs --json`.

const INTERNAL = /^bt\.ops\.reference\./

function namespaceOf(name) {
  const parts = name.split('.')
  const type = parts.findIndex((part) => /^[A-Z]/.test(part))
  return parts.slice(0, type < 0 ? -1 : type).join('.')
}

/** Throws if a public item has no documentation comment. */
export function apiReference(items) {
  const namespaces = new Map()
  for (const item of items) {
    if (item.visibility !== 'pub' || item.kind === 'impl' || INTERNAL.test(item.name)) continue
    if (!item.doc) throw new Error(`${item.file}: ${item.name} has no documentation comment`)
    if (item.doc.startsWith('Internal.')) continue
    const namespace = namespaceOf(item.name)
    namespaces.set(namespace, [...(namespaces.get(namespace) ?? []), item])
  }
  if (!namespaces.size) throw new Error('blood map lists no public item')
  const byName = (a, b) => (a < b ? -1 : a > b ? 1 : 0)
  return [...namespaces].sort(([a], [b]) => byName(a, b)).map(([namespace, members]) =>
    [`## ${namespace}`, ...members.sort((a, b) => byName(a.name, b.name)).map((item) =>
      `### ${item.name}\n\n\`\`\`blood\n${item.sig}\n\`\`\`\n\n${item.doc}\n\nEvolving. [${item.file}](../../${item.file})`)].join('\n\n')).join('\n\n')
}
