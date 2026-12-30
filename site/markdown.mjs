export const escape = (s) => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')

const KEYWORDS = {
  blood: /^(?:pub|priv|fn|let|mut|move|struct|enum|service|layer|linear|trait|impl|for|in|if|else|match|return|fail|fails|needs|provide|try|catch|defer|errdefer|const|while|test|assert|requires|ensures|namespace|type|where|is|extern|use|view|break|continue|true|false|from)$/,
  lean: /^(?:theorem|def|structure|inductive|where|deriving|by|fun|let|match|with|if|then|else|open|namespace|end|import|abbrev|instance|class|private|example|have|show|from|do|return|for|in)$/,
  python: /^(?:def|class|import|from|return|if|else|for|in|with|as|None|True|False|not|and|or)$/,
  js: /^(?:const|let|function|import|from|export|return|if|else|for|of|in|new|await|async|class)$/,
}
KEYWORDS.ts = KEYWORDS.js

export function code(text, language) {
  const words = KEYWORDS[language]
  const comment = language === 'lean' ? '--.*|/-[\\s\\S]*?-/' : ['sh', 'python', 'toml', 'yaml'].includes(language) ? '#.*' : '//.*'
  if (!words && !['sh', 'toml', 'yaml', 'json'].includes(language)) return escape(text)
  const token = new RegExp(`(${comment})|("(?:[^"\\\\\\n]|\\\\.)*")|([A-Za-z_][\\w]*)`, 'g')
  let out = ''
  let at = 0
  for (const m of text.matchAll(token)) {
    out += escape(text.slice(at, m.index))
    const kind = m[1] && language !== 'json' ? 'c' : m[2] ? 's' : words?.test(m[3] ?? '') ? 'k' : ''
    out += kind ? `<span class="${kind}">${escape(m[0])}</span>` : escape(m[0])
    at = m.index + m[0].length
  }
  return out + escape(text.slice(at))
}

export function unescape(html) {
  return html.replaceAll('&quot;', '"').replaceAll('&#39;', "'").replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&')
}
