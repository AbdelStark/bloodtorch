// `node --test site/test` finds this file. It runs every test next to it, so that none is forgotten.
import { readdirSync } from 'node:fs'

for (const name of readdirSync(new URL('./test/', import.meta.url))) {
  if (name.endsWith('.test.mjs')) await import(`./test/${name}`)
}
