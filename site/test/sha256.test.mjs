import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import test from 'node:test'
import { createSha256, sha256Hex } from '../js/sha256.mjs'

function nodeDigest(bytes) {
  return createHash('sha256').update(bytes).digest('hex')
}

test('sha256 matches Node for empty, short, and multi-block inputs', () => {
  const samples = [
    new Uint8Array(),
    new TextEncoder().encode('abc'),
    new Uint8Array(55).fill(7),
    new Uint8Array(56).fill(8),
    new Uint8Array(64).fill(9),
    new Uint8Array(1000).map((_, i) => i & 255),
  ]
  for (const sample of samples) {
    assert.equal(sha256Hex(sample), nodeDigest(sample))
  }
})

test('sha256 streams the same digest as a single update', () => {
  const data = new Uint8Array(2500).map((_, i) => (i * 13) & 255)
  const hash = createSha256()
  hash.update(data.subarray(0, 17))
  hash.update(data.subarray(17, 800))
  hash.update(data.subarray(800))
  assert.equal(hash.digest(), nodeDigest(data))
})
