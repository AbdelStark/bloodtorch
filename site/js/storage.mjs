import { createSha256 } from './sha256.mjs'

const CACHE = 'bt-models'
const CHUNK = 1024 * 1024
const DEFAULT_REPO = 'HuggingFaceTB/SmolLM2-135M-Instruct'
const MANIFEST_URL = new URL('../data/models.json', import.meta.url)

export class StorageError extends Error {
  constructor(code, message, recoverable = true) {
    super(message)
    this.code = code
    this.recoverable = recoverable
  }
}

export function hasOpfs() {
  return typeof navigator !== 'undefined'
    && navigator.storage
    && typeof navigator.storage.getDirectory === 'function'
    && typeof FileSystemSyncAccessHandle === 'function'
}

export async function loadManifest(override) {
  if (override) return normalizeManifest(override)
  const response = await fetch(MANIFEST_URL)
  if (!response.ok) throw new StorageError('manifest', 'The pinned model list did not load.')
  const body = await response.json()
  const model = (body.models ?? []).find((item) => item.repo === DEFAULT_REPO)
  if (!model) throw new StorageError('manifest', 'The pinned SmolLM2 checkpoint is missing from models.json.')
  return normalizeManifest(model)
}

export async function downloadModel(manifest, onProgress) {
  if (!hasOpfs()) {
    throw new StorageError('opfs', 'This browser cannot store a download. Choose local model files instead.')
  }
  const dir = await cacheDir(true)
  const total = manifest.files.reduce((sum, file) => sum + file.bytes, 0)
  let loaded = 0
  onProgress?.(loaded, total)
  for (const file of manifest.files) {
    loaded += await downloadFile(dir, manifest, file, loaded, total, onProgress)
    onProgress?.(loaded, total)
  }
}

export async function openStoredFiles(names) {
  if (!hasOpfs()) {
    throw new StorageError('opfs', 'This browser cannot store a download. Choose local model files instead.')
  }
  const dir = await cacheDir(false)
  const files = new Map()
  try {
    for (const name of names) {
      const handle = await dir.getFileHandle(name)
      const access = await handle.createSyncAccessHandle()
      files.set(name, access)
    }
  } catch (error) {
    closeStoredFiles(files)
    throw error
  }
  return files
}

export function closeStoredFiles(files) {
  if (!files) return
  for (const entry of files.values()) {
    if (entry && typeof entry.close === 'function') {
      try { entry.close() } catch { /* already closed */ }
    }
  }
  files.clear()
}

export async function clearCache() {
  if (!hasOpfs()) return
  const root = await navigator.storage.getDirectory()
  try {
    await root.removeEntry(CACHE, { recursive: true })
  } catch (error) {
    if (error?.name !== 'NotFoundError') throw error
  }
}

function normalizeManifest(model) {
  if (!model || !Array.isArray(model.files) || model.files.length === 0) {
    throw new StorageError('manifest', 'The model manifest has no files.')
  }
  const files = model.files.map((file) => {
    if (!file?.path || file.path.includes('/') || file.path.includes('\\') || file.path === '.' || file.path === '..') {
      throw new StorageError('manifest', 'A model file name is not a bare repository file.')
    }
    if (!Number.isFinite(file.bytes) || file.bytes < 0) {
      throw new StorageError('manifest', `The size of ${file.path} is missing.`)
    }
    if (typeof file.sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(file.sha256)) {
      throw new StorageError('manifest', `The digest of ${file.path} is missing.`)
    }
    return { path: file.path, bytes: file.bytes, sha256: file.sha256 }
  })
  return {
    repo: model.repo ?? DEFAULT_REPO,
    revision: model.revision ?? '',
    baseUrl: model.baseUrl ?? null,
    files,
  }
}

async function cacheDir(create) {
  const root = await navigator.storage.getDirectory()
  return root.getDirectoryHandle(CACHE, { create })
}

function fileUrl(manifest, path) {
  if (manifest.baseUrl) {
    const base = new URL(manifest.baseUrl, globalThis.location?.href ?? 'http://127.0.0.1/')
    const href = base.href.endsWith('/') ? base.href : `${base.href}/`
    return new URL(path, href)
  }
  if (!manifest.revision) throw new StorageError('manifest', 'The pinned revision is missing.')
  return `https://huggingface.co/${manifest.repo}/resolve/${manifest.revision}/${path}`
}

async function downloadFile(dir, manifest, file, loaded, total, onProgress) {
  const sidecar = `${file.path}.sha256`
  const existing = await readVerified(dir, file, sidecar)
  if (existing) return file.bytes

  const handle = await dir.getFileHandle(file.path, { create: true })
  const access = await handle.createSyncAccessHandle()
  try {
    let offset = access.getSize()
    if (offset > file.bytes) {
      access.truncate(0)
      offset = 0
    }
    if (offset < file.bytes) {
      offset = await streamInto(access, fileUrl(manifest, file.path), offset, file.bytes, (got) => {
        onProgress?.(loaded + got, total)
      })
    }
    if (offset !== file.bytes) {
      throw new StorageError('network', `The download of ${file.path} stopped at ${offset} of ${file.bytes} bytes. Retry to resume.`)
    }
    const digest = hashAccess(access)
    if (digest !== file.sha256) {
      access.close()
      await removeIfPresent(dir, file.path)
      await removeIfPresent(dir, sidecar)
      throw new StorageError('digest', `The digest of ${file.path} did not match. The file was deleted.`)
    }
    await writeSidecar(dir, sidecar, digest)
    return file.bytes
  } catch (error) {
    if (isQuota(error)) {
      try { access.truncate(0) } catch { /* ignore */ }
      try { access.close() } catch { /* ignore */ }
      await removeIfPresent(dir, file.path)
      await removeIfPresent(dir, sidecar)
      throw new StorageError('quota', 'Storage quota exceeded. Choose local model files instead.')
    }
    throw error
  } finally {
    try { access.close() } catch { /* already closed after quota */ }
  }
}

async function streamInto(access, url, offset, want, onProgress) {
  const headers = offset > 0 ? { Range: `bytes=${offset}-` } : {}
  let response
  try {
    response = await fetch(url, { headers })
  } catch (error) {
    throw new StorageError('network', `The download failed: ${error.message}. Retry to resume.`)
  }
  if (offset > 0 && response.status === 200) {
    access.truncate(0)
    offset = 0
  } else if (offset > 0 && response.status !== 206) {
    throw new StorageError('network', `The download of ${url} did not resume.`)
  } else if (offset === 0 && !response.ok) {
    throw new StorageError('network', `The download failed with HTTP ${response.status}.`)
  }
  if (!response.body) throw new StorageError('network', 'The download had no body.')
  const reader = response.body.getReader()
  let written = offset
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      const chunk = value instanceof Uint8Array ? value : new Uint8Array(value)
      if (written + chunk.length > want) {
        throw new StorageError('network', 'The download was larger than the pinned size.')
      }
      access.write(chunk, { at: written })
      written += chunk.length
      onProgress?.(written)
    }
  } catch (error) {
    access.flush()
    if (error instanceof StorageError) throw error
    if (isQuota(error)) throw error
    throw new StorageError('network', `The download failed: ${error.message}. Retry to resume.`)
  }
  access.flush()
  return written
}

async function readVerified(dir, file, sidecar) {
  try {
    const handle = await dir.getFileHandle(file.path)
    const access = await handle.createSyncAccessHandle()
    try {
      if (access.getSize() !== file.bytes) return false
      const marked = await readSidecar(dir, sidecar)
      if (marked === file.sha256) return true
      const digest = hashAccess(access)
      if (digest !== file.sha256) {
        access.truncate(0)
        access.flush()
        return false
      }
      await writeSidecar(dir, sidecar, digest)
      return true
    } finally {
      access.close()
    }
  } catch (error) {
    if (error?.name === 'NotFoundError') return false
    throw error
  }
}

function hashAccess(access) {
  const hash = createSha256()
  const size = access.getSize()
  const buf = new Uint8Array(Math.min(CHUNK, Math.max(size, 1)))
  let at = 0
  while (at < size) {
    const want = Math.min(buf.length, size - at)
    const view = want === buf.length ? buf : buf.subarray(0, want)
    const got = access.read(view, { at })
    if (got !== want) throw new StorageError('io', 'A stored model file could not be read.')
    hash.update(view)
    at += want
  }
  return hash.digest()
}

async function readSidecar(dir, name) {
  try {
    const handle = await dir.getFileHandle(name)
    const file = await handle.getFile()
    return (await file.text()).trim()
  } catch (error) {
    if (error?.name === 'NotFoundError') return null
    throw error
  }
}

async function writeSidecar(dir, name, digest) {
  const handle = await dir.getFileHandle(name, { create: true })
  const access = await handle.createSyncAccessHandle()
  try {
    const bytes = new TextEncoder().encode(digest)
    access.truncate(0)
    access.write(bytes, { at: 0 })
    access.flush()
  } finally {
    access.close()
  }
}

async function removeIfPresent(dir, name) {
  try { await dir.removeEntry(name) } catch (error) {
    if (error?.name !== 'NotFoundError') throw error
  }
}

function isQuota(error) {
  return error?.name === 'QuotaExceededError'
    || error?.code === 22
    || /quota|no space/i.test(error?.message ?? '')
}
