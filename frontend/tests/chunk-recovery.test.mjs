// Recovery when a deploy has replaced the code a tab was loaded with (src/shell/chunkRecovery.ts):
// one guarded reload per build, never a loop, and no reload while unsaved work is on screen.
import assert from 'node:assert/strict'
import { beforeEach, test } from 'node:test'
import {
  createChunkRecovery,
  isChunkLoadError,
  RELOAD_KEY,
  STALE_MESSAGE,
} from '../src/shell/chunkRecovery.ts'

function memoryStorage() {
  const data = new Map()
  return {
    getItem: (k) => (data.has(k) ? data.get(k) : null),
    setItem: (k, v) => void data.set(k, String(v)),
    data,
  }
}

// One browser tab: its sessionStorage survives reloads; each load may run another build.
let storage
let reloads
beforeEach(() => {
  storage = memoryStorage()
  reloads = 0
})
const load = (buildId, overrides = {}) =>
  createChunkRecovery({
    buildId,
    storage: () => storage,
    reload: () => reloads++,
    ...overrides,
  })
const preloadError = () => new Event('vite:preloadError', { cancelable: true })

test('the first failed chunk of a build reloads once and suppresses the raw error', () => {
  const tab = load('/assets/index-AAAA.js')
  const event = preloadError()
  assert.equal(tab.onPreloadError(event), true)
  assert.equal(event.defaultPrevented, true)
  assert.equal(reloads, 1)
  assert.equal(tab.isStale(), true)
  assert.equal(storage.data.get(RELOAD_KEY), '/assets/index-AAAA.js')
})

test('a second failure for the same build shows the notice instead of reloading again', () => {
  load('/assets/index-AAAA.js').onPreloadError(preloadError())
  // After the reload the browser still runs the same build (the file is really gone).
  const again = load('/assets/index-AAAA.js')
  const event = preloadError()
  assert.equal(again.onPreloadError(event), false)
  assert.equal(event.defaultPrevented, true)
  assert.equal(reloads, 1, 'no second reload: no loop')
  assert.equal(again.isStale(), true, 'the failed part shows STALE_MESSAGE')
  // Later failures in the same page stay quiet too: the guard is not cleared on load.
  assert.equal(again.onPreloadError(preloadError()), false)
  assert.equal(reloads, 1)
})

test('a new build is eligible for its own single recovery', () => {
  load('/assets/index-AAAA.js').onPreloadError(preloadError())
  const next = load('/assets/index-BBBB.js')
  assert.equal(next.onPreloadError(preloadError()), true)
  assert.equal(reloads, 2)
  assert.equal(load('/assets/index-BBBB.js').onPreloadError(preloadError()), false)
  assert.equal(reloads, 2)
})

test('no automatic reload while unsaved work is on screen; the notice shows instead', () => {
  const tab = load('/assets/index-AAAA.js')
  const release = tab.holdReload()
  assert.equal(tab.onPreloadError(preloadError()), false)
  assert.equal(reloads, 0)
  assert.equal(tab.isStale(), true)
  assert.equal(storage.data.has(RELOAD_KEY), false, 'the build keeps its one attempt')
  release()
  release() // releasing twice does not unbalance the count
  assert.equal(tab.onPreloadError(preloadError()), true)
  assert.equal(reloads, 1)
})

test('without sessionStorage there is no guard, so no automatic reload', () => {
  for (const storageFn of [
    () => null,
    () => {
      throw new Error('SecurityError')
    },
    () => ({
      getItem: () => null,
      setItem: () => {
        throw new Error('QuotaExceededError')
      },
    }),
  ]) {
    const tab = load('/assets/index-AAAA.js', { storage: storageFn })
    assert.equal(tab.onPreloadError(preloadError()), false)
    assert.equal(tab.isStale(), true)
  }
  assert.equal(reloads, 0)
})

test('subscribers hear once that the build is stale', () => {
  const tab = load('/assets/index-AAAA.js')
  let heard = 0
  const stop = tab.subscribe(() => heard++)
  tab.onPreloadError(preloadError())
  tab.onPreloadError(preloadError())
  stop()
  assert.equal(heard, 1)
})

test('chunk-load errors are recognised; ordinary errors are not', () => {
  for (const m of [
    'Failed to fetch dynamically imported module: https://nyccrime.fyi/assets/vega-interpreter-BLkMPUUV.js',
    'Importing a module script failed.',
    'error loading dynamically imported module: https://nyccrime.fyi/assets/x.js',
    'Unable to preload CSS for /assets/x.css',
  ]) {
    assert.equal(isChunkLoadError(new TypeError(m)), true, m)
  }
  for (const e of [
    new TypeError("Cannot read properties of undefined (reading 'map')"),
    new Error('Network request failed'),
    new Error('Unrecognized signal name: "x"'),
    null,
    undefined,
    'boom',
  ]) {
    assert.equal(isChunkLoadError(e), false, String(e))
  }
})

test('the message names no file and no error', () => {
  assert.equal(STALE_MESSAGE, 'The site was updated. Reload to display this content.')
})

test('only vite:preloadError is handled: other window errors never reload', async () => {
  const target = new EventTarget()
  let count = 0
  globalThis.window = Object.assign(target, { location: { reload: () => count++ } })
  globalThis.sessionStorage = memoryStorage()
  try {
    const { installChunkRecovery } = await import('../src/shell/chunkRecovery.ts?install')
    installChunkRecovery()
    installChunkRecovery() // idempotent: one listener
    for (const type of ['error', 'unhandledrejection', 'vite:error']) {
      target.dispatchEvent(new Event(type, { cancelable: true }))
    }
    assert.equal(count, 0)
    const event = preloadError()
    target.dispatchEvent(event)
    assert.equal(event.defaultPrevented, true)
    assert.equal(count, 1)
    target.dispatchEvent(preloadError())
    assert.equal(count, 1, 'same build: no second reload')
  } finally {
    delete globalThis.window
    delete globalThis.sessionStorage
  }
})
