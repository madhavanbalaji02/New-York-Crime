import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent as ReactPointerEvent, MouseEvent as ReactMouseEvent } from 'react'
import haptic, { needsTapLayer } from './haptics'

// A Liquid Glass selection "lens", ported from madhavanbalaji.com (useGlassLens.js) and
// modelled on the iOS 26 tab bar. Touch the selected item and it lifts into clear glass
// that magnifies what is beneath; slide (from anywhere on the bar) and it tracks the
// finger; release or flick and it springs onto an item. Taps slide it across with the
// same physics.
//
// The motion uses Apple's published formulas:
//  - Springs are SwiftUI's presets, converted with Apple's response/damping-fraction
//    definition for a unit mass: stiffness = (2π / response)², damping = 4π·ζ / response.
//      tracking → .interactiveSpring() (response 0.15, ζ 0.86)
//      settling → .snappy              (response 0.5,  ζ 0.85)
//      lift     → .bouncy              (response 0.5,  ζ 0.7)
//  - Flicks pick an item by projecting the release velocity with UIScrollView's normal
//    deceleration rate (0.998), as in WWDC18 "Designing Fluid Interfaces".
//  - Dragging past either end rubber-bands with UIScrollView's formula
//    (1 − 1 / (x·0.55 / d + 1)) · d, with d = 22 px.
//  - On touch screens a light haptic tick marks each item the glass passes over.
//
// It runs on requestAnimationFrame and writes styles directly; dragging never
// re-renders React. The caller renders the bar, its items, and inside the bar a
// .glass-lens > .glass-lens-content holding copies of the items (ghostRef).

type Spring = { k: number; c: number }
const appleSpring = (response: number, dampingFraction: number): Spring => ({
  k: ((2 * Math.PI) / response) ** 2,
  c: (4 * Math.PI * dampingFraction) / response,
})
const SPRING = {
  track: appleSpring(0.15, 0.86),
  settle: appleSpring(0.5, 0.85),
  lift: appleSpring(0.5, 0.7),
}
const LIFT = 1.2
const DECELERATION = 0.998
const RUBBER_BAND = 22
const project = (velocity: number) => ((velocity / 1000) * DECELERATION) / (1 - DECELERATION)
const rubberBand = (over: number, d: number) =>
  (1 - 1 / ((Math.abs(over) * 0.55) / d + 1)) * d * Math.sign(over)
const reduced = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

type Rect = { x: number; y: number; w: number; h: number; c: number }
type Drag = {
  id: number
  startX: number
  startY: number
  barX: number
  moved: boolean
  grab: number
  samples: { t: number; x: number }[]
  touch: boolean
  over: string | null
}
type Anim = {
  c: number
  w: number
  s: number
  vc: number
  vw: number
  vs: number
  tc: number
  tw: number
  ts: number
  spring: Spring
  raf: number
  last: number
  ready: boolean
}

export default function useGlassLens({
  keys,
  active,
  onSelect,
  enabled = true,
}: {
  keys: string[]
  active: string | null
  onSelect: (key: string) => void
  enabled?: boolean
}) {
  const barRef = useRef<HTMLDivElement | null>(null)
  const lensRef = useRef<HTMLSpanElement | null>(null)
  const contentRef = useRef<HTMLSpanElement | null>(null)
  const items = useRef<Record<string, HTMLElement | null>>({})
  const ghosts = useRef<Record<string, HTMLElement | null>>({})
  const drag = useRef<Drag | null>(null)
  const fromDrag = useRef(false)
  const lastTouch = useRef(false)
  const [tapLayer, setTapLayer] = useState(false)
  useEffect(() => setTapLayer(needsTapLayer()), [])
  const tapLayerOn = useRef(false)
  tapLayerOn.current = tapLayer
  const activeRef = useRef(active)
  activeRef.current = active
  const anim = useRef<Anim>({
    c: 0,
    w: 0,
    s: 1,
    vc: 0,
    vw: 0,
    vs: 0,
    tc: 0,
    tw: 0,
    ts: 1,
    spring: SPRING.settle,
    raf: 0,
    last: 0,
    ready: false,
  })

  const keysKey = keys.join('|')
  const lift = (on: boolean) => barRef.current?.classList.toggle('is-lifted', on)

  // Sub-pixel item geometry relative to the bar's padding box
  const rectOf = useCallback((key: string): Rect | null => {
    const el = items.current[key]
    const bar = barRef.current
    if (!el || !bar) return null
    const b = bar.getBoundingClientRect()
    const r = el.getBoundingClientRect()
    if (r.width === 0) return null
    const x = r.left - b.left - bar.clientLeft + bar.scrollLeft
    const y = r.top - b.top - bar.clientTop
    return { x, y, w: r.width, h: r.height, c: x + r.width / 2 }
  }, [])

  const paint = useCallback(() => {
    const a = anim.current
    const lens = lensRef.current
    const content = contentRef.current
    if (!lens || !content) return
    // Speed stretches the glass along the direction of travel and thins it slightly
    const stretch = Math.min(0.2, Math.abs(a.vc) / 3000)
    const sx = a.s * (1 + stretch)
    const sy = a.s * (1 - stretch * 0.4)
    const x = a.c - a.w / 2
    lens.style.width = `${a.w}px`
    lens.style.transform = `translate3d(${x}px,0,0) scale(${sx},${sy})`
    content.style.transform = `translate(${-x}px,${-lens.offsetTop}px)`
  }, [])

  const tick = useCallback(
    (t: number) => {
      const a = anim.current
      const dt = Math.min(1 / 30, a.last ? (t - a.last) / 1000 : 1 / 60)
      a.last = t
      const n = 8
      const h = dt / n // small sub-steps keep the stiff tracking spring stable
      for (let i = 0; i < n; i++) {
        const { k, c } = a.spring
        const L = SPRING.lift
        a.vc += (-k * (a.c - a.tc) - c * a.vc) * h
        a.c += a.vc * h
        a.vw += (-k * (a.w - a.tw) - c * a.vw) * h
        a.w += a.vw * h
        a.vs += (-L.k * (a.s - a.ts) - L.c * a.vs) * h
        a.s += a.vs * h
      }
      const still =
        Math.abs(a.c - a.tc) < 0.02 &&
        Math.abs(a.vc) < 0.5 &&
        Math.abs(a.w - a.tw) < 0.02 &&
        Math.abs(a.vw) < 0.5 &&
        Math.abs(a.s - a.ts) < 0.0005 &&
        Math.abs(a.vs) < 0.01
      if (still) {
        Object.assign(a, { c: a.tc, w: a.tw, s: a.ts, vc: 0, vw: 0, vs: 0, raf: 0, last: 0 })
        if (!drag.current && a.ts === 1) lift(false)
      } else {
        a.raf = requestAnimationFrame(tick)
      }
      paint()
    },
    [paint],
  )

  const animateTo = useCallback(
    (c: number, w: number, s: number, spring: Spring) => {
      const a = anim.current
      if (reduced()) {
        Object.assign(a, { c, w, s: 1, tc: c, tw: w, ts: 1, vc: 0, vw: 0, vs: 0 })
        lift(false)
        paint()
        return
      }
      Object.assign(a, { tc: c, tw: w, ts: s, spring })
      if (!a.raf) {
        a.last = 0
        a.raf = requestAnimationFrame(tick)
      }
    },
    [paint, tick],
  )

  const snapTo = useCallback(
    (r: Rect) => {
      const a = anim.current
      cancelAnimationFrame(a.raf)
      Object.assign(a, {
        c: r.c,
        w: r.w,
        s: 1,
        tc: r.c,
        tw: r.w,
        ts: 1,
        vc: 0,
        vw: 0,
        vs: 0,
        raf: 0,
        last: 0,
      })
      lift(false)
      paint()
    },
    [paint],
  )

  // Place the lens vertically and the copies inside it exactly over the real items
  const layout = useCallback(() => {
    const lens = lensRef.current
    let top: number | null = null
    for (const key of keysKey.split('|')) {
      const r = rectOf(key)
      const g = ghosts.current[key]
      if (!r) continue
      if (top === null && lens) {
        top = r.y
        lens.style.top = `${r.y}px`
        lens.style.height = `${r.h}px`
      }
      if (g)
        Object.assign(g.style, {
          left: `${r.x}px`,
          top: `${r.y}px`,
          width: `${r.w}px`,
          height: `${r.h}px`,
        })
    }
  }, [keysKey, rectOf])

  // Follow the selected item
  useLayoutEffect(() => {
    const a = anim.current
    const bar = barRef.current
    if (!enabled) {
      a.ready = false
      return undefined
    }
    if (!bar) return undefined
    const r = active != null ? rectOf(active) : null
    bar.classList.toggle('lens-off', !r) // nothing selected: the lens fades away
    if (!r) {
      a.ready = false
      return undefined
    }
    layout()
    if (!a.ready) {
      a.ready = true
      snapTo(r)
      return undefined
    }
    if (drag.current?.moved) return undefined
    if (fromDrag.current) {
      fromDrag.current = false
      return undefined
    }
    if (reduced()) {
      snapTo(r)
      return undefined
    }
    // A tap: the glass lifts while it travels, then lands (with a tick on touch screens)
    if (lastTouch.current) {
      lastTouch.current = false
      if (!tapLayerOn.current) haptic()
    }
    lift(true)
    animateTo(r.c, r.w, LIFT * 0.92, SPRING.settle)
    const id = setTimeout(() => animateTo(r.c, r.w, 1, SPRING.settle), 160)
    return () => clearTimeout(id)
  }, [active, enabled, rectOf, layout, animateTo, snapTo])

  // Re-measure when the bar changes size (fonts, rotation, window resize)
  useEffect(() => {
    const bar = barRef.current
    if (!enabled || !bar) return undefined
    const resync = () => {
      layout()
      if (drag.current) return
      const r = activeRef.current != null ? rectOf(activeRef.current) : null
      if (r) {
        anim.current.ready = true
        bar.classList.remove('lens-off')
        snapTo(r)
      }
    }
    let size = `${bar.offsetWidth}x${bar.offsetHeight}`
    const ro =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => {
            const next = `${bar.offsetWidth}x${bar.offsetHeight}`
            if (next !== size) {
              size = next
              resync()
            }
          })
        : null
    ro?.observe(bar)
    let live = true
    document.fonts?.ready.then(() => {
      if (live && !anim.current.raf) resync()
    })
    return () => {
      live = false
      ro?.disconnect()
    }
  }, [enabled, rectOf, layout, snapTo])

  useEffect(() => {
    const a = anim.current
    return () => cancelAnimationFrame(a.raf)
  }, [])

  const nearest = (centre: number) => {
    let best: { key: string; r: Rect } | null = null
    for (const key of keys) {
      const r = rectOf(key)
      if (r && (!best || Math.abs(r.c - centre) < Math.abs(best.r.c - centre))) best = { key, r }
    }
    return best
  }

  // While a finger drags the glass it covers the label it is on, so a small bubble
  // above the finger names the item it will land on (like the iOS key preview).
  const bubbleRef = useRef<HTMLDivElement | null>(null)
  const labelOf = (el: HTMLElement) => {
    const spans = [...el.querySelectorAll('span')].filter(
      (sp) => sp.offsetWidth > 0 && !sp.querySelector('span'),
    )
    return (spans[0] || el).textContent?.trim() ?? ''
  }
  const showBubble = (key: string, clientX: number) => {
    const bar = barRef.current
    const item = items.current[key]
    if (!bar || !item) return
    const r = bar.getBoundingClientRect()
    if (r.top < 64) return
    let b = bubbleRef.current
    if (!b) {
      b = document.createElement('div')
      b.className = 'glass-bubble'
      b.setAttribute('aria-hidden', 'true')
      document.body.appendChild(b)
      bubbleRef.current = b
    }
    const text = labelOf(item)
    if (b.textContent !== text) b.textContent = text
    const half = b.offsetWidth / 2 + 8
    const x = Math.max(half, Math.min(window.innerWidth - half, clientX))
    b.style.left = `${x}px`
    b.style.top = `${r.top - 12}px`
    b.classList.add('is-on')
  }
  const hideBubble = () => bubbleRef.current?.classList.remove('is-on')
  useEffect(
    () => () => {
      bubbleRef.current?.remove()
      bubbleRef.current = null
    },
    [],
  )

  const cancel = () => {
    hideBubble()
    drag.current = null
    barRef.current?.classList.remove('is-dragging')
    const r = activeRef.current != null ? rectOf(activeRef.current) : null
    if (r) animateTo(r.c, r.w, 1, SPRING.settle)
  }

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    lastTouch.current = e.pointerType === 'touch'
    if (!enabled || active == null || !e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0))
      return
    const a = anim.current
    const bar = barRef.current
    if (!bar || !rectOf(active)) return
    const barX = bar.getBoundingClientRect().left + bar.clientLeft
    const px = e.clientX - barX
    const onLens = Math.abs(px - a.c) <= a.w / 2
    drag.current = {
      id: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      barX,
      moved: false,
      grab: onLens ? px - a.c : 0,
      samples: [{ t: e.timeStamp, x: e.clientX }],
      touch: e.pointerType === 'touch',
      over: activeRef.current,
    }
    // Touching the selected item lifts the glass straight away, as in iOS
    if (onLens && !reduced()) {
      lift(true)
      animateTo(a.tc, a.tw, LIFT, SPRING.settle)
    }
  }

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = drag.current
    const bar = barRef.current
    if (!d || d.id !== e.pointerId || !bar) return
    if (!d.moved) {
      const dx = Math.abs(e.clientX - d.startX)
      const dy = Math.abs(e.clientY - d.startY)
      if (dx < 6) {
        if (dy > 10) cancel()
        return
      }
      d.moved = true
      try {
        bar.setPointerCapture(e.pointerId)
      } catch {
        /* pointer already gone */
      }
      bar.classList.add('is-dragging')
      lift(true)
    }
    d.samples.push({ t: e.timeStamp, x: e.clientX })
    while (d.samples.length > 2 && e.timeStamp - d.samples[0].t > 100) d.samples.shift()

    const first = rectOf(keys[0])
    const last = rectOf(keys[keys.length - 1])
    let centre = e.clientX - d.barX - d.grab
    const hit = nearest(centre)
    if (!hit || !first || !last) return
    if (hit.key !== d.over) {
      d.over = hit.key
      if (d.touch) haptic()
    }
    if (d.touch) showBubble(hit.key, e.clientX)
    if (centre < first.c) centre = first.c + rubberBand(centre - first.c, RUBBER_BAND)
    else if (centre > last.c) centre = last.c + rubberBand(centre - last.c, RUBBER_BAND)
    animateTo(centre, hit.r.w, LIFT, SPRING.track)
  }

  const onPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = drag.current
    if (!d || d.id !== e.pointerId) return
    if (!d.moved) {
      cancel() // a tap: the item's own click handler selects it
      return
    }
    hideBubble()
    drag.current = null
    barRef.current?.classList.remove('is-dragging')

    // Release velocity over the last ~100 ms, projected to where a flick would carry it
    d.samples.push({ t: e.timeStamp, x: e.clientX })
    const recent = d.samples.filter((p) => e.timeStamp - p.t <= 100)
    const s0 = recent[0]
    const s1 = recent[recent.length - 1]
    const v = recent.length > 1 && s1.t > s0.t ? ((s1.x - s0.x) / (s1.t - s0.t)) * 1000 : 0
    const target = nearest(e.clientX - d.barX - d.grab + project(v))
    if (!target) return
    animateTo(target.r.c, target.r.w, 1, SPRING.settle)
    if (d.touch && target.key !== d.over) haptic()
    if (target.key !== activeRef.current) {
      fromDrag.current = true
      onSelect(target.key)
    }

    // The release may also fire a click on the item under the pointer; swallow it
    const block = (ev: Event) => {
      ev.stopPropagation()
      ev.preventDefault()
    }
    window.addEventListener('click', block, { capture: true, once: true })
    setTimeout(() => window.removeEventListener('click', block, { capture: true }), 80)
  }

  // iPhone/iPad: the tap lands on an invisible label that toggles a switch (which makes
  // Safari tick), then is passed on to the item underneath.
  const onTapLayerClick = (e: ReactMouseEvent<HTMLLabelElement>) => {
    e.stopPropagation()
    if (e.target !== e.currentTarget) return // the label's own echo on its switch
    let hit: HTMLElement | null = null
    let best = Infinity
    for (const key of keys) {
      const el = items.current[key]
      if (!el) continue
      const r = el.getBoundingClientRect()
      const inY = e.clientY >= r.top && e.clientY <= r.bottom
      const dist =
        e.clientX < r.left ? r.left - e.clientX : e.clientX > r.right ? e.clientX - r.right : 0
      if (inY && dist < best) {
        best = dist
        hit = el
      }
    }
    hit?.click()
  }
  const hapticLayer = tapLayer ? (
    <label className="glass-tap" aria-hidden="true" onClick={onTapLayerClick}>
      <input type="checkbox" {...{ switch: '' }} tabIndex={-1} />
    </label>
  ) : null

  const barProps = {
    ref: barRef,
    onPointerDown,
    onPointerMove,
    onPointerUp,
    onPointerCancel: (e: ReactPointerEvent<HTMLDivElement>) => {
      if (drag.current?.id === e.pointerId) cancel()
    },
    onLostPointerCapture: (e: ReactPointerEvent<HTMLDivElement>) => {
      if (e.target === barRef.current && drag.current?.moved && drag.current.id === e.pointerId)
        cancel()
    },
    onDragStart: (e: React.DragEvent) => e.preventDefault(), // links: no native drag ghost
  }

  return {
    barProps,
    hapticLayer,
    lensRef,
    contentRef,
    itemRef: (key: string) => (el: HTMLElement | null) => {
      items.current[key] = el
    },
    ghostRef: (key: string) => (el: HTMLElement | null) => {
      ghosts.current[key] = el
    },
  }
}
