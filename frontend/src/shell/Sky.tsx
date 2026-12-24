import { useEffect, useRef } from 'react'
import { SKYLINE, STARS, type SkylineLayer } from './skyline'

// The backdrop behind every page: a sky that changes as you scroll, over the New York skyline
// (skyline.ts). In light mode it moves from a pale afternoon to a soft sunset, as on
// madhavanbalaji.com; in dark mode from dusk to a starry midnight. The skyline's three layers
// slide sideways at different speeds, like passing the city on a train, and their windows
// light up on the way down. Scroll progress (0 at the top, 1 at the bottom) is written to --p
// on the sky only, so each frame restyles just this subtree. The colors are in index.css.
export function Sky() {
  const skyRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const root = document.documentElement
    let frame = 0
    const update = () => {
      frame = 0
      // clientHeight is the stable layout viewport; innerHeight changes on phones as the
      // toolbar hides mid-scroll, which would make the sky jump.
      const max = root.scrollHeight - root.clientHeight
      const p = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0
      skyRef.current?.style.setProperty('--p', p.toFixed(4))
    }
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(update)
    }
    update()
    window.addEventListener('scroll', schedule, { passive: true })
    window.addEventListener('resize', schedule)
    // Page height changes on route changes and as data loads
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(schedule) : null
    ro?.observe(document.body)
    return () => {
      window.removeEventListener('scroll', schedule)
      window.removeEventListener('resize', schedule)
      ro?.disconnect()
      if (frame) cancelAnimationFrame(frame)
    }
  }, [])

  return (
    <div className="sky" ref={skyRef} aria-hidden="true">
      <div className="sky-layer sky-afternoon" />
      <div className="sky-layer sky-dawn" />
      <div className="sky-layer sky-golden" />
      <div className="sky-layer sky-sunset" />
      <svg className="sky-layer sky-stars">
        {STARS.map((s, i) => (
          <circle key={i} cx={`${s.x}%`} cy={`${s.y}%`} r={s.r} fillOpacity={s.o} />
        ))}
      </svg>
      <div className="skyline" aria-hidden="true">
        <Layer name="far" layer={SKYLINE.far} />
        <Layer name="mid" layer={SKYLINE.mid} />
        <Layer name="near" layer={SKYLINE.near} />
      </div>
    </div>
  )
}

// One skyline layer. Its width comes from its height and aspect ratio (CSS), and it
// slides from its left end at the top of the page to its right end at the bottom.
function Layer({ name, layer }: { name: string; layer: SkylineLayer }) {
  return (
    <div
      className={`skyline-layer skyline-${name}`}
      style={{ ['--ar' as string]: layer.width / layer.height }}
    >
      <svg viewBox={`0 0 ${layer.width} ${layer.height}`} preserveAspectRatio="xMinYMax slice">
        <path className="skyline-buildings" d={layer.buildings} />
        {layer.cables && <path className="skyline-cables" d={layer.cables} />}
        {layer.windows.map((d, i) =>
          d ? <path key={i} className={`skyline-windows skyline-windows-${i}`} d={d} /> : null,
        )}
      </svg>
    </div>
  )
}
