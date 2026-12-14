import { useEffect, useRef } from 'react'

// Light-mode backdrop from madhavanbalaji.com: a fixed sky that moves from a pale
// afternoon to a soft sunset as you scroll. Scroll progress (0 at the top, 1 at the
// bottom) is written to --p on the sky only, so each frame restyles just this subtree.
// Hidden in dark mode by CSS.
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
      <div className="sky-clouds sky-clouds-day" />
      <div className="sky-clouds sky-clouds-dusk" />
    </div>
  )
}
