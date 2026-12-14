import { useEffect } from 'react'

// Cards rise into place as they scroll into view, a few at a time, like the sections on
// madhavanbalaji.com. Only the JS adds the hidden state, so nothing stays hidden if this
// never runs; reduced motion skips it entirely.
const SELECTOR = '.page .card, .page .stat-tile, .page .forecast-day'

export function useReveal(key: string) {
  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return undefined
    if (typeof IntersectionObserver === 'undefined') return undefined

    const io = new IntersectionObserver(
      (entries) => {
        let n = 0
        for (const entry of entries) {
          if (!entry.isIntersecting) continue
          const el = entry.target as HTMLElement
          el.style.setProperty('--reveal-delay', `${Math.min(n++, 6) * 70}ms`)
          el.classList.add('is-in')
          io.unobserve(el)
        }
      },
      { rootMargin: '0px 0px -6% 0px', threshold: 0.04 },
    )

    const seen = new WeakSet<Element>()
    const scan = () => {
      document.querySelectorAll(SELECTOR).forEach((el) => {
        if (seen.has(el)) return
        seen.add(el)
        el.classList.add('reveal')
        io.observe(el)
      })
    }
    scan()
    // Cards appear later as data loads
    const mo = new MutationObserver(scan)
    const root = document.getElementById('root')
    if (root) mo.observe(root, { childList: true, subtree: true })
    return () => {
      io.disconnect()
      mo.disconnect()
    }
  }, [key])
}
