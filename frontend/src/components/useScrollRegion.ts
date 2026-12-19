import { useLayoutEffect, useRef, useState } from 'react'

// Props for a box that scrolls on its own (a wide table, the heatmap, a long query) instead of
// widening the page. While its content overflows, the box is a labelled region with a Tab stop:
// keyboard users can reach it and scroll it with the arrow keys, and screen readers say what it
// holds. When everything fits it is a plain box, so it adds no empty Tab stop.
export function useScrollRegion<T extends HTMLElement>(label: string) {
  const ref = useRef<T>(null)
  const [scrolls, setScrolls] = useState(false)

  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const check = () =>
      setScrolls(el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1)
    // The box keeps its size while its content grows (rows arrive, a filter changes), so watch
    // the children as well as the box itself.
    const resize = new ResizeObserver(check)
    const watch = () => {
      resize.observe(el)
      for (const child of el.children) resize.observe(child)
      check()
    }
    const mutation = new MutationObserver(watch)
    mutation.observe(el, { childList: true })
    watch()
    return () => {
      resize.disconnect()
      mutation.disconnect()
    }
  }, [])

  // data-scroll-region marks every such box for tests/browser/layout.mjs.
  const marker = { 'data-scroll-region': '' }
  return scrolls
    ? { ref, ...marker, role: 'region' as const, 'aria-label': label, tabIndex: 0 }
    : { ref, ...marker }
}
