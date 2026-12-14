import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { flushSync } from 'react-dom'

// Light is the default, as on madhavanbalaji.com; a choice made with the switch is kept.
// index.html sets data-theme before the first paint so there is no flash.
export type Theme = 'light' | 'dark'

const ThemeContext = createContext<{ theme: Theme; toggle: () => void }>({
  theme: 'light',
  toggle: () => {},
})

const initial = (): Theme =>
  document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light'

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(initial)

  useEffect(() => {
    const root = document.documentElement
    root.setAttribute('data-theme', theme)
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute('content', theme === 'dark' ? '#0b1519' : '#f3f6fa')
    try {
      localStorage.setItem('theme', theme)
    } catch {
      /* private mode */
    }
  }, [theme])

  const toggle = useCallback(() => {
    const value: Theme = theme === 'dark' ? 'light' : 'dark'
    // The attribute changes before React re-renders, so cssVar() reads the new colors
    const next = () => {
      document.documentElement.setAttribute('data-theme', value)
      // flushSync: the view transition snapshots the page as soon as this returns
      flushSync(() => setTheme(value))
    }
    // A soft crossfade between the themes where the browser can snapshot the page
    const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown }
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    if (doc.startViewTransition && !reduce) doc.startViewTransition(next)
    else next()
  }, [theme])

  return <ThemeContext.Provider value={{ theme, toggle }}>{children}</ThemeContext.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export const useTheme = () => useContext(ThemeContext)

// The current value of a CSS custom property, for libraries that take colors as strings
// (Leaflet markers, Vega). Call it during render after useTheme() so it re-reads on a
// theme switch.
// eslint-disable-next-line react-refresh/only-export-components
export function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}
