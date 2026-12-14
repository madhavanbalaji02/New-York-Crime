import { useEffect, useRef, useState } from 'react'
import type { ChartSpec } from '../../chat/types'

// Renders a Vega-Lite spec built by the chat service (it is assembled from real query rows
// in code, never written by the LLM). vega-embed is imported lazily: it is large, and only
// the chat page needs it.

// Dark theme matching index.css tokens (--text-secondary, --grid, --axis, Roboto).
const THEME = {
  background: 'transparent',
  font: 'Roboto, system-ui, sans-serif',
  view: { stroke: 'transparent' },
  title: { color: '#ffffff', fontSize: 14, fontWeight: 500, anchor: 'start', offset: 12 },
  axis: {
    labelColor: '#9ca3af',
    titleColor: '#9ca3af',
    gridColor: 'rgba(255, 255, 255, 0.06)',
    domainColor: 'rgba(255, 255, 255, 0.16)',
    tickColor: 'rgba(255, 255, 255, 0.16)',
    labelFontSize: 12,
    titleFontSize: 12,
    titleFontWeight: 500,
  },
  legend: { labelColor: '#e8e8ec', titleColor: '#9ca3af', labelFontSize: 12 },
  bar: { cornerRadiusEnd: 3 },
  line: { strokeWidth: 2 },
}

interface Props {
  spec: ChartSpec
  height?: number
  // Show the download menu (PNG / SVG); hidden in the compact inline card.
  actions?: boolean
}

export function VegaChart({ spec, height, actions = false }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let finalize: (() => void) | undefined
    let cancelled = false
    import('vega-embed')
      .then(({ default: embed }) => {
        if (cancelled || !ref.current) return
        // The card / panel header already shows the title; don't draw it twice.
        const { title: _title, ...rest } = spec
        void _title
        const full = { ...rest, ...(height ? { height } : {}), config: THEME }
        return embed(ref.current, full as never, {
          renderer: 'svg',
          actions: actions ? { export: true, source: false, compiled: false, editor: false } : false,
          tooltip: { theme: 'dark' },
        }).then((result) => {
          finalize = () => result.finalize()
        })
      })
      .catch((e: Error) => setError(e.message))
    return () => {
      cancelled = true
      finalize?.()
    }
  }, [spec, height, actions])

  if (error) return <p className="status status-error">Chart could not be drawn: {error}</p>
  return <div ref={ref} className="vega-chart" />
}
