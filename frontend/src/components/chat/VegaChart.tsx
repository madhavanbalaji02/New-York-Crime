import { useEffect, useRef, useState } from 'react'
import type { ChartSpec } from '../../chat/types'
import { chunkRecovery, isChunkLoadError } from '../../shell/chunkRecovery'
import { StaleBuildNotice } from '../../shell/StaleBuildNotice'
import { cssVar, useTheme } from '../../shell/theme'

// Renders a Vega-Lite spec built by the chat service (it is assembled from real query rows
// in code, never written by the LLM). vega-embed is imported lazily: it is large, and only
// the chat page needs it. Expressions run through vega-interpreter instead of Vega's default
// code generator (which builds functions with `new Function`), so the site's Content Security
// Policy needs no 'unsafe-eval'.

// Vega's theme, read from the index.css tokens of the current light or dark theme.
const themeConfig = () => ({
  background: 'transparent',
  font: cssVar('--font-body') || 'system-ui, sans-serif',
  view: { stroke: 'transparent' },
  title: { color: cssVar('--text-strong'), fontSize: 14, fontWeight: 600, anchor: 'start', offset: 12 },
  axis: {
    labelColor: cssVar('--text-muted'),
    titleColor: cssVar('--text-secondary'),
    gridColor: cssVar('--grid'),
    domainColor: cssVar('--axis'),
    tickColor: cssVar('--axis'),
    labelFontSize: 12,
    titleFontSize: 12,
    titleFontWeight: 500,
  },
  legend: { labelColor: cssVar('--text-primary'), titleColor: cssVar('--text-secondary'), labelFontSize: 12 },
  bar: { cornerRadiusEnd: 4 },
  line: { strokeWidth: 2 },
})

// The chat service's palette starts with the old brand red; swap in this theme's accent.
const SERVICE_RED = /#dc2626/gi

interface Props {
  spec: ChartSpec
  height?: number
  // Show the download menu (PNG / SVG); hidden in the compact inline card.
  actions?: boolean
}

export function VegaChart({ spec, height, actions = false }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  // 'stale': the chart library's files belong to an older build; 'error': anything else.
  // Only the chart is replaced; the answer's text and table around it stay.
  const [failed, setFailed] = useState<'stale' | 'error' | null>(null)
  const { theme } = useTheme()

  useEffect(() => {
    let finalize: (() => void) | undefined
    let cancelled = false
    Promise.all([import('vega-embed'), import('vega-interpreter')])
      .then(([{ default: embed }, { expressionInterpreter }]) => {
        if (cancelled || !ref.current) return
        // The card / panel header already shows the title; don't draw it twice.
        const { title: _title, ...rest } = spec
        void _title
        const themed = JSON.parse(JSON.stringify(rest).replace(SERVICE_RED, cssVar('--red')))
        const full = { ...themed, ...(height ? { height } : {}), config: themeConfig() }
        return embed(ref.current, full as never, {
          renderer: 'svg',
          // CSP: interpret expressions (no eval) and don't inject vega-embed's <style> tag.
          ast: true,
          expr: expressionInterpreter,
          defaultStyle: false,
          actions: actions ? { export: true, source: false, compiled: false, editor: false } : false,
          tooltip: { theme: theme === 'dark' ? 'dark' : 'light' },
        }).then((result) => {
          finalize = () => result.finalize()
        })
      })
      .catch((e: unknown) => {
        if (cancelled) return
        console.warn('The chart could not be drawn.', e)
        setFailed(chunkRecovery.isStale() || isChunkLoadError(e) ? 'stale' : 'error')
      })
    return () => {
      cancelled = true
      finalize?.()
    }
  }, [spec, height, actions, theme])

  if (failed === 'stale') return <StaleBuildNotice />
  if (failed === 'error') return <p className="status status-error">This chart could not be drawn.</p>
  return <div ref={ref} className="vega-chart" />
}
