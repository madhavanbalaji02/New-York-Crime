import { useEffect, useRef, useState } from 'react'
import type { ChatMessage } from '../../chat/types'
import { QueryView, ResultTable } from './ResultViews'
import { VegaChart } from './VegaChart'

// Side panel (full screen on narrow viewports) for one answer: a large chart with a
// download menu, the full table, and the query that produced it.

type Tab = 'chart' | 'table' | 'query'

export function ChartPanel({ message, onClose }: { message: ChatMessage; onClose: () => void }) {
  const tabs: Tab[] = [
    ...(message.chart ? (['chart'] as Tab[]) : []),
    ...(message.table ? (['table'] as Tab[]) : []),
    ...(message.query ? (['query'] as Tab[]) : []),
  ]
  const [tab, setTab] = useState<Tab>(tabs[0] ?? 'table')
  const closeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const title = (message.chart?.title as string | undefined) || 'Result'

  return (
    <aside className="chat-panel" role="dialog" aria-label={title}>
      <div className="chat-panel-head">
        <h2>{title}</h2>
        <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close panel">
          ✕
        </button>
      </div>
      {tabs.length > 1 && (
        <div className="chat-tabs" role="tablist">
          {tabs.map((t) => (
            <button
              key={t}
              type="button"
              role="tab"
              aria-selected={tab === t}
              className={tab === t ? 'active' : undefined}
              onClick={() => setTab(t)}
            >
              {t === 'chart' ? 'Chart' : t === 'table' ? 'Table' : 'Query'}
            </button>
          ))}
        </div>
      )}
      <div className="chat-panel-body">
        {tab === 'chart' && message.chart && <VegaChart spec={message.chart} height={380} actions />}
        {tab === 'table' && message.table && <ResultTable table={message.table} maxRows={1000} />}
        {tab === 'query' && message.query && <QueryView query={message.query} />}
      </div>
    </aside>
  )
}
