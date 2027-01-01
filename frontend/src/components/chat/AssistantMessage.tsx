import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { mapCandidate } from '../../chat/mapDetect'
import { resolvedText } from '../../chat/resolved'
import { sendFeedback } from '../../chat/stream'
import type { FilterOptions, FilterState } from '../../chat/filters'
import type { ChatMessage, Step } from '../../chat/types'
import { ChatMap } from './ChatMap'
import { FilterBar } from './FilterBar'
import { QueryView, ResultTable } from './ResultViews'
import { VegaChart } from './VegaChart'

// Inline SVG rather than emoji: emoji need a colour-emoji font, which not every device has
// (the headless test browser rendered 👍 as an empty box).
function Thumb({ down = false }: { down?: boolean }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"
      style={down ? { transform: 'rotate(180deg)' } : undefined}>
      <path d="M7 10v12M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
    </svg>
  )
}

// One assistant turn: streamed Markdown answer, chart card, data/query disclosure and thumbs
// up/down. Markdown is rendered by react-markdown with its defaults, which never render raw
// HTML from the model's output.

const STEP_LABEL: Record<Step, string> = {
  planning: 'Understanding your question…',
  searching_graph: 'Querying the crime graph…',
  querying_sql: 'Searching the historical records…',
  forecasting: 'Reading the forecasts…',
  locating: 'Finding that place and the crime around it…',
  searching_knowledge: 'Looking that up…',
  writing: 'Writing the answer…',
}

const SOURCE_LABEL: Record<string, string> = {
  graph: 'crime graph (last five years)',
  sql: 'full crime records (since 2006)',
  forecast: 'forecast models',
}

function formatDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00`)
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}

interface Props {
  message: ChatMessage
  onExpand: (m: ChatMessage) => void
  onFeedback: (id: string, value: 0 | 1) => void
  busy: boolean
  onApplyFilters: (before: FilterState | null, after: FilterState, options: FilterOptions) => Promise<boolean>
}

export function AssistantMessage({ message: m, onExpand, onFeedback, busy, onApplyFilters }: Props) {
  const [feedbackError, setFeedbackError] = useState(false)
  const chartTitle = (m.chart?.title as string | undefined) || 'Chart'
  const mapFor = !m.pending && m.table ? mapCandidate(m.table) : null
  const vote = async (value: 0 | 1) => {
    if (!m.traceId || m.feedback === value) return
    onFeedback(m.id, value)
    try {
      await sendFeedback(m.traceId, value)
      setFeedbackError(false)
    } catch {
      setFeedbackError(true)
    }
  }

  return (
    <div className="msg msg-assistant">
      {m.pending && !m.content && (
        <p className="msg-step" aria-live="polite">
          <span className="dot-pulse" aria-hidden="true" />
          {m.fromFilters ? 'Updating the answer with the changed filters…' : m.step ? STEP_LABEL[m.step] : 'Thinking…'}
        </p>
      )}
      {m.resolved && resolvedText(m.resolved) && (
        <p className="msg-resolved">Read as: {resolvedText(m.resolved)}</p>
      )}
      {m.content && (
        <div className="msg-body">
          <ReactMarkdown>{m.content}</ReactMarkdown>
        </div>
      )}
      {m.error && <p className="status status-error">{m.error}</p>}
      {m.stopped && !m.error && <p className="card-note">Stopped.</p>}

      {m.chart && (
        <div className="chart-card">
          <div className="chart-card-head">
            <span>{chartTitle}</span>
            <button type="button" className="link-btn" onClick={() => onExpand(m)}>
              Expand ↗
            </button>
          </div>
          <VegaChart spec={m.chart} height={240} />
        </div>
      )}

      {mapFor && m.table && <ChatMap table={m.table} candidate={mapFor} />}

      {!m.pending && (m.table || m.query) && (
        <details className="table-view">
          <summary>Data &amp; query</summary>
          {m.table && <ResultTable table={m.table} maxRows={50} />}
          {m.query && <QueryView query={m.query} />}
          {!m.chart && (m.table?.rows.length ?? 0) > 50 && (
            <button type="button" className="link-btn" onClick={() => onExpand(m)}>
              Open full table ↗
            </button>
          )}
        </details>
      )}

      {!m.pending && !m.error && m.filters && (
        <FilterBar filters={m.filters} busy={busy} onApply={onApplyFilters} />
      )}

      {!m.pending && (
        <div className="msg-foot">
          {m.dataThrough && m.outcome === 'answered' && m.query && (
            <span className="card-note">
              Source: {SOURCE_LABEL[m.query.source] ?? 'crime data'} · data through {formatDate(m.dataThrough)}
            </span>
          )}
          {m.traceId && (
            <span className="feedback" role="group" aria-label="Rate this answer">
              <button
                type="button"
                className={`icon-btn${m.feedback === 1 ? ' selected' : ''}`}
                aria-pressed={m.feedback === 1}
                aria-label="Helpful"
                onClick={() => vote(1)}
              >
                <Thumb />
              </button>
              <button
                type="button"
                className={`icon-btn${m.feedback === 0 ? ' selected' : ''}`}
                aria-pressed={m.feedback === 0}
                aria-label="Not helpful"
                onClick={() => vote(0)}
              >
                <Thumb down />
              </button>
              {feedbackError && <span className="card-note">Couldn't save that.</span>}
            </span>
          )}
        </div>
      )}
    </div>
  )
}
