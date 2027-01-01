// Shapes of the /rag-api/chat server-sent events (rag/DESIGN.md section 6) and of a chat
// message as the page keeps it.

import type { Filters } from './filters.ts'

export type ChartSpec = Record<string, unknown>

export interface TableData {
  columns: string[]
  rows: Record<string, unknown>[]
  truncated: boolean
}

export interface QueryInfo {
  language: 'cypher' | 'sql' | 'forecast'
  text: string
  source: 'graph' | 'sql' | 'forecast' | ''
}

// How the assistant read the question: the resolved period and places (shown before the answer).
export interface ResolvedInfo {
  period: string | null
  note: string | null
  places: { mentioned: string | null; name: string; type: string }[]
}

export type Step =
  | 'planning'
  | 'searching_graph'
  | 'querying_sql'
  | 'forecasting'
  | 'locating'
  | 'searching_knowledge'
  | 'writing'

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  at?: number // when the message was sent, ms (drives the 24 h expiry)
  // assistant only
  pending?: boolean
  step?: Step
  table?: TableData
  chart?: ChartSpec
  query?: QueryInfo
  resolved?: ResolvedInfo
  filters?: Filters
  fromFilters?: boolean // the answer to changed filters, not to a typed question
  traceId?: string | null
  outcome?: string
  dataThrough?: string | null
  error?: string
  stopped?: boolean
  feedback?: 0 | 1
}

export interface DoneEvent {
  trace_id: string | null
  outcome: string // answered | clarify | refused | off_topic | busy | rate_limited | error | ...
  data_through: string | null
  route?: string
  validation?: string // passed | regenerated | data_only | not_needed
  llm_calls?: number
}
