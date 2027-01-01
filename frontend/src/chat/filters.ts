// The filters beside an answer (rag/src/nyc_crime_rag/filters.py). The page only holds and edits
// the values: which values exist, which can be combined and what they return is decided by the
// server. Pure functions, no React: tests/filters.test.mjs runs them as they are.

import { ChatHttpError, RAG_API } from './stream.ts'

export type AreaKind = 'borough' | 'precinct' | 'council_district' | 'neighborhood'
export interface Area {
  kind: AreaKind
  id: string
}

export interface FilterState {
  records: string
  measure: string
  areas: Area[]
  together: boolean
  left_out: Area[]
  crimes: string[]
  severity: string | null
  completed: boolean | null
  subway: boolean
  start: string
  end: string
  sex: string | null
  age: string | null
  split: string[]
  compare_year: number | null
  order: string | null
  rows: number | null
}

// answer: exactly the query behind this answer. previous: the last answer's, beside a question
// that could not be answered. start: all reported crime, when there is no answer yet.
export interface Filters {
  basis: 'answer' | 'previous' | 'start'
  state: FilterState
}

export interface FilterOptions {
  words: Record<string, Record<string, string>>
  crimes: { types: string[]; categories: string[] }
  areas: Record<AreaKind, { id: string; name: string; borough: string }[]>
  data_from: string
  data_through: string
  max_areas: number
  max_rows: number
  start: FilterState
}

export interface FilterCheck {
  problem: string | null
  unavailable: Record<string, Record<string, string>>
}

/** One line of the filters, which can be changed, put back or removed on its own. */
export type FilterKey =
  | 'records'
  | 'measure'
  | 'areas'
  | 'left_out'
  | 'crimes'
  | 'severity'
  | 'completed'
  | 'subway'
  | 'dates'
  | 'sex'
  | 'age'
  | 'split'
  | 'compare_year'
  | 'order'

export const FIELDS: Record<FilterKey, (keyof FilterState)[]> = {
  records: ['records'],
  measure: ['measure'],
  areas: ['areas', 'together'],
  left_out: ['left_out'],
  crimes: ['crimes'],
  severity: ['severity'],
  completed: ['completed'],
  subway: ['subway'],
  dates: ['start', 'end'],
  sex: ['sex'],
  age: ['age'],
  split: ['split'],
  compare_year: ['compare_year'],
  order: ['order', 'rows'],
}
export const KEYS = Object.keys(FIELDS) as FilterKey[]

/** Why some choices are grey, in the server's words: one sentence for each reason. */
export function whyNot(no: Record<string, string>, words: Record<string, string>, chosen: (string | null | undefined)[] = []): string | null {
  const open = Object.keys(words).filter((v) => !chosen.includes(v))
  const grey = open.filter((v) => no[v])
  // "The shooting records have no breakdown by sex.", the same for age and race: said once.
  const why = (v: string) => no[v].replace(/\bno breakdown by [^.]+\.$/, 'no such breakdown.')
  const reasons = [...new Set(grey.map(why))]
  if (!reasons.length) return null
  if (reasons.length === 1 && grey.length === open.length) return reasons[0]
  return reasons
    .map((r) => `Not available now: ${grey.filter((v) => why(v) === r).map((v) => words[v]).join(', ')}. ${r}`)
    .join(' ')
}

export const LABEL: Record<FilterKey, string> = {
  records: 'Records',
  measure: 'Measure',
  areas: 'Place',
  left_out: 'Leave out',
  crimes: 'Crime type',
  severity: 'Severity',
  completed: 'Completed or attempted',
  subway: 'Subway',
  dates: 'Dates',
  sex: 'Sex',
  age: 'Age',
  split: 'Split by',
  compare_year: 'Compare with',
  order: 'Order',
}

// What a removed filter becomes: no limit. The records, the measure and the dates always have a
// value, so they can be changed but not removed.
const NONE: Partial<FilterState> = {
  areas: [],
  together: false,
  left_out: [],
  crimes: [],
  severity: null,
  completed: null,
  subway: false,
  sex: null,
  age: null,
  split: [],
  compare_year: null,
  order: null,
  rows: null,
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

export function isSet(state: FilterState, key: FilterKey): boolean {
  return key in { records: 1, measure: 1, dates: 1 } || FIELDS[key].some((f) => !same(state[f], NONE[f]))
}

export const removable = (key: FilterKey) => FIELDS[key].every((f) => f in NONE)

/** The state with one line set to no limit. The order goes with the breakdown it orders. */
export function removed(state: FilterState, key: FilterKey): FilterState {
  if (!removable(key)) return state
  const fields = key === 'split' ? [...FIELDS.split, ...FIELDS.order] : FIELDS[key]
  return { ...state, ...Object.fromEntries(fields.map((f) => [f, NONE[f]])) }
}

/** The state with one line as it was in `from`. */
export function restored(state: FilterState, from: FilterState, key: FilterKey): FilterState {
  return { ...state, ...Object.fromEntries(FIELDS[key].map((f) => [f, from[f]])) }
}

/** The lines whose values differ. */
export function changedKeys(a: FilterState, b: FilterState): FilterKey[] {
  return KEYS.filter((k) => FIELDS[k].some((f) => !same(a[f], b[f])))
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const day = (iso: string) => {
  const [y, m, d] = iso.split('-').map(Number)
  return `${MONTHS[m - 1]} ${d}, ${y}`
}

export function datesText(start: string, end: string): string {
  return start.endsWith('-01-01') && end === `${start.slice(0, 4)}-12-31`
    ? start.slice(0, 4)
    : `${day(start)} to ${day(end)}`
}

const join = (xs: string[]) =>
  xs.length < 2 ? (xs[0] ?? '') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`

export function areaName(options: FilterOptions, area: Area): string {
  return options.areas[area.kind]?.find((a) => a.id === area.id)?.name ?? area.id
}

/** What one line says: "Brooklyn", "2024", "Any". */
export function valueText(state: FilterState, key: FilterKey, options: FilterOptions): string {
  const word = (group: string, v: string | null) => (v === null ? 'Any' : (options.words[group]?.[v] ?? v))
  const areas = (xs: Area[]) => join(xs.map((a) => areaName(options, a)))
  switch (key) {
    case 'areas':
      return state.areas.length
        ? areas(state.areas) + (state.together ? ' (one total)' : '')
        : 'All of New York City'
    case 'left_out':
      return state.left_out.length ? areas(state.left_out) : 'Nothing'
    case 'crimes':
      return state.crimes.length ? join(state.crimes) : 'All'
    case 'completed':
      return state.completed === null ? 'Both' : state.completed ? 'Completed only' : 'Attempted only'
    case 'subway':
      return state.subway ? 'Only in the subway' : 'Anywhere'
    case 'dates':
      return datesText(state.start, state.end)
    case 'split':
      return state.split.length ? join(state.split.map((s) => word('split', s))) : 'Nothing'
    case 'compare_year':
      return state.compare_year === null ? 'Nothing' : `The same dates in ${state.compare_year}`
    case 'order':
      return [state.order && word('order', state.order), state.rows && `${state.rows} rows`]
        .filter(Boolean)
        .join(', ') || 'As listed'
    default:
      return word(key, state[key])
  }
}

/** The change in words, shown as the visitor's side of the conversation. */
export function changeText(before: FilterState | null, after: FilterState, options: FilterOptions): string {
  const keys = before ? changedKeys(before, after) : KEYS.filter((k) => isSet(after, k))
  if (before && !keys.length) return 'Same filters again'
  const lines = keys.map((k) =>
    before
      ? `${LABEL[k]}: ${valueText(before, k, options)} → ${valueText(after, k, options)}`
      : `${LABEL[k]}: ${valueText(after, k, options)}`,
  )
  return `${before ? 'Changed filters' : 'Chosen filters'}\n${lines.join('\n')}`
}

/** A whole year of the data: the current one ends where the data ends. */
export function yearDates(year: number, options: FilterOptions): { start: string; end: string } {
  const end = `${year}-12-31`
  return { start: `${year}-01-01`, end: end > options.data_through ? options.data_through : end }
}

/** The year, when the dates are all of it that the data has. */
export function wholeYear(state: FilterState, options: FilterOptions): number | null {
  const y = Number(state.start.slice(0, 4))
  const all = yearDates(y, options)
  return all.start === state.start && all.end === state.end ? y : null
}

/** Years the period can be set beside: any earlier one for a whole year, else the year before. */
export function compareYears(state: FilterState, options: FilterOptions): number[] {
  const y = Number(state.start.slice(0, 4))
  const first = Number(options.data_from.slice(0, 4))
  if (y !== Number(state.end.slice(0, 4)) || y <= first) return []
  if (wholeYear(state, options) === null) return [y - 1]
  return Array.from({ length: y - first }, (_, i) => y - 1 - i)
}

let cached: Promise<FilterOptions> | null = null

/** The lists, read once per page. A failed read is tried again the next time. */
export function loadOptions(): Promise<FilterOptions> {
  cached ??= fetch(`${RAG_API}/filters/options`)
    .then((r) => {
      if (!r.ok) throw new ChatHttpError(`${r.status}`, r.status)
      return r.json() as Promise<FilterOptions>
    })
    .catch((e: unknown) => {
      cached = null
      throw e
    })
  return cached
}

export async function checkFilters(filters: FilterState, signal?: AbortSignal): Promise<FilterCheck> {
  const res = await fetch(`${RAG_API}/filters/check`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filters }),
    signal,
  })
  if (!res.ok) throw new ChatHttpError(`${res.status}`, res.status)
  return (await res.json()) as FilterCheck
}
