import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import {
  LABEL,
  KEYS,
  changedKeys,
  checkFilters,
  compareYears,
  isSet,
  loadOptions,
  removable,
  removed,
  restored,
  valueText,
  whyNot,
  wholeYear,
  yearDates,
  areaName,
  type Area,
  type AreaKind,
  type FilterCheck,
  type FilterKey,
  type FilterOptions,
  type Filters,
  type FilterState,
} from '../../chat/filters'

// The filters of an answer, and a form to change them. The line of filters is always the answer's
// own query. Edits are a draft that is marked as such until "Update answer" has brought a new
// answer: nothing on the page shows an edited filter as if it were behind a figure.

const CHECK_DELAY_MS = 200

const HEADING: Record<Filters['basis'], string> = {
  answer: 'Filters behind this answer',
  previous: 'Or change the filters of your last answer',
  start: 'Or choose filters',
}
const EXPLAIN: Record<Filters['basis'], string | null> = {
  answer: null,
  previous: 'They do not include the part of your message I could not apply.',
  start: 'They start with all reported crime in the latest full year.',
}

interface Props {
  filters: Filters
  busy: boolean
  startOpen?: boolean
  onApply: (before: FilterState | null, after: FilterState, options: FilterOptions) => Promise<boolean>
}

export function FilterBar({ filters, busy, startOpen = false, onApply }: Props) {
  const { basis, state } = filters
  const id = useId()
  const [options, setOptions] = useState<FilterOptions | null>(null)
  const [failed, setFailed] = useState(false)
  const [draft, setDraft] = useState<FilterState>(state)
  const [open, setOpen] = useState(startOpen)
  const [check, setCheck] = useState<FilterCheck | null>(null)
  const [unchecked, setUnchecked] = useState(false)
  const [sending, setSending] = useState(false)
  const form = useRef<HTMLFormElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const focusKey = useRef<FilterKey | null>(null)

  useEffect(() => {
    let on = true
    loadOptions().then(
      (o) => on && setOptions(o),
      () => on && setFailed(true),
    )
    return () => {
      on = false
    }
  }, [])

  // Which values go with the rest: asked while the form is open, after each edit.
  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      checkFilters(draft, controller.signal).then(
        (c) => {
          setCheck(c)
          setUnchecked(false)
        },
        () => {
          // Without this answer nothing is marked; the server checks again before it runs anything.
          if (controller.signal.aborted) return
          setCheck(null)
          setUnchecked(true)
        },
      )
    }, CHECK_DELAY_MS)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [open, draft])

  // A filter chosen in the line opens the form at that filter.
  useEffect(() => {
    if (!open || !focusKey.current) return
    form.current?.querySelector<HTMLElement>(`[data-filter="${focusKey.current}"] :is(select, input, button)`)?.focus()
    focusKey.current = null
  }, [open, options])

  if (failed) return <p className="ask-filter-note">The filters can't be loaded right now.</p>
  if (!options) return null

  const edits = changedKeys(state, draft)
  const edit = (change: Partial<FilterState>) => {
    setCheck((c) => c && { ...c, problem: null })
    setDraft((d) => ({ ...d, ...change }))
  }
  const openAt = (key: FilterKey) => {
    focusKey.current = key
    setOpen(true)
    if (open) {
      form.current?.querySelector<HTMLElement>(`[data-filter="${key}"] :is(select, input, button)`)?.focus()
      focusKey.current = null
    }
  }
  const close = () => {
    setDraft(state)
    setOpen(false)
    toggle.current?.focus()
  }
  const submit = async () => {
    setSending(true)
    const ok = await onApply(basis === 'start' ? null : state, draft, options)
    setSending(false)
    if (ok) {
      // The new answer has its own filters. This one keeps those it was made with.
      setDraft(state)
      setOpen(false)
    }
  }
  const needsEdit = basis === 'answer' && edits.length === 0
  const shown = KEYS.filter((k) => isSet(state, k))
  const Heading = basis === 'start' && startOpen ? 'h2' : 'h3' // right under the page's own title

  return (
    <section className="ask-filters" aria-labelledby={`${id}-h`} aria-live="off">
      <div className="ask-filters-head">
        <Heading id={`${id}-h`}>{HEADING[basis]}</Heading>
        <button
          ref={toggle}
          type="button"
          className="link-btn"
          aria-expanded={open}
          aria-controls={`${id}-form`}
          onClick={() => (open ? close() : setOpen(true))}
        >
          {open ? 'Close' : basis === 'answer' ? 'Change filters' : 'Use filters'}
        </button>
      </div>
      {EXPLAIN[basis] && (
        <p className="ask-filter-note">
          {basis === 'start' && !startOpen && 'They do not include your message. '}
          {EXPLAIN[basis]}
        </p>
      )}
      <ul className="ask-filter-line" aria-labelledby={`${id}-h`}>
        {shown.map((k) => (
          <li key={k} className="ask-filter-chip">
            <button type="button" onClick={() => openAt(k)} aria-label={`Change ${LABEL[k]}: ${valueText(state, k, options)}`}>
              <span className="ask-filter-chip-name">{LABEL[k]}</span> {valueText(state, k, options)}
            </button>
            {removable(k) && (
              <button
                type="button"
                className="ask-filter-x"
                aria-label={`Remove ${LABEL[k]}: ${valueText(state, k, options)}`}
                onClick={() => {
                  setDraft((d) => removed(d, k))
                  openAt(k)
                }}
              >
                ×
              </button>
            )}
          </li>
        ))}
      </ul>

      {open && (
        <form
          ref={form}
          id={`${id}-form`}
          className="ask-filter-form"
          aria-label="Change the filters"
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              e.stopPropagation()
              close()
            }
          }}
          onSubmit={(e) => {
            e.preventDefault()
            if (!busy && !sending && !needsEdit && !check?.problem) void submit()
          }}
        >
          <Fields state={draft} saved={state} options={options} check={check} onEdit={edit} id={id} undo={(k) => setDraft((d) => restored(d, state, k))} />
          {unchecked && (
            <p className="ask-filter-note" role="status">
              I can't check right now which filters go together. They are checked again before anything is looked up.
            </p>
          )}
          <div className="ask-filter-actions">
            <p role="status" className={edits.length ? 'ask-filter-status is-edited' : 'ask-filter-status'}>
              {check?.problem
                ? `These filters can't be used together. ${check.problem}`
                : edits.length === 0
                  ? basis === 'answer'
                    ? 'No changes yet.'
                    : 'Nothing has been looked up yet.'
                  : basis === 'answer'
                    ? `Not applied yet: ${edits.map((k) => LABEL[k].toLowerCase()).join(', ')}. The answer above still uses the old filters.`
                    : 'Not applied yet. No answer uses these filters.'}
            </p>
            <button type="submit" className="send-btn" disabled={busy || sending || needsEdit || !!check?.problem}>
              {sending ? 'Updating…' : basis === 'answer' ? 'Update answer' : 'Get answer'}
            </button>
            <button type="button" className="chip" disabled={edits.length === 0 || sending} onClick={() => setDraft(state)}>
              Undo changes
            </button>
            <button type="button" className="chip" disabled={sending} onClick={() => setDraft(options.start)}>
              Reset all
            </button>
          </div>
        </form>
      )}
    </section>
  )
}

interface FieldsProps {
  id: string
  state: FilterState
  saved: FilterState
  options: FilterOptions
  check: FilterCheck | null
  onEdit: (change: Partial<FilterState>) => void
  undo: (key: FilterKey) => void
}

function Fields({ id, state, saved, options, check, onEdit, undo }: FieldsProps) {
  const edited = new Set(changedKeys(saved, state))
  const off = (field: string) => check?.unavailable[field] ?? {}
  const row = (key: FilterKey, control: (inputId: string, noteId: string | undefined) => ReactNode, note?: string | null) => (
    <div className={edited.has(key) ? 'ask-filter-row is-edited' : 'ask-filter-row'} data-filter={key}>
      <label htmlFor={`${id}-${key}`}>{LABEL[key]}</label>
      {control(`${id}-${key}`, note ? `${id}-${key}-note` : undefined)}
      {edited.has(key) && (
        <span className="ask-filter-edited">
          Was: {valueText(saved, key, options)}{' '}
          <button type="button" className="link-btn" onClick={() => undo(key)} aria-label={`Undo the change to ${LABEL[key]}`}>
            Undo
          </button>
        </span>
      )}
      {note && (
        <span id={`${id}-${key}-note`} className="ask-filter-note">
          {note}
        </span>
      )}
    </div>
  )
  // A plain list of values. One that cannot go with the other filters cannot be chosen; when none
  // can, the reason is under the box.
  const choice = (key: 'records' | 'measure' | 'severity' | 'sex' | 'age', none?: string) => {
    const words = options.words[key]
    const no = off(key)
    const all = Object.keys(words)
    const blocked = all.every((v) => no[v]) ? no[all[0]] : null
    return row(
      key,
      (inputId, noteId) => (
        <select
          id={inputId}
          aria-describedby={noteId}
          value={state[key] ?? ''}
          disabled={!!blocked && state[key] === null}
          onChange={(e) => onEdit({ [key]: e.target.value || null })}
        >
          {none && <option value="">{none}</option>}
          {all.map((v) => (
            <option key={v} value={v} disabled={!!no[v] && v !== state[key]}>
              {words[v]}
            </option>
          ))}
        </select>
      ),
      whyNot(no, words, [state[key]]),
    )
  }
  const year = wholeYear(state, options)
  const firstYear = Number(options.data_from.slice(0, 4))
  const lastYear = Number(options.data_through.slice(0, 4))
  const years = Array.from({ length: lastYear - firstYear + 1 }, (_, i) => lastYear - i)
  const compare = compareYears(state, options)
  const split = options.words.split
  const first = whyNot(off('split'), split, state.split)
  const second = state.split.length ? whyNot(off('split2'), split, state.split) : null
  const splitNote = [first, second && second !== first ? `As a second breakdown: ${second}` : null].filter(Boolean).join(' ') || null
  const only = (field: string, v: string) => off(field)[v]

  return (
    <div className="ask-filter-groups">
      <fieldset>
        <legend>What</legend>
        {choice('records')}
        {choice('measure')}
        {row(
          'crimes',
          (inputId, noteId) => (
            <Picker
              id={inputId}
              noteId={noteId}
              empty="All crime types"
              add="Add a crime type"
              chosen={state.crimes.map((c) => ({ value: c, text: c }))}
              disabled={!!only('crimes', 'any') && !state.crimes.length}
              groups={[
                { label: 'Groups', items: options.crimes.categories.map((c) => ({ value: c, text: c })) },
                { label: 'Types', items: options.crimes.types.map((c) => ({ value: c, text: c })) },
              ]}
              onChange={(crimes) => onEdit({ crimes })}
            />
          ),
          state.crimes.length ? null : only('crimes', 'any'),
        )}
        {choice('severity', 'Any')}
        {row(
          'completed',
          (inputId, noteId) => (
            <select
              id={inputId}
              aria-describedby={noteId}
              value={state.completed === null ? '' : String(state.completed)}
              disabled={!!only('completed', 'true') && state.completed === null}
              onChange={(e) => onEdit({ completed: e.target.value === '' ? null : e.target.value === 'true' })}
            >
              <option value="">Both</option>
              <option value="true">Completed only</option>
              <option value="false">Attempted only</option>
            </select>
          ),
          state.completed === null ? only('completed', 'true') : null,
        )}
      </fieldset>

      <fieldset>
        <legend>Where</legend>
        {row('areas', (inputId, noteId) => (
          <>
            <AreaPicker
              id={inputId}
              noteId={noteId}
              empty="All of New York City"
              options={options}
              chosen={state.areas}
              blocked={off('areas')}
              onChange={(areas) => onEdit({ areas, together: state.together && areas.length > 1 })}
            />
            {state.areas.length > 1 && (
              <label className="ask-filter-tick">
                <input type="checkbox" checked={state.together} onChange={(e) => onEdit({ together: e.target.checked })} />
                One total for all of them
              </label>
            )}
          </>
        ))}
        {row('left_out', (inputId, noteId) => (
          <AreaPicker
            id={inputId}
            noteId={noteId}
            empty="Nothing left out"
            options={options}
            chosen={state.left_out}
            blocked={off('left_out')}
            onChange={(left_out) => onEdit({ left_out })}
          />
        ))}
        {row(
          'subway',
          (inputId, noteId) => (
            <select
              id={inputId}
              aria-describedby={noteId}
              value={state.subway ? 'true' : ''}
              disabled={!!only('subway', 'true') && !state.subway}
              onChange={(e) => onEdit({ subway: e.target.value === 'true' })}
            >
              <option value="">Anywhere</option>
              <option value="true">Only in the subway</option>
            </select>
          ),
          state.subway ? null : only('subway', 'true'),
        )}
      </fieldset>

      <fieldset>
        <legend>When</legend>
        {row('dates', (inputId) => (
          <div className="ask-filter-dates">
            <select id={inputId} value={year ?? ''} onChange={(e) => e.target.value && onEdit(yearDates(Number(e.target.value), options))}>
              <option value="">Exact dates</option>
              {years.map((y) => (
                <option key={y} value={y}>
                  {y === lastYear ? `${y} so far` : y}
                </option>
              ))}
            </select>
            {(['start', 'end'] as const).map((f) => (
              <label key={f}>
                {f === 'start' ? 'From' : 'To'}
                <input
                  type="date"
                  required
                  min={options.data_from}
                  max={options.data_through}
                  value={state[f]}
                  onChange={(e) => e.target.value && onEdit({ [f]: e.target.value })}
                />
              </label>
            ))}
          </div>
        ))}
        {row(
          'compare_year',
          (inputId, noteId) => (
            <select
              id={inputId}
              aria-describedby={noteId}
              value={state.compare_year ?? ''}
              disabled={state.compare_year === null && (!compare.length || !!only('compare_year', 'any'))}
              onChange={(e) => onEdit({ compare_year: e.target.value ? Number(e.target.value) : null })}
            >
              <option value="">Nothing</option>
              {[...new Set([...(state.compare_year ? [state.compare_year] : []), ...compare])].map((y) => (
                <option key={y} value={y}>
                  The same dates in {y}
                </option>
              ))}
            </select>
          ),
          state.compare_year !== null ? null : compare.length ? only('compare_year', 'any') : 'Needs dates inside one year, after 2006.',
        )}
      </fieldset>

      <fieldset>
        <legend>Who</legend>
        {choice('sex', 'Any')}
        {choice('age', 'Any')}
      </fieldset>

      <fieldset>
        <legend>How it is shown</legend>
        {row('split', (inputId, noteId) => (
          <div className={state.split.length ? 'ask-filter-pair' : undefined}>
            <select
              id={inputId}
              aria-describedby={noteId}
              value={state.split[0] ?? ''}
              onChange={(e) =>
                onEdit(
                  e.target.value
                    ? { split: [e.target.value, ...state.split.slice(1)] }
                    : { split: [], order: null, rows: null },
                )
              }
            >
              <option value="">Nothing: one figure</option>
              {Object.keys(split).map((v) => (
                <option key={v} value={v} disabled={v !== state.split[0] && (!!only('split', v) || v === state.split[1])}>
                  {split[v]}
                </option>
              ))}
            </select>
            {state.split.length > 0 && (
              <select
                aria-label="Then split by"
                aria-describedby={noteId}
                value={state.split[1] ?? ''}
                onChange={(e) => onEdit({ split: [state.split[0], ...(e.target.value ? [e.target.value] : [])] })}
              >
                <option value="">and nothing else</option>
                {Object.keys(split).map((v) => (
                  <option key={v} value={v} disabled={v !== state.split[1] && (!!only('split2', v) || v === state.split[0])}>
                    and {split[v].toLowerCase()}
                  </option>
                ))}
              </select>
            )}
          </div>
        ), splitNote)}
        {row(
          'order',
          (inputId, noteId) => (
            <div className="ask-filter-pair">
              <select
                id={inputId}
                aria-describedby={noteId}
                value={state.order ?? ''}
                disabled={!state.split.length}
                onChange={(e) => onEdit({ order: e.target.value || null })}
              >
                <option value="">As listed</option>
                {Object.entries(options.words.order).map(([v, t]) => (
                  <option key={v} value={v}>
                    {t}
                  </option>
                ))}
              </select>
              <select
                aria-label="Number of rows"
                value={state.rows ?? ''}
                disabled={!state.split.length}
                onChange={(e) => onEdit({ rows: e.target.value ? Number(e.target.value) : null })}
              >
                <option value="">All rows</option>
                {[...new Set([1, 3, 5, 10, 20, options.max_rows, ...(state.rows ? [state.rows] : [])])]
                  .sort((a, b) => a - b)
                  .map((n) => (
                    <option key={n} value={n}>
                      {n === 1 ? 'The first row' : `The first ${n} rows`}
                    </option>
                  ))}
              </select>
            </div>
          ),
          state.split.length ? null : 'Needs something to split by.',
        )}
      </fieldset>
    </div>
  )
}

interface Item {
  value: string
  text: string
}

// Several values: the chosen ones as a list that can be taken out one by one, and a box that adds.
function Picker({
  id,
  noteId,
  empty,
  add,
  chosen,
  groups,
  disabled = false,
  full = false,
  onChange,
}: {
  id: string
  noteId?: string
  empty: string
  add: string
  chosen: Item[]
  groups: { label: string; items: Item[] }[]
  disabled?: boolean
  full?: boolean
  onChange: (values: string[]) => void
}) {
  const box = useRef<HTMLSelectElement>(null)
  const values = chosen.map((c) => c.value)
  return (
    <div className="ask-filter-picker">
      <Chosen
        items={chosen}
        empty={empty}
        onRemove={(v) => {
          onChange(values.filter((x) => x !== v))
          box.current?.focus()
        }}
      />
      <select ref={box} id={id} aria-describedby={noteId} value="" disabled={disabled || full} onChange={(e) => e.target.value && onChange([...values, e.target.value])}>
        <option value="">{add}</option>
        {groups.map((g) => (
          <optgroup key={g.label} label={g.label}>
            {g.items.map((i) => (
              <option key={i.value} value={i.value} disabled={values.includes(i.value)}>
                {i.text}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </div>
  )
}

function Chosen({ items, empty, onRemove }: { items: Item[]; empty: string; onRemove: (value: string) => void }) {
  if (!items.length) return <span className="ask-filter-empty">{empty}</span>
  return (
    <ul className="ask-filter-line">
      {items.map((i) => (
        <li key={i.value} className="ask-filter-chip">
          <span>{i.text}</span>
          <button type="button" className="ask-filter-x" aria-label={`Remove ${i.text}`} onClick={() => onRemove(i.value)}>
            ×
          </button>
        </li>
      ))}
    </ul>
  )
}

function AreaPicker({
  id,
  noteId,
  empty,
  options,
  chosen,
  blocked,
  onChange,
}: {
  id: string
  noteId?: string
  empty: string
  options: FilterOptions
  chosen: Area[]
  blocked: Record<string, string>
  onChange: (areas: Area[]) => void
}) {
  const kinds = Object.keys(options.words.kind) as AreaKind[]
  const [kind, setKind] = useState<AreaKind>(chosen[0]?.kind ?? 'borough')
  const box = useRef<HTMLSelectElement>(null)
  const areas = options.areas[kind]
  const boroughs = kind === 'borough' ? ['Boroughs'] : [...new Set(areas.map((a) => a.borough))]
  const taken = new Set(chosen.filter((a) => a.kind === kind).map((a) => a.id))
  const full = chosen.length >= options.max_areas
  return (
    <div className="ask-filter-picker">
      <Chosen
        items={chosen.map((a) => ({ value: `${a.kind}:${a.id}`, text: areaName(options, a) }))}
        empty={empty}
        onRemove={(v) => {
          onChange(chosen.filter((a) => `${a.kind}:${a.id}` !== v))
          box.current?.focus()
        }}
      />
      <div className="ask-filter-pair">
        <select id={id} aria-describedby={noteId} value={kind} onChange={(e) => setKind(e.target.value as AreaKind)}>
          {kinds.map((k) => (
            <option key={k} value={k} disabled={!!blocked[k]}>
              {options.words.kind[k]}
            </option>
          ))}
        </select>
        <select
          ref={box}
          aria-label={`Add a ${options.words.kind[kind].toLowerCase()}`}
          value=""
          disabled={full || !!blocked[kind]}
          onChange={(e) => e.target.value && onChange([...chosen, { kind, id: e.target.value }])}
        >
          <option value="">{full ? `At most ${options.max_areas}` : 'Add…'}</option>
          {boroughs.map((b) => (
            <optgroup key={b} label={b}>
              {areas
                .filter((a) => kind === 'borough' || a.borough === b)
                .map((a) => (
                  <option key={a.id} value={a.id} disabled={taken.has(a.id)}>
                    {a.name}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
      </div>
      {whyNot(blocked, options.words.kind) && <span className="ask-filter-note">{whyNot(blocked, options.words.kind)}</span>}
      {full && <span className="ask-filter-note">At most {options.max_areas} places. Remove one to add another.</span>}
    </div>
  )
}
