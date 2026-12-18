import { useEffect, useId, useState } from 'react'
import type { PlaceCandidate } from '../api'
import { endpoints } from '../api'

// The privacy note shown under every place search. Lookups go through this site's backend to
// NYC's GeoSearch geocoder; the backend keeps nothing in its database, but like any web server
// its request logs can record the lookup, so the note does not promise more than that.
export const PLACE_PRIVACY_NOTE =
  'Addresses are looked up with NYC GeoSearch. This site does not save them to its database; web server logs may briefly record the request.'

// Debounced suggestions from the city's geocoder, through the backend.
function useSuggestions(text: string): PlaceCandidate[] {
  const [items, setItems] = useState<PlaceCandidate[]>([])
  useEffect(() => {
    if (text.trim().length < 3) {
      setItems([])
      return
    }
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      fetch(endpoints.placeSearch(text.trim()), { signal: controller.signal })
        .then((r) => (r.ok ? r.json() : []))
        .then((rows: PlaceCandidate[]) => setItems(rows))
        .catch(() => undefined)
    }, 250)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [text])
  return items
}

// An address or neighborhood box with suggestions: a labelled combobox whose list the arrow
// keys move through and Enter picks from.
export function PlaceSearch({
  initial = '',
  label,
  large = false,
  onChoose,
}: {
  initial?: string
  label: string
  large?: boolean
  onChoose: (place: PlaceCandidate) => void
}) {
  const id = useId()
  const [text, setText] = useState(initial)
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(-1)
  const suggestions = useSuggestions(open ? text : '')
  const shown = open && suggestions.length > 0

  const choose = (c: PlaceCandidate) => {
    setText(c.label)
    setOpen(false)
    setActive(-1)
    onChoose(c)
  }

  return (
    <div className={`address-search${large ? ' address-search-large' : ''}`}>
      <label htmlFor={`${id}-input`} className="field-label">
        {label}
      </label>
      <input
        id={`${id}-input`}
        type="search"
        role="combobox"
        aria-expanded={shown}
        aria-controls={`${id}-list`}
        aria-autocomplete="list"
        aria-activedescendant={shown && active >= 0 ? `${id}-opt-${active}` : undefined}
        value={text}
        placeholder="e.g. 350 5th Avenue, Manhattan"
        autoComplete="off"
        onChange={(e) => {
          setText(e.target.value)
          setOpen(true)
          setActive(-1)
        }}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown' && shown) {
            e.preventDefault()
            setActive((a) => Math.min(a + 1, suggestions.length - 1))
          } else if (e.key === 'ArrowUp' && shown) {
            e.preventDefault()
            setActive((a) => Math.max(a - 1, 0))
          } else if (e.key === 'Enter' && suggestions.length) {
            e.preventDefault()
            choose(suggestions[active >= 0 ? active : 0])
          } else if (e.key === 'Escape') {
            setOpen(false)
          }
        }}
      />
      <ul
        id={`${id}-list`}
        className="address-suggestions"
        role="listbox"
        aria-label="Suggestions"
        hidden={!shown}
      >
        {suggestions.map((c, i) => (
          <li
            key={`${c.lat},${c.lon},${c.label}`}
            id={`${id}-opt-${i}`}
            role="option"
            aria-selected={i === active}
            className={i === active ? 'is-active' : undefined}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => choose(c)}
          >
            {c.label}
          </li>
        ))}
      </ul>
      <p className="card-note">{PLACE_PRIVACY_NOTE}</p>
    </div>
  )
}
