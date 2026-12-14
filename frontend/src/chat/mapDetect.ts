import type { AreaCollection, Granularity } from '../api'
import type { TableData } from './types'

// Decides, in code and from the real rows, whether a chat answer can be drawn as a map: one
// column names an area (precinct, neighborhood or council district, by id or by name) and
// another holds a number per area. The model never asks for a map, so it can't draw a wrong one.

const AREA_COLUMNS: Record<Granularity, string[]> = {
  precinct: ['precinct', 'precinct_id', 'precinct_name', 'addr_pct_cd', 'pct'],
  neighborhood: [
    'neighborhood',
    'neighborhood_name',
    'nta',
    'nta_code',
    'nta_name',
    'ntaname',
    'nta2020',
  ],
  council_district: [
    'council_district',
    'council_district_id',
    'council_district_name',
    'district',
  ],
}
// Numbers that are not a measure of the area.
const NOT_A_MEASURE = /^(year|month|day|hour|weekday|y|lat|lon|latitude|longitude|rank|.*_id)$/i
const MIN_ROWS = 3
const MIN_MATCHED_SHARE = 0.7

export interface MapCandidate {
  granularity: Granularity
  areaColumn: string
  valueColumn: string
}

export interface AreaValue {
  id: string
  value: number
}

export function mapCandidate(table: TableData): MapCandidate | null {
  if (table.rows.length < MIN_ROWS) return null
  for (const [granularity, names] of Object.entries(AREA_COLUMNS) as [Granularity, string[]][]) {
    const areaColumn = table.columns.find((c) => names.includes(c.toLowerCase()))
    if (!areaColumn) continue
    const valueColumn = table.columns.find(
      (c) =>
        c !== areaColumn &&
        !NOT_A_MEASURE.test(c) &&
        table.rows.every((r) => r[c] == null || typeof r[c] === 'number'),
    )
    if (!valueColumn) return null
    return { granularity, areaColumn, valueColumn }
  }
  return null
}

const key = (v: unknown) => String(v).trim().toLowerCase().replace(/\s+/g, ' ')

// Every way a result row might name an area: its id, its name, and for precincts the number
// inside the name ("75th Precinct" -> 75), plus the name with its borough for duplicates.
function areaIndex(geo: AreaCollection, granularity: Granularity): Map<string, string> {
  const index = new Map<string, string>()
  for (const f of geo.features) {
    const p = f.properties
    index.set(key(p.geography_id), p.geography_id)
    if (p.name) {
      index.set(key(p.name), p.geography_id)
      if (p.borough) index.set(`${key(p.name)}|${key(p.borough)}`, p.geography_id)
    }
    if (granularity === 'precinct' && p.name) {
      const n = p.name.match(/^(\d+)/)
      if (n) index.set(String(Number(n[1])), p.geography_id)
    }
  }
  return index
}

// Null when the rows don't map cleanly (too few match, or an area appears twice, as in a
// per-year breakdown).
export function matchAreas(
  table: TableData,
  candidate: MapCandidate,
  geo: AreaCollection,
): AreaValue[] | null {
  const index = areaIndex(geo, candidate.granularity)
  const boroughColumn = table.columns.find((c) => c.toLowerCase() === 'borough')
  const values = new Map<string, number>()
  for (const r of table.rows) {
    const raw = r[candidate.areaColumn]
    const value = r[candidate.valueColumn]
    if (raw == null || typeof value !== 'number') continue
    const byBorough = boroughColumn && `${key(raw)}|${key(r[boroughColumn])}`
    let id = (byBorough && index.get(byBorough)) || index.get(key(raw))
    if (!id && typeof raw === 'number') id = index.get(String(raw))
    if (!id) continue
    if (values.has(id)) return null
    values.set(id, value)
  }
  if (values.size < MIN_ROWS || values.size < MIN_MATCHED_SHARE * table.rows.length) return null
  return [...values].map(([id, value]) => ({ id, value }))
}
