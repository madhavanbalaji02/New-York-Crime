import type { Feature, Geometry } from 'geojson'
import type { LatLngBoundsExpression, Layer } from 'leaflet'
import { geoJSON } from 'leaflet'
import { useEffect, useMemo, useState } from 'react'
import { GeoJSON, MapContainer, TileLayer } from 'react-leaflet'
import type { AreaCollection, AreaProperties, Granularity } from '../../api'
import { endpoints, GRANULARITIES } from '../../api'
import type { MapCandidate } from '../../chat/mapDetect'
import { matchAreas } from '../../chat/mapDetect'
import type { TableData } from '../../chat/types'
import { colorScale } from '../../colorScale'

const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'

// Boundaries are the same for every answer: fetch each area type once per page load.
const boundaries = new Map<Granularity, Promise<AreaCollection>>()
function loadBoundaries(granularity: Granularity): Promise<AreaCollection> {
  let p = boundaries.get(granularity)
  if (!p) {
    p = fetch(endpoints.map(granularity, null)).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      return r.json() as Promise<AreaCollection>
    })
    p.catch(() => boundaries.delete(granularity))
    boundaries.set(granularity, p)
  }
  return p
}

const label = (column: string) => column.replace(/_/g, ' ')
const formatValue = (v: number) =>
  Number.isInteger(v)
    ? v.toLocaleString()
    : v.toLocaleString(undefined, { maximumFractionDigits: 1 })

// The answer's own numbers on a map: areas in the result shaded light to dark red by value
// (ranked, like the main map), every other area outlined only.
export function ChatMap({ table, candidate }: { table: TableData; candidate: MapCandidate }) {
  const [geo, setGeo] = useState<AreaCollection | null>(null)
  useEffect(() => {
    let live = true
    loadBoundaries(candidate.granularity).then(
      (g) => live && setGeo(g),
      () => undefined, // no map is better than an error box under a good answer
    )
    return () => {
      live = false
    }
  }, [candidate.granularity])

  const matched = useMemo(
    () => (geo ? matchAreas(table, candidate, geo) : null),
    [geo, table, candidate],
  )
  if (!geo || !matched) return null

  const values = new Map(matched.map((m) => [m.id, m.value]))
  // Frame the areas in the answer, with room around them, not the whole region.
  const bounds: LatLngBoundsExpression = geoJSON({
    type: 'FeatureCollection',
    features: geo.features.filter((f) => values.has(f.properties.geography_id)),
  } as AreaCollection)
    .getBounds()
    .pad(0.15)
  const colorFor = colorScale(matched.map((m) => m.value))
  const measure = label(candidate.valueColumn)

  const style = (f?: Feature<Geometry, AreaProperties>) => {
    const v = f && values.get(f.properties.geography_id)
    return v === undefined
      ? { className: 'area area-muted', fillOpacity: 0 }
      : { className: 'area', fillColor: colorFor(v), fillOpacity: 0.85 }
  }
  const onEachFeature = (f: Feature<Geometry, AreaProperties>, layer: Layer) => {
    const v = values.get(f.properties.geography_id)
    if (v === undefined) return
    const root = document.createElement('div')
    const title = document.createElement('div')
    title.className = 'map-tooltip-title'
    title.textContent = f.properties.name ?? f.properties.geography_id
    const row = document.createElement('div')
    row.className = 'map-tooltip-row'
    const l = document.createElement('span')
    l.textContent = measure
    const val = document.createElement('span')
    val.className = 'map-tooltip-value'
    val.textContent = formatValue(v)
    row.append(l, val)
    root.append(title, row)
    layer.bindTooltip(root, { sticky: true, className: 'map-tooltip' })
  }

  return (
    <div className="chart-card">
      <div className="chart-card-head">
        <span>
          {measure} by {GRANULARITIES[candidate.granularity].singular.toLowerCase()}
        </span>
        <span className="card-note">
          {matched.length} of {new Set(geo.features.map((f) => f.properties.geography_id)).size}{' '}
          shown · darker = higher
        </span>
      </div>
      <MapContainer bounds={bounds} zoomSnap={0.25} scrollWheelZoom={false} className="chat-map">
        <TileLayer url={TILE_URL} attribution={ATTRIBUTION} className="basemap" />
        <GeoJSON data={geo} style={style} onEachFeature={onEachFeature} />
      </MapContainer>
    </div>
  )
}
