import type { Feature, Geometry } from 'geojson'
import type { Layer, Path } from 'leaflet'
import { useMemo } from 'react'
import { GeoJSON, MapContainer, TileLayer } from 'react-leaflet'
import type {
  AreaCollection,
  AreaProperties,
  Granularity,
  StudioItem,
  StudioSnapshot,
} from '../api'
import { GRANULARITIES } from '../api'
import { colorScale } from '../colorScale'
import { broadCrimeLabel, formatCount, formatLongDate, formatPredicted } from '../format'
import { StatusMessage } from './StatusMessage'

export interface SelectedArea {
  id: string
  name: string | null
}

interface Props {
  data?: AreaCollection
  dataUrl?: string
  loading: boolean
  error?: string
  granularity: Granularity
  date: string | null
  selectedId: string | null
  onSelect: (area: SelectedArea | null) => void
  // Per-area totals from the gold_ml pipeline, used for the hover tooltips.
  studioTotals?: StudioSnapshot
}

// Centered between the five boroughs so zoom 10 shows all of them.
const NYC_CENTER: [number, number] = [40.705, -73.95]
// Standard OSM tiles need no API key; index.css grays them out (.basemap) so
// the choropleth colors stay the loudest thing on the map.
const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'

// Built with textContent (never innerHTML) since area names come from the API.
function row(label: string, value: string): HTMLElement {
  const el = document.createElement('div')
  el.className = 'map-tooltip-row'
  const l = document.createElement('span')
  l.textContent = label
  const v = document.createElement('span')
  v.className = 'map-tooltip-value'
  v.textContent = value
  el.append(l, v)
  return el
}

function tooltipContent(
  name: string,
  borough: string | null,
  value: string,
  note: string,
  studio?: StudioItem,
): HTMLElement {
  const root = document.createElement('div')

  const title = document.createElement('div')
  title.className = 'map-tooltip-title'
  title.textContent = name
  root.append(title)
  if (borough) root.append(row('Borough', borough))

  if (studio?.safety_score !== null && studio?.safety_score !== undefined) {
    root.append(row('Safety', String(Math.round(studio.safety_score))))
  }

  if (studio?.predicted_count !== null && studio?.predicted_count !== undefined) {
    const range =
      studio.predicted_count_low !== null && studio.predicted_count_high !== null
        ? ` (${formatCount(studio.predicted_count_low)}–${formatCount(studio.predicted_count_high)})`
        : ''
    root.append(row('Predicted', `${formatCount(studio.predicted_count)}${range}`))
  } else {
    // No gold_ml forecast for this area — fall back to the map's own number.
    root.append(row(note === 'predicted crimes' ? 'Predicted' : 'Crimes', value))
  }

  const topCrimes = [studio?.top_crime_1, studio?.top_crime_2, studio?.top_crime_3]
    .filter((c): c is string => Boolean(c))
    .map(broadCrimeLabel)
  if (topCrimes.length) {
    const heading = document.createElement('div')
    heading.className = 'map-tooltip-heading'
    heading.textContent = 'Top crimes'
    root.append(heading)
    const list = document.createElement('ul')
    list.className = 'map-tooltip-list'
    for (const crime of topCrimes) {
      const li = document.createElement('li')
      li.textContent = crime
      list.append(li)
    }
    root.append(list)
  }

  return root
}

// Fed by GET /api/map/{granularity}?date=… — predicted counts when a forecast
// exists for that date, all-time totals otherwise (properties.source says which).
export function CrimeMap({
  data,
  dataUrl,
  loading,
  error,
  granularity,
  date,
  selectedId,
  onSelect,
  studioTotals,
}: Props) {
  const features = useMemo(() => data?.features ?? [], [data])
  const colorFor = useMemo(
    () => colorScale(features.map((f) => f.properties.crime_count)),
    [features],
  )

  // Keyed by area id so a tooltip can look its area up in O(1) on hover.
  const studioByAreaId = useMemo(
    () => new Map((studioTotals?.items ?? []).map((i) => [String(i.area_id), i])),
    [studioTotals],
  )

  const isPrediction = features[0]?.properties.source === 'prediction'
  const format = isPrediction ? formatPredicted : formatCount
  const valueNote = isPrediction ? 'predicted crimes' : 'crimes on record'
  // Prefer the gold_ml pipeline's name (it covers all 3 area types); fall back
  // to the boundary file's, then the bare id.
  const areaName = (p: AreaProperties) =>
    studioByAreaId.get(p.geography_id)?.area_name ??
    p.name ??
    `${GRANULARITIES[granularity].singular} ${p.geography_id}`
  const toggle = (p: AreaProperties) =>
    onSelect(p.geography_id === selectedId ? null : { id: p.geography_id, name: p.name })

  const style = (feature?: Feature<Geometry, AreaProperties>) => {
    if (!feature) return {}
    const p = feature.properties
    return {
      className: `area${p.geography_id === selectedId ? ' is-selected' : ''}`,
      fillColor: colorFor(p.crime_count),
      fillOpacity: 0.85,
    }
  }

  const onEachFeature = (feature: Feature<Geometry, AreaProperties>, layer: Layer) => {
    const p = feature.properties
    layer.bindTooltip(
      tooltipContent(
        areaName(p),
        p.borough,
        format(p.crime_count),
        valueNote,
        studioByAreaId.get(p.geography_id),
      ),
      { sticky: true, className: 'map-tooltip' },
    )
    layer.on({ click: () => toggle(p), mouseover: () => (layer as Path).bringToFront() })
  }

  // One row per area: a few areas (islands, split precincts) span several polygons.
  const tableRows = [
    ...new Map(features.map((f) => [f.properties.geography_id, f.properties])).values(),
  ].sort((a, b) => b.crime_count - a.crime_count)

  return (
    <section className={`card map-card${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>
          {isPrediction && date
            ? `Predicted crimes, ${formatLongDate(date)}`
            : 'All crimes on record'}
        </h2>
        <p className="card-sub">
          {GRANULARITIES[granularity].label}. Click an area to focus the forecast and trend on it.
        </p>
      </div>

      {!data ? (
        <StatusMessage error={error} what="the map" />
      ) : (
        <>
          <MapContainer center={NYC_CENTER} zoom={10} scrollWheelZoom={false} className="map">
            <TileLayer url={TILE_URL} attribution={ATTRIBUTION} className="basemap" />
            {/* GeoJSON only reads `data` on mount, so the key forces a remount when it changes. */}
            <GeoJSON
              // studioTotals is in the key too: tooltips are bound once at
              // mount, so they must be rebuilt when the studio data they
              // display arrives (it resolves after the map's own fetch).
              key={`${dataUrl}|${selectedId}|${studioTotals?.target_date ?? 'no-studio'}`}
              data={data}
              style={style}
              onEachFeature={onEachFeature}
            />
          </MapContainer>

          <details className="table-view">
            <summary>Show as table</summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>{GRANULARITIES[granularity].singular}</th>
                    <th className="num">
                      {isPrediction ? 'Predicted crimes' : 'Crimes on record'}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {tableRows.map((p) => (
                    <tr
                      key={p.geography_id}
                      className={p.geography_id === selectedId ? 'is-selected' : undefined}
                    >
                      <td>
                        <button type="button" className="link-button" onClick={() => toggle(p)}>
                          {areaName(p)}
                        </button>
                      </td>
                      <td className="num">{format(p.crime_count)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </section>
  )
}
