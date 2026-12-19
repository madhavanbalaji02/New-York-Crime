import { Segmented } from './Segmented'
import type { Feature, Geometry } from 'geojson'
import type { Layer, Path } from 'leaflet'
import { useMemo, useState } from 'react'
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
import {
  broadCrimeLabel,
  formatCount,
  formatLongDate,
  formatPredicted,
  formatRate,
} from '../format'
import { StatusMessage } from './StatusMessage'
import { cssVar, useTheme } from '../shell/theme'
import { ScrollRegion } from './ScrollRegion'

export type MapMetric = 'count' | 'rate'

// Fill for areas with no meaningful rate (too few residents): a neutral gray,
// distinct from the ramp's palest red, so they read as "no rate" rather than
// "low crime".
const noRateFill = () => cssVar('--no-rate')

const FORECAST_NOTE = 'forecast reported complaints'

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
  // Which measure the map opens on; the visitor can switch.
  defaultMetric?: MapMetric
  // The sentence after the description: what clicking an area does on this page.
  hint?: string
  // Replaces the heading, e.g. when the overview filters to one crime type.
  title?: string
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
  rate: string | null,
  population: number | null,
  studio?: StudioItem,
): HTMLElement {
  const root = document.createElement('div')

  const title = document.createElement('div')
  title.className = 'map-tooltip-title'
  title.textContent = name
  root.append(title)
  if (borough) root.append(row('Borough', borough))
  if (population !== null) root.append(row('Residents', formatCount(population)))

  if (studio?.predicted_count !== null && studio?.predicted_count !== undefined) {
    const range =
      studio.predicted_count_low !== null && studio.predicted_count_high !== null
        ? ` (${formatCount(studio.predicted_count_low)}–${formatCount(studio.predicted_count_high)})`
        : ''
    root.append(row('Forecast', `${formatCount(studio.predicted_count)}${range}`))
  } else {
    // No gold_ml forecast for this area — fall back to the map's own number.
    root.append(row(note === FORECAST_NOTE ? 'Forecast' : 'Complaints', value))
  }
  if (rate !== null) root.append(row('Per 100k residents', rate))

  const topCrimes = [studio?.top_crime_1, studio?.top_crime_2, studio?.top_crime_3]
    .filter((c): c is string => Boolean(c))
    .map(broadCrimeLabel)
  if (topCrimes.length) {
    const heading = document.createElement('div')
    heading.className = 'map-tooltip-heading'
    heading.textContent = 'Most reported categories'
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
  defaultMetric = 'count',
  hint = 'Click an area to focus the forecast and trend on it.',
  title,
}: Props) {
  const { theme } = useTheme()
  const [metric, setMetric] = useState<MapMetric>(defaultMetric)
  const features = useMemo(() => data?.features ?? [], [data])
  const hasRates = features.some((f) => f.properties.rate_per_100k != null)
  const showRate = metric === 'rate' && hasRates
  const valueOf = (p: AreaProperties): number | null => (showRate ? p.rate_per_100k : p.crime_count)
  const colorFor = useMemo(
    () =>
      colorScale(
        features
          .map((f) => (showRate ? f.properties.rate_per_100k : f.properties.crime_count))
          .filter((v): v is number => v != null),
      ),
    [features, showRate],
  )

  // Keyed by area id so a tooltip can look its area up in O(1) on hover.
  const studioByAreaId = useMemo(
    () => new Map((studioTotals?.items ?? []).map((i) => [String(i.area_id), i])),
    [studioTotals],
  )

  const isPrediction = features[0]?.properties.source === 'prediction'
  const format = isPrediction ? formatPredicted : formatCount
  const valueNote = isPrediction ? FORECAST_NOTE : 'complaints on record'
  // Historical rates cover the latest 12 months of data (see map_service.py).
  const ratePeriod =
    features[0]?.properties.rate_period === 'year' ? 'in the last 12 months' : 'that day'
  const rateText = (p: AreaProperties) =>
    p.rate_per_100k == null ? null : `${formatRate(p.rate_per_100k)} ${ratePeriod}`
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
      fillColor: valueOf(p) == null ? noRateFill() : colorFor(valueOf(p) as number),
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
        rateText(p),
        p.population ?? null,
        studioByAreaId.get(p.geography_id),
      ),
      { sticky: true, className: 'map-tooltip' },
    )
    layer.on({
      click: () => toggle(p),
      mouseover: () => (layer as Path).bringToFront(),
    })
  }

  // One row per area: a few areas (islands, split precincts) span several polygons.
  const tableRows = [
    ...new Map(features.map((f) => [f.properties.geography_id, f.properties])).values(),
  ].sort((a, b) => (valueOf(b) ?? -1) - (valueOf(a) ?? -1))

  return (
    <section className={`card map-card${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <div className="card-head-row">
          <h2>
            {title ??
              (isPrediction && date
                ? `Forecast reported complaints, ${formatLongDate(date)}`
                : 'Reported complaints on record')}
          </h2>
          {hasRates && (
            <Segmented
              small
              label="Map shows"
              value={metric}
              onChange={setMetric}
              options={[
                { value: 'count', label: 'Count' },
                { value: 'rate', label: 'Per 100k residents' },
              ]}
            />
          )}
        </div>
        <p className="card-sub">
          {GRANULARITIES[granularity].label}
          {showRate
            ? `, complaints per 100,000 residents ${isPrediction ? 'that day' : 'over the latest 12 months of data'} (2020 Census). Gray areas (parks, airports, cemeteries, Rikers Island) have no meaningful rate`
            : ''}
          . {hint}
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
              key={`${dataUrl}|${selectedId}|${metric}|${studioTotals?.target_date ?? 'no-studio'}|${theme}`}
              data={data}
              style={style}
              onEachFeature={onEachFeature}
            />
          </MapContainer>

          <details className="table-view">
            <summary>Show as table</summary>
            <ScrollRegion className="table-scroll" label="Map data, as a table">
              <table>
                <thead>
                  <tr>
                    <th>{GRANULARITIES[granularity].singular}</th>
                    <th className="num">
                      {isPrediction ? 'Forecast complaints' : 'Complaints on record'}
                    </th>
                    {hasRates && (
                      <th className="num">
                        Per 100k {isPrediction ? 'that day' : 'last 12 months'}
                      </th>
                    )}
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
                      {hasRates && (
                        <td className="num">
                          {p.rate_per_100k == null ? '—' : formatRate(p.rate_per_100k)}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollRegion>
          </details>
        </>
      )}
    </section>
  )
}
