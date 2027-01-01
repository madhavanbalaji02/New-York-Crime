import type { QueryInfo, TableData } from '../../chat/types'

// Plain views of what the assistant ran and got back, shared by the inline "Data & query"
// disclosure and the side panel.

const LANGUAGE_LABEL: Record<QueryInfo['language'], string> = {
  cypher: 'Cypher (crime graph, last five years)',
  sql: 'SQL (full history since 2006)',
  forecast: 'Forecast lookup',
}

const FIGURE = /complaints|arrests|people|incidents|count|change|pct|percent|per_|week|value|forecast/

// An empty figure is said in words: it is not zero.
function cell(v: unknown, column: string): string {
  if (v === null || v === undefined) return /pct|percent/.test(column) ? 'not defined' : FIGURE.test(column) ? 'no figure' : ''
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString() : v.toLocaleString(undefined, { maximumFractionDigits: 2 })
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

export function ResultTable({ table, maxRows = 200 }: { table: TableData; maxRows?: number }) {
  const rows = table.rows.slice(0, maxRows)
  const hidden = table.rows.length - rows.length
  return (
    <>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {table.columns.map((c) => (
                <th key={c}>{c.replace(/_/g, ' ')}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {table.columns.map((c) => (
                  <td key={c} className={typeof r[c] === 'number' ? 'num' : undefined}>
                    {cell(r[c], c)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(hidden > 0 || table.truncated) && (
        <p className="card-note">
          Showing {rows.length.toLocaleString()} rows
          {table.truncated ? ' (the result was capped)' : ` of ${table.rows.length.toLocaleString()}`}.
        </p>
      )}
    </>
  )
}

export function QueryView({ query }: { query: QueryInfo }) {
  return (
    <div className="query-view">
      <p className="query-label">{LANGUAGE_LABEL[query.language] ?? query.language}</p>
      <pre>
        <code>{query.text}</code>
      </pre>
    </div>
  )
}
