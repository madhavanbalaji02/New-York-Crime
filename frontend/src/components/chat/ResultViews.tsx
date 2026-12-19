import type { QueryInfo, TableData } from '../../chat/types'
import { ScrollRegion } from '../ScrollRegion'
import { useScrollRegion } from '../useScrollRegion'

// Plain views of what the assistant ran and got back, shared by the inline "Data & query"
// disclosure and the side panel.

const LANGUAGE_LABEL: Record<QueryInfo['language'], string> = {
  cypher: 'Cypher (crime graph, last five years)',
  sql: 'SQL (full history since 2006)',
  forecast: 'Forecast lookup',
}

function cell(v: unknown): string {
  if (v === null || v === undefined) return ''
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString() : v.toLocaleString(undefined, { maximumFractionDigits: 2 })
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

export function ResultTable({ table, maxRows = 200 }: { table: TableData; maxRows?: number }) {
  const rows = table.rows.slice(0, maxRows)
  const hidden = table.rows.length - rows.length
  return (
    <>
      <ScrollRegion className="table-scroll" label="Answer data">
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
                    {cell(r[c])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollRegion>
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
  const language = LANGUAGE_LABEL[query.language] ?? query.language
  const region = useScrollRegion<HTMLPreElement>(`${language} query`)
  return (
    <div className="query-view">
      <p className="query-label">{language}</p>
      <pre {...region}>
        <code>{query.text}</code>
      </pre>
    </div>
  )
}
