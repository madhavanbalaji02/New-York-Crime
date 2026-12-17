import type { ResolvedInfo } from './types'

const TYPE_LABEL: Record<string, string> = {
  neighborhood: 'neighborhood',
  precinct: 'precinct',
  council_district: 'council district',
  borough: 'borough',
}

// One line saying how the question was read: renamed places and the exact period.
export function resolvedText(r: ResolvedInfo): string {
  const parts: string[] = []
  for (const p of r.places ?? []) {
    const kind = TYPE_LABEL[p.type] ?? p.type
    if (p.mentioned && p.mentioned.toLowerCase() !== p.name.toLowerCase()) {
      parts.push(`“${p.mentioned}” → ${p.name} (${kind})`)
    }
  }
  if (r.note) parts.push(r.note)
  else if (r.period) parts.push(`period ${r.period}`)
  return parts.join(' · ')
}
