// Map color ramp: darker red = more crime. Kept in sync with the --seq-1..5
// tokens in index.css (that file's comment points back here).
const RAMP: [number, number, number][] = [
  [254, 226, 226], // #fee2e2
  [252, 165, 165], // #fca5a5
  [239, 68, 68], // #ef4444
  [185, 28, 28], // #b91c1c
  [127, 29, 29], // #7f1d1d
]

function sampleRamp(t: number): string {
  const clamped = Math.min(1, Math.max(0, t))
  const scaled = clamped * (RAMP.length - 1)
  const i = Math.min(RAMP.length - 2, Math.floor(scaled))
  const frac = scaled - i
  const [r1, g1, b1] = RAMP[i]
  const [r2, g2, b2] = RAMP[i + 1]
  const mix = (a: number, b: number) => Math.round(a + (b - a) * frac)
  return `rgb(${mix(r1, r2)}, ${mix(g1, g2)}, ${mix(b1, b2)})`
}

// Builds a continuous value -> color function from a set of values, one
// distinct shade per value rather than a handful of discrete bins. Colors
// are assigned by each value's rank (fraction of values at or below it), not
// its raw magnitude — a straight min/max scale would let one outlier area
// wash out the color difference between every other area, since NYC's
// crime counts are heavily right-skewed (a handful of areas run far higher
// than the rest). Ranking distributes the ramp evenly across the areas
// actually on screen, so adjacent-ranked areas always get visibly different
// shades regardless of skew.
export function colorScale(values: number[]): (value: number) => string {
  const sorted = [...values].sort((a, b) => a - b)
  if (sorted.length <= 1) return () => sampleRamp(0.5)

  return (value: number) => {
    let lo = 0
    let hi = sorted.length
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      if (sorted[mid] < value) lo = mid + 1
      else hi = mid
    }
    // Average the first and last matching index so tied values (common with
    // small integer counts) land on the same shade rather than splitting
    // across a coincidental ordering.
    let last = lo
    while (last < sorted.length && sorted[last] === value) last++
    const rank = (lo + last - 1) / 2
    return sampleRamp(rank / (sorted.length - 1))
  }
}
