// The New York skyline behind every page, drawn once as SVG paths when the module
// loads. Three layers: a hazy far skyline, a middle layer with landmarks (Empire State,
// Chrysler, 432 Park, 30 Hudson Yards, One World Trade Center, the Brooklyn Bridge) and
// a near layer of low rooftops with water towers. Original drawings: simple silhouettes,
// not traced from photos. A seeded random generator keeps the city the same on every visit.

export type SkylineLayer = {
  width: number
  height: number
  buildings: string
  // Lit windows in three groups that twinkle out of step; strokes for bridge cables
  windows: [string, string, string]
  cables?: string
}

function rng(seed: number) {
  return () => {
    seed |= 0
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const r1 = (n: number) => Math.round(n * 10) / 10

// A path drawn in local units, moved to x and scaled so its base sits on the ground
function place(d: string, x: number, ground: number, scale = 1) {
  return d.replace(
    /(-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?)/g,
    (_, a, b) => `${r1(x + +a * scale)} ${r1(ground - (400 - +b) * scale)}`,
  )
}

// Landmarks, in a 400-unit-tall box with the ground at y = 400 (absolute points only)
const EMPIRE_STATE =
  'M0 400 L0 190 L8 190 L8 150 L16 150 L16 110 L22 110 L22 85 L27 85 L27 55 L29.5 55 L29.5 18 L30.5 18 L30.5 55 L33 55 L33 85 L38 85 L38 110 L44 110 L44 150 L52 150 L52 190 L60 190 L60 400 Z'
const CHRYSLER =
  'M0 400 L0 175 L6 175 L6 145 L12 145 L12 124 L15 116 L17 116 L19 106 L21 106 L23 94 L24.5 74 L24.5 30 L25.5 30 L25.5 74 L27 94 L29 106 L31 106 L33 116 L35 116 L38 124 L38 145 L44 145 L44 175 L50 175 L50 400 Z'
const PARK_432 = 'M0 400 L0 92 L22 92 L22 400 Z'
const HUDSON_YARDS = 'M0 400 L0 128 L48 100 L52 104 L46 108 L46 400 Z'
const ONE_WTC =
  'M0 400 L0 330 L10 72 L24 72 L24 62 L27.4 62 L27.4 2 L28.6 2 L28.6 62 L32 62 L32 72 L46 72 L56 330 L56 400 Z'
// Arches are drawn counter-clockwise so they cut holes under the nonzero fill rule
const BRIDGE_TOWER =
  'M0 400 L0 214 L4 206 L40 206 L44 214 L44 400 Z M18 332 L18 266 Q12.5 248 7 266 L7 332 Z M37 332 L37 266 Q31.5 248 26 266 L26 332 Z'

type Box = { x: number; w: number; top: number }

function windowsFor(
  b: Box,
  ground: number,
  rand: () => number,
  groups: string[][],
  lit: number,
  size: number,
) {
  const gapX = size * 2.4
  const gapY = size * 3
  for (let y = b.top + size * 2; y < ground - size * 3; y += gapY) {
    for (let x = b.x + size * 1.2; x < b.x + b.w - size * 1.6; x += gapX) {
      if (rand() > lit) continue
      groups[Math.floor(rand() * 3)].push(`M${r1(x)} ${r1(y)}h${size}v${r1(size * 1.4)}h${-size}z`)
    }
  }
}

// A row of plain buildings between x0 and x1, some with setbacks or antennas
function row(
  x0: number,
  x1: number,
  ground: number,
  rand: () => number,
  min: number,
  max: number,
  wMin: number,
  wMax: number,
) {
  const parts: string[] = []
  const boxes: Box[] = []
  let x = x0
  while (x < x1) {
    const w = Math.round(wMin + rand() * (wMax - wMin))
    const h = Math.round(min + rand() ** 1.6 * (max - min))
    const top = ground - h
    let d = `M${x} ${ground}V${top}H${x + w}V${ground}Z`
    const roll = rand()
    if (roll < 0.25 && w > 24) {
      // a setback crown
      const inset = Math.round(w * 0.22)
      const crown = Math.round(h * 0.12)
      d += `M${x + inset} ${top + 1}V${top - crown}H${x + w - inset}V${top + 1}Z`
    } else if (roll < 0.4) {
      // an antenna
      const ax = x + Math.round(w / 2)
      d += `M${ax - 0.6} ${top + 1}V${top - Math.round(h * 0.18)}H${ax + 0.6}V${top + 1}Z`
    }
    parts.push(d)
    boxes.push({ x, w, top })
    x += w + (rand() < 0.2 ? Math.round(rand() * 6) : 0)
  }
  return { d: parts.join(''), boxes }
}

function waterTower(x: number, roof: number) {
  // legs, the barrel and its conical cap
  return (
    `M${x + 1} ${roof}V${roof - 6}h1.3V${roof}Z` +
    `M${x + 7.7} ${roof}V${roof - 6}h1.3V${roof}Z` +
    `M${x} ${roof - 5.5}V${roof - 16}h10V${roof - 5.5}Z` +
    `M${x - 0.8} ${roof - 15.5}L${x + 5} ${roof - 21}L${x + 10.8} ${roof - 15.5}Z`
  )
}

function farLayer(): SkylineLayer {
  const rand = rng(7)
  const width = 2000
  const height = 300
  const { d } = row(0, width, height, rand, 40, 190, 16, 46)
  return { width, height, buildings: d, windows: ['', '', ''] }
}

function midLayer(): SkylineLayer {
  const rand = rng(23)
  const width = 3600
  const height = 400
  const ground = height
  const groups: string[][] = [[], [], []]
  const parts: string[] = []

  // Filler buildings everywhere except the stretch where the bridge spans the river
  for (const [a, b] of [
    [0, 2560],
    [3330, width],
  ]) {
    const r = row(a, b, ground, rand, 70, 230, 22, 58)
    parts.push(r.d)
    for (const box of r.boxes) windowsFor(box, ground, rand, groups, 0.16, 2.6)
  }

  const landmark = (d: string, x: number, scale = 1) => parts.push(place(d, x, ground, scale))
  landmark(CHRYSLER, 380, 0.95)
  landmark(EMPIRE_STATE, 700)
  landmark(PARK_432, 1050, 0.95)
  landmark(HUDSON_YARDS, 1420)
  landmark(EMPIRE_STATE, 1900, 0.6)
  landmark(ONE_WTC, 2300)

  // The Brooklyn Bridge: two towers, a deck and sagging cables
  const towerA = 2650
  const towerB = 3060
  landmark(BRIDGE_TOWER, towerA, 0.9)
  landmark(BRIDGE_TOWER, towerB, 0.9)
  const deckY = ground - 70
  parts.push(`M2560 ${deckY}H3330V${deckY + 6}H2560Z`)
  const topA = ground - (400 - 210) * 0.9
  const cxA = towerA + 20
  const cxB = towerB + 20
  const cables =
    `M2560 ${deckY - 2}Q${(2560 + cxA) / 2} ${deckY - 4} ${cxA} ${topA}` +
    `M${cxA} ${topA}Q${(cxA + cxB) / 2} ${deckY + 40} ${cxB} ${topA}` +
    `M${cxB} ${topA}Q${(cxB + 3330) / 2} ${deckY - 4} 3330 ${deckY - 2}`
  // suspenders hanging from the main cable
  const hangers: string[] = []
  for (let x = cxA + 20; x < cxB - 10; x += 18) {
    const t = (x - cxA) / (cxB - cxA)
    const y = (1 - t) ** 2 * topA + 2 * (1 - t) * t * (deckY + 40) + t ** 2 * topA
    hangers.push(`M${r1(x)} ${r1(y)}V${deckY}`)
  }

  return {
    width,
    height,
    buildings: parts.join(''),
    windows: groups.map((g) => g.join('')) as [string, string, string],
    cables: cables + hangers.join(''),
  }
}

function nearLayer(): SkylineLayer {
  const rand = rng(41)
  const width = 5400
  const height = 200
  const groups: string[][] = [[], [], []]
  const r = row(0, width, height, rand, 30, 120, 26, 70)
  const parts = [r.d]
  for (const box of r.boxes) {
    windowsFor(box, height, rand, groups, 0.2, 3)
    if (box.w >= 30 && rand() < 0.38) {
      parts.push(waterTower(Math.round(box.x + 6 + rand() * (box.w - 22)), box.top))
    }
  }
  return {
    width,
    height,
    buildings: parts.join(''),
    windows: groups.map((g) => g.join('')) as [string, string, string],
  }
}

export const SKYLINE = { far: farLayer(), mid: midLayer(), near: nearLayer() }

export type Star = { x: number; y: number; r: number; o: number }

// Stars for the dark theme, scattered over the upper sky and thinning out toward the city.
// x and y are percentages of the sky; r is in pixels.
function stars(count: number): Star[] {
  const rand = rng(73)
  return Array.from({ length: count }, () => {
    const depth = rand() ** 1.5
    return {
      x: r1(rand() * 100),
      y: r1(depth * 68),
      r: r1(0.5 + rand() ** 3 * 0.9),
      o: r1((0.35 + rand() * 0.65) * (1 - depth * 0.6)),
    }
  })
}

export const STARS = stars(110)
