// A small skyline glyph (same shape as public/favicon.svg), inlined so it can
// be sized in `em` (scales with the heading beside it) and colored with
// `currentColor` (matches --red exactly). An original mark for this project,
// not an official NYC logo. Purely decorative next to text that already says
// "NYC Crime" — hidden from screen readers rather than announced twice.
//
// viewBox is cropped tight to the glyph so its height matches the wordmark's
// cap height, not a box with extra margin baked in.
export function CityMark({ className }: { className?: string }) {
  return (
    <svg viewBox="10 14 80 82" className={className} aria-hidden="true" focusable="false">
      <path d={SKYLINE} fill="currentColor" />
    </svg>
  )
}

// Five towers of different heights on a shared base, the tallest with a spire.
export const SKYLINE =
  'M10 96V60H22V44H30V60H36V30H44V20H47V14H49V20H52V30H60V52H68V38H78V66H90V96Z'
