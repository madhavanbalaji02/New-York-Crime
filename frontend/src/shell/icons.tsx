// Line icons in the spirit of SF Symbols: 24px grid, round caps, drawn in currentColor.
import type { ReactNode } from 'react'

function Icon({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      className={className ?? 'icon'}
      fill="none"
      stroke="currentColor"
      strokeWidth={1.9}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {children}
    </svg>
  )
}

export const ForecastIcon = () => (
  <Icon>
    <path d="M3 17.5 8.5 12l4 3.5L20.5 7" />
    <path d="M15 7h5.5v5.5" />
  </Icon>
)

export const AreaIcon = () => (
  <Icon>
    <path d="M12 21s-6.5-5.8-6.5-11a6.5 6.5 0 0 1 13 0c0 5.2-6.5 11-6.5 11Z" />
    <circle cx="12" cy="10" r="2.4" />
  </Icon>
)

export const AnalyticsIcon = () => (
  <Icon>
    <path d="M5 20v-7M12 20V4M19 20v-11" />
  </Icon>
)

export const ChatIcon = () => (
  <Icon>
    <path d="M20 14.5a2.5 2.5 0 0 1-2.5 2.5H9l-5 4V6.5A2.5 2.5 0 0 1 6.5 4h11A2.5 2.5 0 0 1 20 6.5Z" />
  </Icon>
)

export const MoreIcon = () => (
  <Icon>
    <circle cx="5" cy="12" r="1.3" fill="currentColor" />
    <circle cx="12" cy="12" r="1.3" fill="currentColor" />
    <circle cx="19" cy="12" r="1.3" fill="currentColor" />
  </Icon>
)

export const ShootingsIcon = () => (
  <Icon>
    <circle cx="12" cy="12" r="7.5" />
    <circle cx="12" cy="12" r="2.5" />
    <path d="M12 2v3M12 19v3M2 12h3M19 12h3" />
  </Icon>
)

export const SubwayIcon = () => (
  <Icon>
    <rect x="5.5" y="3" width="13" height="14" rx="3.5" />
    <path d="M5.5 11h13M9 21l1.5-4M15 21l-1.5-4" />
    <circle cx="9" cy="14" r=".6" fill="currentColor" />
    <circle cx="15" cy="14" r=".6" fill="currentColor" />
  </Icon>
)

export const ArchitectureIcon = () => (
  <Icon>
    <path d="m12 3.5 8.5 4.5-8.5 4.5L3.5 8Z" />
    <path d="m3.5 12.5 8.5 4.5 8.5-4.5" />
  </Icon>
)

export const SunIcon = () => (
  <Icon className="icon icon-sm">
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" />
  </Icon>
)

export const MoonIcon = () => (
  <Icon className="icon icon-sm">
    <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" />
  </Icon>
)

export const ChevronIcon = () => (
  <Icon className="icon icon-sm">
    <path d="m9 6 6 6-6 6" />
  </Icon>
)

export const CaseStudyIcon = () => (
  <Icon>
    <path
      d="M7 3.5h7l4 4V20a.5.5 0 0 1-.5.5h-10A.5.5 0 0 1 7 20V3.5Z"
      transform="translate(-0.5 0)"
    />
    <path d="M13.5 3.5V8h4.5" transform="translate(-0.5 0)" />
    <path d="M9.5 12.5h5M9.5 16h5" transform="translate(-0.5 0)" />
  </Icon>
)

export const OverviewIcon = () => (
  <Icon>
    <path d="M4 11.5 12 5l8 6.5V19a1 1 0 0 1-1 1h-4.5v-5h-5v5H5a1 1 0 0 1-1-1z" />
  </Icon>
)
