import { AnimatePresence, motion } from 'framer-motion'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation, useNavigate } from 'react-router'
import { CityMark } from '../components/CityMark'
import haptic from './haptics'
import {
  AnalyticsIcon,
  AreaIcon,
  ArchitectureIcon,
  CaseStudyIcon,
  ChatIcon,
  ChevronIcon,
  ForecastIcon,
  MoreIcon,
  OverviewIcon,
  ShootingsIcon,
  SubwayIcon,
} from './icons'
import { ThemeToggle } from './ThemeToggle'
import useGlassLens from './useGlassLens'

type Item = { to: string; label: string; short?: string; icon: ReactNode; blurb: string }

// Five destinations, then everything else under "More" (docs/PRODUCT_EXPERIENCE_V2.md).
const PRIMARY: Item[] = [
  {
    to: '/',
    label: 'Overview',
    icon: <OverviewIcon />,
    blurb: 'This week, the map and the forecast',
  },
  {
    to: '/analytics',
    label: 'Explore',
    icon: <AnalyticsIcon />,
    blurb: 'Reported crime by time, type and arrests',
  },
  {
    to: '/forecasts',
    label: 'Forecasts',
    short: 'Forecast',
    icon: <ForecastIcon />,
    blurb: 'Next seven days, by area and crime type',
  },
  { to: '/area', label: 'Places', icon: <AreaIcon />, blurb: 'Look up a neighborhood or address' },
  { to: '/chat', label: 'Ask', icon: <ChatIcon />, blurb: 'Questions answered from the data' },
]

const MORE: Item[] = [
  {
    to: '/subway',
    label: 'Subway',
    icon: <SubwayIcon />,
    blurb: 'Complaints per million riders, by station',
  },
  {
    to: '/shootings',
    label: 'Shootings',
    icon: <ShootingsIcon />,
    blurb: 'Recorded shooting incidents since 2006',
  },
  {
    to: '/forecasts#trend',
    label: 'Trends',
    icon: <ForecastIcon />,
    blurb: 'Daily reported complaints over time',
  },
  {
    to: '/case-study#evaluation',
    label: 'Methods & accuracy',
    icon: <CaseStudyIcon />,
    blurb: 'Evaluation against baselines, limitations',
  },
  {
    to: '/architecture',
    label: 'Architecture',
    icon: <ArchitectureIcon />,
    blurb: 'From open data to this page',
  },
  {
    to: '/case-study',
    label: 'About / case study',
    icon: <CaseStudyIcon />,
    blurb: 'How it was built, responsible use',
  },
]

// Phones: four tabs and More. Places moves into the More sheet there.
const TAB_PATHS = ['/', '/analytics', '/forecasts', '/chat']
const SHEET: Item[] = [PRIMARY[3], ...MORE]

const pathOf = (to: string) => to.split('#')[0]
const primaryOf = (pathname: string) =>
  PRIMARY.find((p) => (p.to === '/' ? pathname === '/' : pathname.startsWith(p.to)))?.to ?? null
// A More entry is "the current page" only for its plain path, not a #section link.
const isCurrent = (item: Item, pathname: string) => !item.to.includes('#') && pathname === item.to

export function Navigation() {
  const location = useLocation()
  const navigate = useNavigate()
  const current = primaryOf(location.pathname)
  const inMore = current === null && MORE.some((m) => location.pathname === pathOf(m.to))
  const [scrolled, setScrolled] = useState(false)
  const [sheet, setSheet] = useState(false)
  // Closing the sheet (Escape, backdrop, swipe, Close or a link) hands focus back to the More
  // tab that opened it, so keyboard and screen-reader users are not left on the page body.
  const moreTab = useRef<HTMLButtonElement | null>(null)
  const closeSheet = useCallback(() => {
    setSheet(false)
    moreTab.current?.focus()
  }, [])

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  // Close the sheet whenever the page changes
  useEffect(() => setSheet(false), [location.pathname])

  const lens = useGlassLens({
    keys: PRIMARY.map((p) => p.to),
    active: current,
    onSelect: (to) => navigate(to),
  })

  const tabKeys = [...TAB_PATHS, 'more']
  const tabActive =
    current !== null && TAB_PATHS.includes(current) ? current : inMore || current ? 'more' : null
  const tabLens = useGlassLens({
    keys: tabKeys,
    active: tabActive,
    onSelect: (key) => (key === 'more' ? setSheet(true) : navigate(key)),
  })
  const tabs = PRIMARY.filter((p) => TAB_PATHS.includes(p.to))

  return (
    <>
      <header className={`topbar${scrolled ? ' scrolled' : ''}`}>
        <Link to="/" className="brand" aria-label="NYC Crime Intelligence, overview">
          <span className="brand-mark">
            <CityMark />
          </span>
          <span className="brand-name">
            NYC <span className="accent">Crime</span>
          </span>
        </Link>

        <nav className="nav-main" aria-label="Main">
          <div className="nav-seg glass-bar" {...lens.barProps}>
            {PRIMARY.map((p) => (
              <NavLink
                key={p.to}
                to={p.to}
                end={p.to === '/'}
                ref={lens.itemRef(p.to)}
                draggable="false"
              >
                {p.label}
              </NavLink>
            ))}
            <span className="glass-lens" ref={lens.lensRef} aria-hidden="true">
              <span className="glass-lens-content" ref={lens.contentRef}>
                {PRIMARY.map((p) => (
                  <span key={p.to} ref={lens.ghostRef(p.to)} className="nav-seg-ghost glass-ghost">
                    {p.label}
                  </span>
                ))}
              </span>
            </span>
            {lens.hapticLayer}
          </div>
          <MoreMenu active={inMore} />
        </nav>

        <ThemeToggle />
      </header>

      <nav className="ptab-wrap" aria-label="Main (tab bar)">
        <div className="ptab glass-bar" {...tabLens.barProps}>
          {tabs.map((p) => (
            <NavLink
              key={p.to}
              to={p.to}
              end={p.to === '/'}
              ref={tabLens.itemRef(p.to)}
              draggable="false"
            >
              {p.icon}
              <span>{p.short ?? p.label}</span>
            </NavLink>
          ))}
          <button
            type="button"
            ref={(el) => {
              tabLens.itemRef('more')(el)
              moreTab.current = el
            }}
            className={tabActive === 'more' ? 'active' : undefined}
            aria-haspopup="dialog"
            aria-expanded={sheet}
            onClick={() => setSheet(true)}
          >
            <MoreIcon />
            <span>More</span>
          </button>
          <span className="glass-lens" ref={tabLens.lensRef} aria-hidden="true">
            <span className="glass-lens-content" ref={tabLens.contentRef}>
              {tabKeys.map((key) => {
                const p = PRIMARY.find((x) => x.to === key)
                return (
                  <span key={key} ref={tabLens.ghostRef(key)} className="ptab-ghost glass-ghost">
                    {p ? p.icon : <MoreIcon />}
                    <span>{p ? (p.short ?? p.label) : 'More'}</span>
                  </span>
                )
              })}
            </span>
          </span>
          {tabLens.hapticLayer}
        </div>
      </nav>

      <MoreSheet open={sheet} pathname={location.pathname} onClose={closeSheet} />
    </>
  )
}

// Desktop "More": a disclosure button and a list of links (the navigation pattern, not an
// ARIA menu, so Tab moves through it as usual). Escape closes it and returns focus to the
// button; a click or focus outside closes it.
function MoreMenu({ active }: { active: boolean }) {
  const [open, setOpen] = useState(false)
  const wrap = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const { pathname, hash } = useLocation()

  useEffect(() => setOpen(false), [pathname, hash])

  useEffect(() => {
    if (!open) return undefined
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false)
        button.current?.focus()
      }
    }
    const outside = (e: Event) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('keydown', onKey)
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    return () => {
      document.removeEventListener('keydown', onKey)
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('focusin', outside)
    }
  }, [open])

  return (
    <div className="more-menu" ref={wrap}>
      <button
        type="button"
        ref={button}
        className={`more-button${active ? ' active' : ''}`}
        aria-expanded={open}
        aria-controls="more-menu-list"
        onClick={() => setOpen((o) => !o)}
      >
        More
        <ChevronIcon />
      </button>
      <ul id="more-menu-list" className="more-list" hidden={!open}>
        {MORE.map((m) => (
          <li key={m.to}>
            <Link
              to={m.to}
              aria-current={isCurrent(m, pathname) ? 'page' : undefined}
              onClick={() => setOpen(false)}
            >
              <strong>{m.label}</strong>
              <small>{m.blurb}</small>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  )
}

// Phones: a bottom sheet that springs up from the tab bar and can be flicked away. Focus moves
// into it when it opens.
function MoreSheet({
  open,
  pathname,
  onClose,
}: {
  open: boolean
  pathname: string
  onClose: () => void
}) {
  const first = useRef<HTMLAnchorElement>(null)
  useEffect(() => {
    if (!open) return undefined
    first.current?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            className="sheet-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            onClick={onClose}
          />
          <motion.div
            className="sheet"
            role="dialog"
            aria-modal="true"
            aria-label="More pages"
            initial={{ y: '110%' }}
            animate={{ y: 0 }}
            exit={{ y: '110%' }}
            transition={{ type: 'spring', stiffness: 420, damping: 40, mass: 0.9 }}
            drag="y"
            dragConstraints={{ top: 0, bottom: 0 }}
            dragElastic={{ top: 0.05, bottom: 0.6 }}
            onDragEnd={(_, info) => {
              if (info.offset.y > 80 || info.velocity.y > 500) onClose()
            }}
          >
            <span className="sheet-grabber" aria-hidden="true" />
            <ul className="sheet-list">
              {SHEET.map((p, i) => (
                <li key={p.to}>
                  <Link
                    ref={i === 0 ? first : undefined}
                    to={p.to}
                    className={isCurrent(p, pathname) ? 'active' : undefined}
                    aria-current={isCurrent(p, pathname) ? 'page' : undefined}
                    onClick={() => {
                      haptic()
                      onClose()
                    }}
                  >
                    <span className="sheet-icon">{p.icon}</span>
                    <span className="sheet-text">
                      <strong>{p.label}</strong>
                      <small>{p.blurb}</small>
                    </span>
                    <ChevronIcon />
                  </Link>
                </li>
              ))}
            </ul>
            <div className="sheet-row">
              <span>Dark mode</span>
              <ThemeToggle />
            </div>
            <button type="button" className="sheet-close" onClick={onClose}>
              Close
            </button>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  )
}
