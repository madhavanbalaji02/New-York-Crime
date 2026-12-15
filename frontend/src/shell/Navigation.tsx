import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom'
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
  ShootingsIcon,
  SubwayIcon,
} from './icons'
import { ThemeToggle } from './ThemeToggle'
import useGlassLens from './useGlassLens'

type Page = { path: string; label: string; short: string; icon: ReactNode; blurb: string }

const PAGES: Page[] = [
  { path: '/', label: 'Forecast', short: 'Forecast', icon: <ForecastIcon />, blurb: '' },
  { path: '/area', label: 'Your area', short: 'Area', icon: <AreaIcon />, blurb: '' },
  {
    path: '/analytics',
    label: 'Analytics',
    short: 'Analytics',
    icon: <AnalyticsIcon />,
    blurb: '',
  },
  {
    path: '/shootings',
    label: 'Shootings',
    short: 'Shootings',
    icon: <ShootingsIcon />,
    blurb: 'Every recorded shooting since 2006',
  },
  {
    path: '/subway',
    label: 'Subway',
    short: 'Subway',
    icon: <SubwayIcon />,
    blurb: 'Crime per million riders, by station',
  },
  { path: '/chat', label: 'Chat', short: 'Chat', icon: <ChatIcon />, blurb: '' },
  {
    path: '/architecture',
    label: 'Architecture',
    short: 'Architecture',
    icon: <ArchitectureIcon />,
    blurb: 'How the data gets here',
  },
]

// Reached from the footer on large screens; on phones also from the More sheet.
const SHEET_EXTRA: Page[] = [
  {
    path: '/case-study',
    label: 'Case study',
    short: 'Case study',
    icon: <CaseStudyIcon />,
    blurb: 'Decisions, model evaluation, responsible use',
  },
]

// Phones: four tabs and a "More" sheet, as in Apple's own apps
const TAB_PATHS = ['/', '/area', '/analytics', '/chat']
const MORE_PAGES = [...PAGES.filter((p) => !TAB_PATHS.includes(p.path)), ...SHEET_EXTRA]

const pageOf = (pathname: string) =>
  [...PAGES, ...SHEET_EXTRA].find((p) => p.path !== '/' && pathname.startsWith(p.path))?.path ??
  (pathname === '/' ? '/' : null)

export function Navigation() {
  const location = useLocation()
  const navigate = useNavigate()
  const current = pageOf(location.pathname)
  const [scrolled, setScrolled] = useState(false)
  const [sheet, setSheet] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  // Close the sheet whenever the page changes
  useEffect(() => setSheet(false), [location.pathname])

  const lens = useGlassLens({
    keys: PAGES.map((p) => p.path),
    active: current,
    onSelect: (path) => navigate(path),
  })

  const tabKeys = [...TAB_PATHS, 'more']
  const tabActive = current == null ? null : TAB_PATHS.includes(current) ? current : 'more'
  const tabLens = useGlassLens({
    keys: tabKeys,
    active: tabActive,
    onSelect: (key) => (key === 'more' ? setSheet(true) : navigate(key)),
  })
  const tabs = PAGES.filter((p) => TAB_PATHS.includes(p.path))

  return (
    <>
      <header className={`topbar${scrolled ? ' scrolled' : ''}`}>
        <Link to="/" className="brand" aria-label="NYC Crime, home">
          <span className="brand-mark">
            <CityMark />
          </span>
          <span className="brand-name">
            NYC <span className="accent">Crime</span>
          </span>
        </Link>

        <nav className="nav-seg glass-bar" aria-label="Pages" {...lens.barProps}>
          {PAGES.map((p) => (
            <NavLink
              key={p.path}
              to={p.path}
              end={p.path === '/'}
              ref={lens.itemRef(p.path)}
              draggable="false"
            >
              {p.label}
            </NavLink>
          ))}
          <span className="glass-lens" ref={lens.lensRef} aria-hidden="true">
            <span className="glass-lens-content" ref={lens.contentRef}>
              {PAGES.map((p) => (
                <span
                  key={p.path}
                  ref={lens.ghostRef(p.path)}
                  className="nav-seg-ghost glass-ghost"
                >
                  {p.label}
                </span>
              ))}
            </span>
          </span>
          {lens.hapticLayer}
        </nav>

        <ThemeToggle />
      </header>

      <nav className="ptab-wrap" aria-label="Pages">
        <div className="ptab glass-bar" {...tabLens.barProps}>
          {tabs.map((p) => (
            <NavLink
              key={p.path}
              to={p.path}
              end={p.path === '/'}
              ref={tabLens.itemRef(p.path)}
              aria-label={p.label}
              draggable="false"
            >
              {p.icon}
              <span>{p.short}</span>
            </NavLink>
          ))}
          <button
            type="button"
            ref={tabLens.itemRef('more')}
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
                const p = PAGES.find((x) => x.path === key)
                return (
                  <span key={key} ref={tabLens.ghostRef(key)} className="ptab-ghost glass-ghost">
                    {p ? p.icon : <MoreIcon />}
                    <span>{p ? p.short : 'More'}</span>
                  </span>
                )
              })}
            </span>
          </span>
          {tabLens.hapticLayer}
        </div>
      </nav>

      <MoreSheet open={sheet} current={current} onClose={() => setSheet(false)} />
    </>
  )
}

// A bottom sheet that springs up from the tab bar and can be flicked away
function MoreSheet({
  open,
  current,
  onClose,
}: {
  open: boolean
  current: string | null
  onClose: () => void
}) {
  useEffect(() => {
    if (!open) return undefined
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
            transition={{ duration: 0.25 }}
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
              {MORE_PAGES.map((p) => (
                <li key={p.path}>
                  <Link
                    to={p.path}
                    className={current === p.path ? 'active' : undefined}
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
          </motion.div>
        </>
      )}
    </AnimatePresence>
  )
}
