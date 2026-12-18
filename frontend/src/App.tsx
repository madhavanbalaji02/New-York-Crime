import { MotionConfig } from 'framer-motion'
import { lazy, Suspense, useLayoutEffect, type ComponentType } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router'
import { OverviewPage } from './pages/OverviewPage'
import { NotFoundPage } from './pages/NotFoundPage'
import { ChunkBoundary } from './shell/ChunkBoundary'
import { Footer } from './shell/Footer'
import { Navigation } from './shell/Navigation'
import { RouteFallback } from './shell/RouteFallback'
import { RouteMeta } from './shell/RouteMeta'
import { Sky } from './shell/Sky'

// The overview is in the first download; every other page is its own chunk, so a first visit
// fetches only what the overview needs (its map and chart load lazily too). The chat page pulls
// in Vega and Markdown rendering; the other pages pull in Recharts and Leaflet when opened.
const page = <K extends string>(load: () => Promise<Record<K, ComponentType>>, name: K) =>
  lazy(() => load().then((m) => ({ default: m[name] })))

const ForecastPage = page(() => import('./pages/ForecastPage'), 'ForecastPage')
const ChatPage = page(() => import('./pages/ChatPage'), 'ChatPage')
const AreaPage = page(() => import('./pages/AreaPage'), 'AreaPage')
const AnalyticsPage = page(() => import('./pages/AnalyticsPage'), 'AnalyticsPage')
const ShootingsPage = page(() => import('./pages/ShootingsPage'), 'ShootingsPage')
const SubwayPage = page(() => import('./pages/SubwayPage'), 'SubwayPage')
const ArchitecturePage = page(() => import('./pages/ArchitecturePage'), 'ArchitecturePage')
const CaseStudyPage = page(() => import('./pages/CaseStudyPage'), 'CaseStudyPage')

const LAZY: [string, ComponentType][] = [
  ['/forecasts', ForecastPage],
  ['/area', AreaPage],
  ['/analytics', AnalyticsPage],
  ['/shootings', ShootingsPage],
  ['/subway', SubwayPage],
  ['/architecture', ArchitecturePage],
  ['/case-study', CaseStudyPage],
  ['/chat', ChatPage],
]

// The shared chrome (navigation, and the skyline on the overview only) plus the route table.
// Content is visible from its first frame: the arrival animation moves it a few pixels
// (CSS, .route) and never starts it transparent, and reduced motion turns it off.
export default function App() {
  const location = useLocation()

  return (
    <MotionConfig reducedMotion="user">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <RouteMeta />
      {location.pathname === '/' && <Sky />}
      <Navigation />

      <div className="route" key={location.pathname}>
        <ScrollToTop />
        <Routes location={location}>
          <Route path="/" element={<OverviewPage />} />
          {LAZY.map(([path, Page]) => (
            <Route
              key={path}
              path={path}
              element={
                <ChunkBoundary path={path}>
                  <Suspense fallback={<RouteFallback path={path} />}>
                    <Page />
                  </Suspense>
                </ChunkBoundary>
              }
            />
          ))}
          <Route path="/forecast" element={<Navigate to="/forecasts" replace />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
        <Footer />
      </div>
    </MotionConfig>
  )
}

// A new page starts at the top, unless the address names a section (#evaluation).
function ScrollToTop() {
  const { hash } = useLocation()
  useLayoutEffect(() => {
    if (!hash) window.scrollTo(0, 0)
  }, [hash])
  return null
}
