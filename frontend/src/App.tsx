import { AnimatePresence, motion, MotionConfig } from 'framer-motion'
import { lazy, Suspense, useLayoutEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router'
import { ForecastPage } from './pages/ForecastPage'
import { Footer } from './shell/Footer'
import { Navigation } from './shell/Navigation'
import { Sky } from './shell/Sky'
import { useReveal } from './shell/useReveal'

// Every page but the landing page is its own chunk, so a first visit downloads only the
// forecast page (whose map and trend chart load lazily too). The chat page pulls in Vega and
// Markdown rendering; the other pages pull in Recharts and Leaflet only when opened.
const ChatPage = lazy(() => import('./pages/ChatPage').then((m) => ({ default: m.ChatPage })))
const AreaPage = lazy(() => import('./pages/AreaPage').then((m) => ({ default: m.AreaPage })))
const AnalyticsPage = lazy(() =>
  import('./pages/AnalyticsPage').then((m) => ({ default: m.AnalyticsPage })),
)
const ShootingsPage = lazy(() =>
  import('./pages/ShootingsPage').then((m) => ({ default: m.ShootingsPage })),
)
const SubwayPage = lazy(() => import('./pages/SubwayPage').then((m) => ({ default: m.SubwayPage })))
const ArchitecturePage = lazy(() =>
  import('./pages/ArchitecturePage').then((m) => ({ default: m.ArchitecturePage })),
)
const CaseStudyPage = lazy(() =>
  import('./pages/CaseStudyPage').then((m) => ({ default: m.CaseStudyPage })),
)

// Apple's standard "ease out" for things arriving on screen
const EASE_OUT = [0.22, 1, 0.36, 1] as const

// The shared chrome (sky, glass navigation) plus the route table, with a soft
// cross-fade between pages. Each page owns its own data fetching and layout: see pages/.
export default function App() {
  const location = useLocation()
  useReveal(location.pathname)

  return (
    <MotionConfig reducedMotion="user">
      <Sky />
      <Navigation />

      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={location.pathname}
          className="route"
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0, transition: { duration: 0.5, ease: EASE_OUT } }}
          exit={{ opacity: 0, y: -8, transition: { duration: 0.16, ease: 'easeIn' } }}
        >
          <ScrollToTop />
          <Suspense fallback={<p className="status page">Loading…</p>}>
            <Routes location={location}>
              <Route path="/" element={<ForecastPage />} />
              <Route path="/area" element={<AreaPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/shootings" element={<ShootingsPage />} />
              <Route path="/subway" element={<SubwayPage />} />
              <Route path="/architecture" element={<ArchitecturePage />} />
              <Route path="/case-study" element={<CaseStudyPage />} />
              <Route path="/chat" element={<ChatPage />} />
            </Routes>
          </Suspense>
          <Footer />
        </motion.div>
      </AnimatePresence>
    </MotionConfig>
  )
}

// A new page starts at the top (it mounts after the old one has faded out)
function ScrollToTop() {
  useLayoutEffect(() => {
    window.scrollTo(0, 0)
  }, [])
  return null
}
