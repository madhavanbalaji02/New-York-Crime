import { AnimatePresence, motion, MotionConfig } from 'framer-motion'
import { lazy, Suspense, useLayoutEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { AreaPage } from './pages/AreaPage'
import { ArchitecturePage } from './pages/ArchitecturePage'
import { CaseStudyPage } from './pages/CaseStudyPage'
import { ForecastPage } from './pages/ForecastPage'
import { ShootingsPage } from './pages/ShootingsPage'
import { SubwayPage } from './pages/SubwayPage'
import { Footer } from './shell/Footer'
import { Navigation } from './shell/Navigation'
import { Sky } from './shell/Sky'
import { useReveal } from './shell/useReveal'

// Lazy: the chat page pulls in Vega and Markdown rendering, which the dashboard pages
// shouldn't have to download.
const ChatPage = lazy(() => import('./pages/ChatPage').then((m) => ({ default: m.ChatPage })))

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
          <Routes location={location}>
            <Route path="/" element={<ForecastPage />} />
            <Route path="/area" element={<AreaPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/shootings" element={<ShootingsPage />} />
            <Route path="/subway" element={<SubwayPage />} />
            <Route path="/architecture" element={<ArchitecturePage />} />
            <Route path="/case-study" element={<CaseStudyPage />} />
            <Route
              path="/chat"
              element={
                <Suspense fallback={<p className="status page">Loading…</p>}>
                  <ChatPage />
                </Suspense>
              }
            />
          </Routes>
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
