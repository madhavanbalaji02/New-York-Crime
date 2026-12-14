import { lazy, Suspense } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'
import { CityMark } from './components/CityMark'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { AreaPage } from './pages/AreaPage'
import { ArchitecturePage } from './pages/ArchitecturePage'
import { ForecastPage } from './pages/ForecastPage'
import { ShootingsPage } from './pages/ShootingsPage'
import { SubwayPage } from './pages/SubwayPage'

// Lazy: the chat page pulls in Vega and Markdown rendering, which the dashboard pages
// shouldn't have to download.
const ChatPage = lazy(() => import('./pages/ChatPage').then((m) => ({ default: m.ChatPage })))

// The shared chrome (header + nav) plus the route table. Each page owns its
// own data fetching and layout — see pages/. The Forecast page's contents
// moved here from this file unchanged when the Analytics page was added.
export default function App() {
  return (
    <>
      <header className="site-header">
        <span className="wordmark">
          <CityMark className="wordmark-star" />
          <span>NYC</span>
          <span className="red">Crime</span>
        </span>
        <nav className="site-nav">
          <NavLink to="/" end>
            Forecast
          </NavLink>
          <NavLink to="/area">Your area</NavLink>
          <NavLink to="/analytics">Analytics</NavLink>
          <NavLink to="/shootings">Shootings</NavLink>
          <NavLink to="/subway">Subway</NavLink>
          <NavLink to="/chat">Chat</NavLink>
          <NavLink to="/architecture">Architecture</NavLink>
        </nav>
      </header>

      <Routes>
        <Route path="/" element={<ForecastPage />} />
        <Route path="/area" element={<AreaPage />} />
        <Route path="/analytics" element={<AnalyticsPage />} />
        <Route path="/shootings" element={<ShootingsPage />} />
        <Route path="/subway" element={<SubwayPage />} />
        <Route path="/architecture" element={<ArchitecturePage />} />
        <Route
          path="/chat"
          element={
            <Suspense fallback={<p className="status page">Loading…</p>}>
              <ChatPage />
            </Suspense>
          }
        />
      </Routes>
    </>
  )
}
