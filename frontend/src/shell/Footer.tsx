import { Link, useLocation } from 'react-router-dom'
import { LINKS } from './links'

// Who built this and where to read more, on every page but the chat (whose composer sits at
// the bottom of the screen).
export function Footer() {
  const { pathname } = useLocation()
  if (pathname.startsWith('/chat')) return null
  return (
    <footer className="site-footer">
      <p className="site-footer-credit">
        Built by <a href={LINKS.portfolio}>Madhavan Balaji</a>
        <span aria-hidden="true"> · </span>
        <a href={LINKS.repo}>GitHub</a>
        <span aria-hidden="true"> · </span>
        <a href={LINKS.linkedin}>LinkedIn</a>
      </p>
      <nav className="site-footer-links" aria-label="About this project">
        <Link to="/case-study">Technical case study</Link>
        <Link to="/case-study#evaluation">Model evaluation</Link>
        <Link to="/case-study#responsible-use">Responsible use</Link>
      </nav>
      <p className="site-footer-note">
        Forecasts are of reported complaints per area, not of individuals, and are not for policing
        decisions. Data from NYC Open Data; not affiliated with the NYPD or the City of New York.
      </p>
      <p className="site-footer-copyright">
        © {new Date().getFullYear()} Madhavan Balaji. All rights reserved.
      </p>
    </footer>
  )
}
