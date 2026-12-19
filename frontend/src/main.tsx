import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router'
// Type is Apple's system font (SF Pro on Apple devices), as on madhavanbalaji.com.
// Inter is the fallback where the system font isn't SF.
import '@fontsource-variable/inter'
import 'leaflet/dist/leaflet.css'
import './index.css'
import App from './App.tsx'
import { ThemeProvider } from './shell/theme'
import { installChunkRecovery } from './shell/chunkRecovery'

// Before the first render, so the first lazy import that fails is already handled.
installChunkRecovery()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ThemeProvider>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </ThemeProvider>
  </StrictMode>,
)
