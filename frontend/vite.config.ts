import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import { prerender } from './scripts/prerender.mjs'

// After the bundle is written: one HTML file per public route (title, description, canonical,
// Open Graph, JSON-LD and the route's heading in plain HTML) and sitemap.xml. See
// scripts/prerender.mjs.
function prerenderRoutes(): Plugin {
  let outDir = 'dist'
  return {
    name: 'prerender-routes',
    apply: 'build',
    configResolved(config) {
      const dir = config.build.outDir
      outDir = dir.startsWith('/') ? dir : `${config.root}/${dir}`
    },
    async closeBundle() {
      await prerender(outDir)
    },
  }
}

export default defineConfig({
  plugins: [react(), prerenderRoutes()],
  server: {
    // The browser only talks to Vite; Vite forwards /api to the FastAPI
    // container, so the backend needs no CORS entry for the dev server.
    // infra/docker-compose.yml publishes the chat service on 127.0.0.1:9540.
    proxy: {
      '/api': 'http://localhost:8000',
      '/rag-api': 'http://localhost:9540',
    },
  },
})
