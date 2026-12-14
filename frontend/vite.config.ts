import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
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
