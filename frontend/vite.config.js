import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        timeout: 60000,
        proxyTimeout: 60000,
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyReq) => {
            // Avoid reusing stale keep-alive sockets across uvicorn workers or reloads (prevents ECONNRESET)
            proxyReq.setHeader('Connection', 'close');
          });
          proxy.on('error', (err, _req, res) => {
            console.info(`Waiting for backend on 127.0.0.1:8000 (${err?.code || 'unavailable'})`);
            if (res && !res.headersSent && typeof res.writeHead === 'function') {
              res.writeHead(502, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ detail: 'Server is starting, please wait...' }));
            }
          });
        },
      },
    },
  },
})
