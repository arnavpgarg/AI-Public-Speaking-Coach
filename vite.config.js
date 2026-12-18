import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react-swc'

export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    entries: ['index.html']
  },
  server: {
    allowedHosts: ['.trycloudflare.com'],
    watch: {
      ignored: ['**/myenv/**', '**/.venv/**', '**/venv/**', '**/__pycache__/**']
    },
    proxy: {
      '/api': {
        target: 'http://localhost:5000',
        changeOrigin: true
      }
    }
  }
})