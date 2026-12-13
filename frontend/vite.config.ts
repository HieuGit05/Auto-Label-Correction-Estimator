import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const proxy = { '/api': {
    target: env.ALCE_API_TARGET || 'http://127.0.0.1:8000',
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/api/, ''),
  } }
  return {
    plugins: [react(), tailwind()],
    server: { proxy },
    preview: { proxy },
    build: { rollupOptions: { output: { manualChunks: {
      react: ['react', 'react-dom', 'react-router-dom'],
    } } } },
  }
})
