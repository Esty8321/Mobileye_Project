// import { defineConfig } from 'vite';
// import react from '@vitejs/plugin-react';

// // https://vitejs.dev/config/
// export default defineConfig({
//   plugins: [react()],
//   optimizeDeps: {
//     exclude: ['lucide-react'],
//   },
// });
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    watch: {
      usePolling: true,
      interval: 200,
      ignored: [
        '**/node_modules/**',
        '**/.venv/**', '**/venv/**',
        '**/training/**',
        '**/plots/**',
        '**/checkpoints/**'
      ]
    }
  }
})
