import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
//
// This build (-> webui/dist) is for checking in a browser; AviUtl2 loads the
// single-file one (`vite.config.single.ts`). `base: './'` keeps every emitted
// asset reference relative so `dist/` can be served from any path.
export default defineConfig({
  base: './',
  plugins: [react()],
  test: {
    environment: 'jsdom',
    globals: true,
    css: true,
    setupFiles: ['./src/test/setupTests.ts'],
    // Full runs keep every worker busy, so a whole-app test can take several
    // times longer than it does alone; the 5s default fails those on load.
    testTimeout: 20_000,
  },
})
