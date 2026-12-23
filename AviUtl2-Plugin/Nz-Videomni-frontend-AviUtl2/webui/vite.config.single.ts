import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

/**
 * M7b: the build AviUtl2 loads. It inlines every JS/CSS asset directly into
 * `dist-single/index.html` (`npm run build:single`), which `scripts\build.ps1`
 * embeds in the plugin. The normal `npm run build` (`vite.config.ts`, `dist/`)
 * is a separate output for checking in a browser.
 */
export default defineConfig({
  base: "./",
  plugins: [react(), viteSingleFile()],
  build: {
    outDir: "dist-single",
    // A single HTML file has no benefit from chunk splitting, and
    // `viteSingleFile`'s recommended config already disables it — being
    // explicit here too so this file stays correct even if that default
    // ever changes upstream.
    cssCodeSplit: false,
  },
});
