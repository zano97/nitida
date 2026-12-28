import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import path from "node:path";

const { version } = JSON.parse(readFileSync(path.resolve(__dirname, "package.json"), "utf-8"));

export default defineConfig({
  plugins: [react()],
  define: { "import.meta.env.VITE_APP_VERSION": JSON.stringify(version) },
  // Relative base so built assets load over Tauri's `tauri://` protocol
  // (and still work when the web build is served from a sub-path).
  base: "./",
  // Tauri reads these at build time; keep Vite from clobbering its output.
  clearScreen: false,
  envPrefix: ["VITE_", "TAURI_ENV_"],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    // Not `host: true`: the engine opens any file by its path and asks for no password,
    // so neither it nor this page, which passes requests on to it, may be reached from the network.
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  optimizeDeps: {
    include: ["plotly.js-dist-min", "react-plotly.js"],
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1500,
    rollupOptions: {
      output: {
        manualChunks: {
          plotly: ["plotly.js-dist-min", "react-plotly.js"],
          vendor: ["react", "react-dom", "react-router-dom"],
        },
      },
    },
  },
});
