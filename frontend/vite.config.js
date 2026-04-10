import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
export default defineConfig({
    plugins: [react()],
    resolve: {
        alias: {
            "@": path.resolve(__dirname, "./src"),
        },
    },
    server: {
        port: 5173,
        host: true,
        strictPort: true,
        proxy: {
            "/api": {
                target: "http://localhost:8000",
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
