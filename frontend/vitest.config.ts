// Unit-test config (vitest only — `vite build` / `tauri build` never read this file).
// Reuses the app's Vite config for the "@" alias and keeps two kinds of junk out of
// the test run: macOS AppleDouble `._*` twins (the repo lives on an exFAT volume)
// and the vendored `node_modules-mac/` tree, which ships third-party *.spec.js files.
import { configDefaults, defineConfig, mergeConfig } from "vitest/config";
import viteConfig from "./vite.config";

export default mergeConfig(
  viteConfig,
  defineConfig({
    test: {
      exclude: [...configDefaults.exclude, "**/._*", "**/node_modules-mac/**"],
      setupFiles: "./vitest.setup.ts",
      testTimeout: 30_000,
    },
  }),
);
