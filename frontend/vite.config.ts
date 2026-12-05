import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const backend = process.env.IMAGE_CREATOR_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Same-origin in dev: the browser talks to Vite, which forwards /api to FastAPI.
    proxy: { "/api": { target: backend, changeOrigin: false } },
  },
  test: {
    include: ["src/**/*.test.{ts,tsx}"],
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    restoreMocks: true,
  },
});
