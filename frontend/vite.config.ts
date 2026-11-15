import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the Python backend runs on :8000; Vite proxies API and model requests to it.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180, // 5173 is often taken by other local projects
    host: "127.0.0.1",
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/models": "http://127.0.0.1:8000",
    },
  },
});
