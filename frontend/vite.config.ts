import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Translation runs entirely in the browser. The Python backend (:8000) is only needed for recording
// mode and the /api/predict fallback; Vite proxies /api to it in development.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180, // 5173 is often taken by other local projects
    host: "127.0.0.1",
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
