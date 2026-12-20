import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/pilot-api": {
        target: "http://127.0.0.1:8766",
        rewrite: (path) => path.replace(/^\/pilot-api/, "/api"),
      },
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/pilot-api": {
        target: "http://127.0.0.1:8766",
        rewrite: (path) => path.replace(/^\/pilot-api/, "/api"),
      },
    },
  },
});
