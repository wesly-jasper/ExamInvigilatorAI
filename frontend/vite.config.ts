import { defineConfig, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";

// The FastAPI backend is proxied under /api for `vite dev` and `vite preview` only.
// Deployed builds must set VITE_API_URL (see .env.example).
const backendProxy: Record<string, ProxyOptions> = {
  "/api": { target: "http://127.0.0.1:8000", changeOrigin: true },
};

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: { host: "::", port: 8080, proxy: backendProxy },
  preview: { port: 8080, proxy: backendProxy },
});
