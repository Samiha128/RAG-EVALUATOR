import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development, the pages come from Vite and /api goes to the backend. The browser
// sees one address, so no CORS setup is needed.
const proxy = { "/api": "http://127.0.0.1:8000" };

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
});
