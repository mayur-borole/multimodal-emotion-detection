
import axios from 'axios'

// Use Vite environment variables (import.meta.env) in the browser.
// Create a `.env` with `VITE_API_BASE` / `VITE_WS_BASE` to override during dev/build.
const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000'
const WS_BASE = import.meta.env.VITE_WS_BASE || 'ws://127.0.0.1:8000'

// Expose the resolved URLs for debugging in the browser console
export const API_BASE_URL = API_BASE
export const WS_BASE_URL = WS_BASE

console.debug('API_BASE_URL:', API_BASE_URL)
console.debug('WS_BASE_URL:', WS_BASE_URL)

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 10000,
})

export default api
