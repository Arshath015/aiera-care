export const API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8017') + '/api'

export async function api(path: string, token: string, options: RequestInit = {}) {
  const res = await fetch(`${API}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}`, ...options.headers },
  })
  if (!res.ok) {
    const body = await res.json()
    throw new Error(body.detail || 'Request failed')
  }
  return res.json()
}
