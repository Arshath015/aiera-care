import { formatErrorMessage } from './voiceLogic.ts'

// Local development talks to the API on port 8017. In Docker the build sets VITE_API_URL to an empty string, so the
// browser calls the same origin (/api) and the web server forwards it to the backend.
export const API = (import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8017') + '/api'
export const SESSION_EXPIRED_EVENT = 'aiera:session-expired'

export async function api(path: string, token: string, options: RequestInit = {}) {
  let res: Response
  try {
    res = await fetch(`${API}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}`, ...options.headers },
    })
  } catch (reason) {
    if (reason instanceof TypeError) {
      throw new Error(`Cannot reach the AIERA backend at ${API}. Check that it is running and that the browser can access it.`)
    }
    throw reason
  }
  if (!res.ok) {
    const responseText = await res.text()
    let responseBody: unknown
    try {
      responseBody = JSON.parse(responseText)
    } catch {
      responseBody = responseText
    }
    if (res.status === 401) {
      window.dispatchEvent(new CustomEvent(SESSION_EXPIRED_EVENT, { detail: token }))
    }
    throw new Error(formatErrorMessage(responseBody, `Request failed (${res.status})`))
  }
  return res.json()
}
