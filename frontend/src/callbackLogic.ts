// Pure logic for the simulated doctor-to-patient callback (no React), unit tested with `npm test`.

export const CALLBACK_STATUSES = ['Pending', 'Scheduled', 'Ringing', 'Accepted', 'Declined', 'No Answer', 'Not Answered', 'Completed', 'Failed'] as const
export type CallbackStatus = typeof CALLBACK_STATUSES[number]

export type CallbackSummary = {
  id: string
  status: CallbackStatus
  attempt: number
  attempts_total?: number
  number_masked: string
  created_at?: string | null
  ringing_at?: string | null
  answered_at?: string | null
  ended_at?: string | null
  verification_result: string
  verification_attempts: number
  delivered_at?: string | null
  acknowledged_at?: string | null
  failure_reason?: string | null
  trigger?: string
  scheduled_for?: string | null
  seconds_until_retry?: number | null
  sms_status?: string | null
  sms_updated_at?: string | null
  can_call_now?: boolean
  active: boolean
  can_retry?: boolean
  retry_reason?: string
  response_changed?: boolean
}

export const isActiveCallback = (status: string) => ['Pending', 'Scheduled', 'Ringing', 'Accepted'].includes(status)

// One tone per outcome so the badge colour tells the doctor what happened at a glance.
export const callbackTone = (status: string): 'live' | 'done' | 'bad' | 'muted' =>
  isActiveCallback(status) ? 'live' : status === 'Completed' ? 'done' : status === 'Failed' || status === 'Not Answered' ? 'bad' : 'muted'

// "2026-11-30T15:04:05" -> "15:04"
export const callbackTime = (value?: string | null) => {
  if (!value) return ''
  const match = value.match(/T(\d{2}:\d{2})/) || value.match(/(\d{1,2}:\d{2})/)
  return match ? match[1] : value
}

export const callbackTimeline = (callback: CallbackSummary) => [
  { label: 'Requested', time: callbackTime(callback.created_at) },
  { label: callback.status === 'Scheduled' ? 'Retry due' : 'Retry was due', time: callback.trigger === 'automatic retry' ? callbackTime(callback.scheduled_for) : '' },
  { label: 'Ringing', time: callbackTime(callback.ringing_at) },
  { label: 'Answered', time: callbackTime(callback.answered_at) },
  { label: callback.status === 'Completed' ? 'Completed' : 'Ended', time: callbackTime(callback.ended_at) },
].filter(step => step.time)

export const verificationLabel = (callback: Pick<CallbackSummary, 'verification_result' | 'verification_attempts'>) => {
  const attempts = callback.verification_attempts
  switch (callback.verification_result) {
    case 'Verified': return `Verified${attempts > 1 ? ` (attempt ${attempts})` : ''}`
    case 'Locked': return `Not verified · locked after ${attempts} attempts`
    case 'Failed': return 'Not verified'
    default: return attempts ? `In progress (${attempts} attempt${attempts === 1 ? '' : 's'})` : 'Not started'
  }
}

// The patient saying they have nothing else to ask ("no", "that's all", "thank you"). Mirrors the backend rule.
export const isCallbackClosing = (value: string) => {
  const phrase = value.toLowerCase().replace(/'/g, '').replace(/[^a-z\s]/g, ' ').replace(/\s+/g, ' ').trim()
  return /^(?:no|nope|nah|no thanks|no thank you|nothing|nothing else|not really|that is all|thats all|thats it|that is it|im good|i am good|im fine|i am fine|all good|okay thanks|ok thanks|thanks|thank you|thank you so much|okay thank you|ok thank you|no that is all|no thats all|no i dont|no i do not)(?: (?:doctor|bye|goodbye))?$/.test(phrase)
}

export const ringSecondsLeft = (startedAtMs: number, nowMs: number, totalSeconds: number) =>
  Math.max(0, totalSeconds - Math.floor((nowMs - startedAtMs) / 1000))

// 1800 -> "30:00"; 3725 -> "1:02:05"
export const formatCountdown = (totalSeconds: number) => {
  const seconds = Math.max(0, Math.floor(totalSeconds))
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const rest = String(seconds % 60).padStart(2, '0')
  return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${rest}` : `${String(minutes).padStart(2, '0')}:${rest}`
}

export const SMS_PENDING = 'SMS notification pending'
export const SMS_DEMO_ONLY = 'SMS not sent \u2014 demo only'

export const outcomeSummary = (callback: Pick<CallbackSummary, 'status' | 'attempt' | 'trigger'>) => {
  if (callback.status === 'Scheduled') return 'First call unanswered. One automatic retry is scheduled.'
  if (callback.status === 'Not Answered') return 'Neither call was answered.'
  if (callback.status === 'No Answer') return callback.trigger === 'automatic retry' ? 'The retry was not answered.' : 'The call was not answered.'
  return ''
}
