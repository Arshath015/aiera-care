// Pure escalation / phone-history logic (no React) so it can be unit tested with `npm test`.

export const TICKET_STATUSES = ['Open', 'Assigned', 'In Review', 'Awaiting Patient', 'Resolved', 'Closed', 'Reopened'] as const
export type PhoneFilter = 'unresolved' | 'resolved' | 'all'

export const isResolvedStatus = (status: string) => status === 'Resolved' || status === 'Closed'

export const statusTone = (status: string): 'done' | 'waiting' | 'reopened' | 'open' =>
  isResolvedStatus(status) ? 'done' : status === 'Awaiting Patient' ? 'waiting' : status === 'Reopened' ? 'reopened' : 'open'

// "10:00:14" -> "10:00"; "2026-11-30 15:00" -> "15:00"; anything else is shown as given.
export const compactTime = (value?: string) => {
  if (!value) return ''
  const match = value.match(/(\d{1,2}:\d{2})(?::\d{2})?(?!.*\d{1,2}:\d{2})/)
  return match ? match[1] : value
}

// A call needs attention while its doctor-review escalation is open; calls that never raised one are settled.
export const phoneCallNeedsAttention = (conversation: { status?: string }, escalation?: { status: string } | null) => {
  if (escalation) return !isResolvedStatus(escalation.status)
  return conversation.status === 'Escalated'
}

export const matchesPhoneFilter = (needsAttention: boolean, filter: PhoneFilter) =>
  filter === 'all' || (filter === 'unresolved') === needsAttention
