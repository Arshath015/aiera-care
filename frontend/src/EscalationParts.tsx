import { useEffect, useRef, useState } from 'react'
import { api } from './api'

import { TICKET_STATUSES, compactTime, statusTone } from './escalationLogic.ts'

export type TranscriptMessage = {
  id: string | number
  speaker: string
  text: string
  timestamp?: string
  kind?: 'response'
}

const sideOf = (message: TranscriptMessage): 'patient' | 'aiera' | 'care' => {
  if (message.speaker === 'Patient') return 'patient'
  if (message.kind === 'response') return 'care'
  if (/^(aiera|aiera care|ai assistant)$/i.test(message.speaker)) return 'aiera'
  return 'care'
}

const isSystemEvent = (message: TranscriptMessage) =>
  message.speaker === 'Patient' && /^(Confirmed|Declined) care-team escalation/i.test(message.text)

type ChatTranscriptProps = {
  messages: TranscriptMessage[]
  initialVisible?: number
  empty?: string
  maxHeight?: string
}

/** WhatsApp-style conversation: patient on the right, Aiera Care on the left, newest at the bottom. */
export function ChatTranscript({ messages, initialVisible = 6, empty = 'No messages were recorded.', maxHeight }: ChatTranscriptProps) {
  const [expanded, setExpanded] = useState(false)
  const scroller = useRef<HTMLDivElement>(null)
  const hidden = expanded ? 0 : Math.max(0, messages.length - initialVisible)
  const visible = hidden ? messages.slice(hidden) : messages

  useEffect(() => {
    // Keep the latest message in view without the reader having to scroll the history.
    const element = scroller.current
    if (element) element.scrollTop = element.scrollHeight
  }, [messages.length, expanded])

  if (!messages.length) return <div className="wa-empty">{empty}</div>
  return <div className="wa-thread" style={maxHeight ? { maxHeight } : undefined}>
    {hidden > 0 && <button type="button" className="wa-earlier" onClick={() => setExpanded(true)}>Show {hidden} earlier message{hidden === 1 ? '' : 's'}</button>}
    {expanded && messages.length > initialVisible && <button type="button" className="wa-earlier" onClick={() => setExpanded(false)}>Show latest only</button>}
    <div className="wa-scroll" ref={scroller} role="log" aria-live="polite" aria-label="Conversation">
      {visible.map(message => {
        if (isSystemEvent(message)) {
          return <div className="wa-event" key={message.id}><span>{message.text}</span><time>{compactTime(message.timestamp)}</time></div>
        }
        const side = sideOf(message)
        return <div className={`wa-row wa-${side}`} key={message.id}>
          <div className="wa-bubble">
            {side !== 'patient' && <b className="wa-name">{message.kind === 'response' ? `Doctor response · ${message.speaker}` : message.speaker}</b>}
            <p>{message.text}</p>
            <time>{compactTime(message.timestamp)}</time>
          </div>
        </div>
      })}
    </div>
  </div>
}

type TicketStatusSelectProps = {
  ticket: { id: string; status: string; archived_at?: string | null }
  token: string
  onChanged?: (updated: any) => void
  disabled?: boolean
}

/** Inline status control. Saves immediately, shows saving/error state, and reverts if the save fails. */
export function TicketStatusSelect({ ticket, token, onChanged, disabled }: TicketStatusSelectProps) {
  const [value, setValue] = useState(ticket.status)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => { setValue(ticket.status) }, [ticket.status])

  const change = async (next: string) => {
    const previous = value
    setValue(next)
    setSaving(true)
    setError('')
    try {
      const updated = await api(`/tickets/${encodeURIComponent(ticket.id)}`, token, { method: 'PATCH', body: JSON.stringify({ status: next }) })
      setValue(updated.status)
      onChanged?.(updated)
    } catch (reason) {
      setValue(previous)
      setError(reason instanceof Error ? reason.message : 'The status could not be saved.')
    } finally {
      setSaving(false)
    }
  }

  const tone = statusTone(value)
  if (ticket.archived_at || disabled) return <span className={`esc-status esc-status-${tone}`}>{value}</span>
  return <span className="esc-status-wrap">
    <select
      className={`esc-status-select esc-status-${tone}`}
      value={value}
      disabled={saving}
      onChange={event => void change(event.target.value)}
      aria-label={`Status for request ${ticket.id}`}
    >
      {TICKET_STATUSES.map(status => <option key={status} value={status}>{status}</option>)}
    </select>
    {saving && <small className="esc-saving" role="status">Saving…</small>}
    {error && <small className="esc-status-error" role="alert">{error}</small>}
  </span>
}

type DeliveryTicket = {
  doctor_response?: string | null
  response_state?: 'none' | 'pending' | 'announced' | 'delivered'
  response_delivered_via?: string | null
  response_delivered_at?: string | null
  response_announce_count?: number | null
}

export function ResponseDelivery({ ticket }: { ticket: DeliveryTicket }) {
  if (!ticket.doctor_response?.trim()) return <span className="esc-delivery esc-delivery-none">No doctor response yet</span>
  if (ticket.response_state === 'delivered') {
    return <span className="esc-delivery esc-delivery-done">Delivered via {ticket.response_delivered_via || 'patient'}{ticket.response_delivered_at ? ` · ${ticket.response_delivered_at}` : ''}</span>
  }
  if (ticket.response_state === 'announced') {
    return <span className="esc-delivery esc-delivery-wait">Announced on a call, not yet heard ({ticket.response_announce_count ?? 1})</span>
  }
  return <span className="esc-delivery esc-delivery-wait">Waiting for the patient · shown in portal and on next call</span>
}
