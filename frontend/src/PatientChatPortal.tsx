import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { ArrowLeft, MessageSquare, Send } from 'lucide-react'
import { api, API } from './api'
import './PatientChatPortal.css'

type ChatPatient = { id: string; name: string; op_id: string }

const isPhoneTicket = (ticket: any) => ticket?.source === 'PHONE CALL'
const hasUnreadResponse = (ticket: any) => Boolean(ticket?.doctor_response?.trim()) && ticket?.response_state !== 'delivered'
const ticketTitle = (ticket: any) => isPhoneTicket(ticket)
  ? `Phone question: ${String(ticket.question || '').slice(0, 70)}${String(ticket.question || '').length > 70 ? '…' : ''}`
  : String(ticket?.reason || '').replace('Patient chat query: ', '')

export default function PatientChatPortal() {
  const [identifier, setIdentifier] = useState('')
  const [spokenName, setSpokenName] = useState('')
  const [consent, setConsent] = useState(false)
  const [token, setToken] = useState('')
  const [patient, setPatient] = useState<ChatPatient | null>(null)
  const [tickets, setTickets] = useState<any[]>([])
  const [selected, setSelected] = useState<any>(null)
  const [messages, setMessages] = useState<any[]>([])
  const [subject, setSubject] = useState('')
  const [message, setMessage] = useState('')
  const [reply, setReply] = useState('')
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [creating, setCreating] = useState(false)

  const verify = async (event: FormEvent) => {
    event.preventDefault()
    setError('')
    setSuccess('')
    try {
      const response = await fetch(`${API}/patient/verify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patient_identifier: identifier, spoken_name: spokenName, consent, channel: 'chat' }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Patient identity could not be verified.')
      setToken(result.token)
      setPatient(result.patient)
      await loadTickets(result.token)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Patient identity could not be verified.')
    }
  }

  const loadTickets = async (sessionToken = token) => {
    if (!sessionToken) return
    try {
      setTickets(await api('/patient/tickets', sessionToken))
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Your chat requests could not be loaded.')
    }
  }

  useEffect(() => {
    if (!selected?.id || !token) return
    api(`/patient/tickets/${encodeURIComponent(selected.id)}`, token)
      .then(async result => {
        setMessages(result.messages)
        if (hasUnreadResponse(result.ticket)) {
          // The patient is reading the doctor's response now: record it as received.
          try {
            const acknowledged = await api(`/patient/tickets/${encodeURIComponent(selected.id)}/acknowledge`, token, { method: 'POST' })
            setSelected(acknowledged.ticket)
            await loadTickets()
            return
          } catch { /* the response is still shown; delivery will be recorded on the next view */ }
        }
        setSelected(result.ticket)
      })
      .catch(reason => setError(reason instanceof Error ? reason.message : 'This chat could not be loaded.'))
  }, [selected?.id, token])

  const openTicket = (ticket: any) => {
    setSelected(ticket)
    setSuccess('')
  }

  const createTicket = async (event: FormEvent) => {
    event.preventDefault()
    if (!subject.trim() || !message.trim()) return
    setCreating(true)
    setError('')
    setSuccess('')
    try {
      const created = await api('/patient/tickets', token, {
        method: 'POST',
        body: JSON.stringify({ subject: subject.trim(), message: message.trim(), priority: 'Medium' }),
      })
      setSubject('')
      setMessage('')
      setSelected(created)
      setSuccess('Your question was sent to the care team.')
      await loadTickets()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The chat request could not be sent.')
    } finally {
      setCreating(false)
    }
  }

  const sendReply = async (event: FormEvent) => {
    event.preventDefault()
    if (!selected?.id || !reply.trim()) return
    setError('')
    try {
      await api(`/patient/tickets/${encodeURIComponent(selected.id)}/messages`, token, {
        method: 'POST',
        body: JSON.stringify({ text: reply.trim() }),
      })
      setReply('')
      setSuccess('Your follow-up message was sent.')
      const detail = await api(`/patient/tickets/${encodeURIComponent(selected.id)}`, token)
      setSelected(detail.ticket)
      setMessages(detail.messages)
      await loadTickets()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The reply could not be sent.')
    }
  }

  if (!patient) return <main className="patient-chat-page">
    <section className="patient-chat-shell">
      <header><div className="patient-chat-brand"><a href="/hospital" aria-label="Back to portal selection"><ArrowLeft /></a><img className="patient-chat-brand-logo" src="/logo1-cropped.png" alt="" /><b>Aiera Care</b></div><a href="/patient">Voice call</a></header>
      <form className="patient-chat-verify" onSubmit={verify}>
        <div className="chat-avatar"><MessageSquare /></div>
        <p>PATIENT CHAT</p>
        <h1>Contact your care team</h1>
        <label>Patient ID or OP ID<input value={identifier} onChange={event => setIdentifier(event.target.value)} placeholder="Enter your registered Patient ID or OP ID" required /></label>
        <label>Registered name<input value={spokenName} onChange={event => setSpokenName(event.target.value)} placeholder="Speak or type your full name" required /></label>
        <label className="patient-chat-consent"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} />I consent to this simulated patient chat using my patient record.</label>
        {error && <p className="patient-chat-error" role="alert">{error}</p>}
        <button type="submit" disabled={!identifier.trim() || !spokenName.trim() || !consent}>Verify and continue</button>
      </form>
    </section>
  </main>

  return <main className="patient-chat-page">
    <section className="patient-chat-shell">
      <header><div className="patient-chat-brand"><a href="/hospital" aria-label="Back to portal selection"><ArrowLeft /></a><img className="patient-chat-brand-logo" src="/logo1-cropped.png" alt="" /><b>Aiera Care</b></div><a href="/patient"><ArrowLeft /> Voice call</a></header>
      <div className="patient-chat-layout">
        <aside className="patient-chat-sidebar">
          <div className="patient-chat-who"><b>{patient.name}</b><span>{patient.id} · {patient.op_id}</span></div>
          <form className="patient-chat-compose" onSubmit={createTicket}>
            <h2>New question</h2>
            <input value={subject} onChange={event => setSubject(event.target.value)} placeholder="Subject" maxLength={180} required />
            <textarea value={message} onChange={event => setMessage(event.target.value)} placeholder="What would you like to ask the doctor?" maxLength={2000} rows={4} required />
            <button type="submit" disabled={creating || !subject.trim() || !message.trim()}>{creating ? 'Sending...' : 'Send to care team'}</button>
          </form>
          <div className="patient-chat-list">
            <h3>Your requests</h3>
            {tickets.map(ticket => <button key={ticket.id} className={selected?.id === ticket.id ? 'chat-ticket active' : 'chat-ticket'} onClick={() => openTicket(ticket)}>
              <b>{ticketTitle(ticket)}</b>
              <span>{hasUnreadResponse(ticket) ? 'New doctor response' : ticket.status}</span>
              <small>{ticket.id} · {ticket.created}</small>
            </button>)}
            {tickets.length === 0 && <p>No requests yet.</p>}
          </div>
        </aside>
        <section className="patient-chat-thread">
          {selected ? <>
            <header><div><h2>{ticketTitle(selected)}</h2><p>{selected.id} · {selected.status}{isPhoneTicket(selected) ? ' · from your phone call' : ''}</p></div><span className={`chat-status ${selected.priority.toLowerCase()}`}>{selected.priority}</span></header>
            <div className="patient-chat-messages" aria-live="polite">
              {messages.map((item: any) => <div key={item.id} className={item.speaker === 'Patient' ? 'chat-message patient' : 'chat-message doctor'}><b>{item.speaker}</b><p>{item.text}</p><small>{item.timestamp}</small></div>)}
            </div>
            {isPhoneTicket(selected) ? <p className="chat-closed">This question came from your phone call. For anything else, send a new question or call Aiera Care again.</p> : selected.status !== 'Closed' ? <form className="patient-chat-reply" onSubmit={sendReply}>
              <input value={reply} onChange={event => setReply(event.target.value)} placeholder="Write a follow-up..." maxLength={2000} />
              <button type="submit" disabled={!reply.trim()} aria-label="Send reply"><Send /></button>
            </form> : <p className="chat-closed">This request is closed. Submit a new question if you need further help.</p>}
          </> : <div className="chat-empty"><MessageSquare /><h2>Select a request</h2><p>Choose a previous question or create a new one for the care team.</p></div>}
          {success && <p className="patient-chat-success" role="status">{success}</p>}
          {error && <p className="patient-chat-error" role="alert">{error}</p>}
        </section>
      </div>
    </section>
  </main>
}
