import { useEffect, useRef, useState } from 'react'
import { NavLink } from 'react-router-dom'
import { PhoneCall } from 'lucide-react'
import { api } from './api'
import { ChatTranscript } from './EscalationParts'
import type { TranscriptMessage } from './EscalationParts'
import { SMS_DEMO_ONLY, callbackTime, callbackTimeline, callbackTone, formatCountdown, outcomeSummary, verificationLabel } from './callbackLogic.ts'
import type { CallbackSummary } from './callbackLogic.ts'

type CallbackRecord = CallbackSummary & { transcript: Array<{ id: number; speaker: string; text: string; timestamp: string }> }
type CallbackHistory = {
  callbacks: CallbackRecord[]
  follow_up_tickets: Array<{ id: string; status: string; question: string }>
  can_retry: boolean
  retry_reason: string
  response_changed: boolean
  can_call_now?: boolean
  sms_preview?: string
}

export function CallbackBadge({ status }: { status: string }) {
  return <span className={`cb-badge cb-${callbackTone(status)}`}>{status}</span>
}

/** Callback status, verification, delivery, acknowledgement, transcript and a controlled retry for one phone escalation. */
export default function CallbackPanel({ ticket, token, canAct, onTicketChanged }: {
  ticket: { id: string; response_at?: string | null; callback?: { status: string } | null }
  token: string
  canAct: boolean
  onTicketChanged: () => void
}) {
  const [history, setHistory] = useState<CallbackHistory | null>(null)
  const [error, setError] = useState('')
  const [retrying, setRetrying] = useState(false)
  const [smsBusy, setSmsBusy] = useState(false)
  const [clock, setClock] = useState(Date.now())
  const loadedAt = useRef(Date.now())
  const lastStatus = useRef('')
  const latest = history?.callbacks[0]
  const active = Boolean(latest?.active)

  const load = () => api(`/tickets/${encodeURIComponent(ticket.id)}/callbacks`, token)
    .then((result: CallbackHistory) => { loadedAt.current = Date.now(); setHistory(result); setError('') })
    .catch(reason => setError(reason instanceof Error ? reason.message : 'The callback history could not be loaded.'))

  useEffect(() => { void load() }, [ticket.id, ticket.response_at, ticket.callback?.status, token])

  // While a call is ringing or in progress, keep the doctor's view live. After a call ends, keep
  // refreshing until the retry cooldown is over so the Retry button enables itself.
  const coolingDown = Boolean(history && !history.can_retry && history.retry_reason.startsWith('Please wait'))
  useEffect(() => {
    if (!active && !coolingDown) return
    const timer = window.setInterval(() => { void load() }, active ? 3000 : 2000)
    return () => window.clearInterval(timer)
  }, [active, coolingDown, ticket.id, token])

  useEffect(() => {
    if (!latest) return
    if (lastStatus.current && lastStatus.current !== latest.status) onTicketChanged()
    lastStatus.current = latest.status
  }, [latest?.status])

  // A second-by-second clock for the retry countdown.
  const scheduled = latest?.status === 'Scheduled'
  useEffect(() => {
    if (!scheduled) return
    const timer = window.setInterval(() => setClock(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [scheduled])
  const retryLeft = scheduled && latest?.seconds_until_retry != null
    ? Math.max(0, latest.seconds_until_retry - Math.floor((clock - loadedAt.current) / 1000)) : 0

  const post = async (path: string, failure: string, setBusy: (value: boolean) => void) => {
    setBusy(true)
    setError('')
    try {
      await api(`/tickets/${encodeURIComponent(ticket.id)}/callback/${path}`, token, { method: 'POST' })
      await load()
      onTicketChanged()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : failure)
    } finally {
      setBusy(false)
    }
  }
  const callNow = () => post('call-now', 'The scheduled retry could not be started.', setRetrying)
  const requestSms = () => post('sms', 'The SMS follow-up could not be recorded.', setSmsBusy)

  const retry = async () => {
    setRetrying(true)
    setError('')
    try {
      await api(`/tickets/${encodeURIComponent(ticket.id)}/callback/retry`, token, { method: 'POST' })
      await load()
      onTicketChanged()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The callback could not be retried.')
    } finally {
      setRetrying(false)
    }
  }

  const transcript: TranscriptMessage[] = (latest?.transcript ?? []).map(message => ({
    id: message.id, speaker: message.speaker, text: message.text, timestamp: message.timestamp,
  }))
  const earlier = history?.callbacks.slice(1) ?? []

  return <section className="panel cb-panel" aria-label="Patient callback">
    <div className="panel-head cb-head">
      <div>
        <h3><PhoneCall /> Patient callback</h3>
        <p>Simulated call to the patient's registered mobile, answered in the Patient Callback Console. No real phone call is placed.</p>
      </div>
      {latest && <CallbackBadge status={latest.status} />}
    </div>

    {!history && !error && <div className="loading" role="status">Loading callback…</div>}
    {error && <p className="form-error" role="alert">{error}</p>}
    {history && !latest && <p className="cb-empty">No callback has been placed. Saving a response calls the patient automatically.</p>}

    {latest && <>
      <div className="cb-grid">
        <dl className="cb-facts">
          <div><dt>Attempt</dt><dd>{latest.attempt} of {Math.max(3, history?.callbacks.length ?? 1)}</dd></div>
          <div><dt>Registered number</dt><dd>{latest.number_masked}</dd></div>
          <div><dt>Patient ID check</dt><dd>{verificationLabel(latest)}</dd></div>
          <div><dt>Response delivered</dt><dd>{latest.delivered_at ? `Yes · ${callbackTime(latest.delivered_at)}` : 'Not yet'}</dd></div>
          <div><dt>Patient acknowledged</dt><dd>{latest.acknowledged_at ? `Yes · ${callbackTime(latest.acknowledged_at)}` : 'No'}</dd></div>
          {latest.failure_reason && <div className="cb-wide"><dt>Reason</dt><dd>{latest.failure_reason}</dd></div>}
        </dl>
        <ol className="cb-timeline" aria-label="Callback timeline">
          {callbackTimeline(latest).map(step => <li key={step.label}><span>{step.label}</span><time>{step.time}</time></li>)}
        </ol>
      </div>

      {outcomeSummary(latest) && <p className="cb-outcome" role="status">{outcomeSummary(latest)}</p>}

      {scheduled && <div className="cb-schedule" role="status">
        <span>Automatic retry in</span>
        <b role="timer" aria-live="off">{retryLeft > 0 ? formatCountdown(retryLeft) : 'due now'}</b>
        <span>at {callbackTime(latest.scheduled_for)} · attempt {latest.attempt}, the only automatic retry</span>
        {canAct && history?.can_call_now && <button type="button" className="secondary" disabled={retrying} onClick={() => void callNow()}>{retrying ? 'Calling…' : 'Call now'}</button>}
      </div>}

      {latest.status === 'Not Answered' && <div className="cb-sms">
        <h4>SMS follow-up (simulated)</h4>
        <p><span className="cb-sms-status">{latest.sms_status === SMS_DEMO_ONLY ? SMS_DEMO_ONLY : latest.sms_status || 'SMS notification pending'}</span></p>
        {history?.sms_preview && <p className="cb-sms-preview">{history.sms_preview}</p>}
        <p>Demo only: no SMS is sent and no real call is placed. The message above shows what would be sent, with no medical details.</p>
        {canAct && latest.sms_status !== SMS_DEMO_ONLY && <button type="button" className="secondary" disabled={smsBusy} onClick={() => void requestSms()}>{smsBusy ? 'Recording…' : 'Send SMS follow-up (demo)'}</button>}
      </div>}

      {history && history.follow_up_tickets.length > 0 && <div className="cb-followups">
        <b>New questions raised on this call</b>
        {history.follow_up_tickets.map(item => <NavLink key={item.id} className="clinical-table-link" to={`/hospital/tickets/${encodeURIComponent(item.id)}`}>{item.id} · {item.question} <span className="esc-status esc-status-open">{item.status}</span></NavLink>)}
      </div>}

      {canAct && <div className="cb-retry">
        <button type="button" className="secondary" disabled={!history?.can_retry || retrying} onClick={() => void retry()}>
          {retrying ? 'Calling…' : active ? 'Call in progress' : 'Retry callback'}
        </button>
        <small>{history?.can_retry ? history.retry_reason : history?.retry_reason}</small>
      </div>}

      <h4 className="cb-subhead">Call transcript</h4>
      <ChatTranscript messages={transcript} initialVisible={6} maxHeight="320px" empty={active && !transcript.length ? 'The call has not been answered yet.' : 'No conversation was recorded for this attempt.'} />

      {earlier.length > 0 && <details className="cb-earlier">
        <summary>Earlier attempts ({earlier.length})</summary>
        <ul>{earlier.map(item => <li key={item.id}><CallbackBadge status={item.status} /> Attempt {item.attempt} · {callbackTime(item.created_at)}{item.failure_reason ? ` · ${item.failure_reason}` : ''}</li>)}</ul>
      </details>}
      {history && history.callbacks.length > 1 && <>
        <h4 className="cb-subhead">All call attempts</h4>
        <ul className="cb-attempts" aria-label="Call attempts">
          {[...history.callbacks].reverse().map(item => <li key={`a-${item.id}`}>
            <CallbackBadge status={item.status} />
            <span>Attempt {item.attempt} · {item.trigger === 'automatic retry' ? 'automatic retry' : item.trigger === 'manual retry' ? 'manual retry' : 'first call'}</span>
            <span>{[callbackTime(item.scheduled_for) && `due ${callbackTime(item.scheduled_for)}`, callbackTime(item.ringing_at) && `rang ${callbackTime(item.ringing_at)}`, callbackTime(item.ended_at) && `ended ${callbackTime(item.ended_at)}`].filter(Boolean).join(' · ')}</span>
          </li>)}
        </ul>
      </>}
    </>}
  </section>
}
