import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Clock, MessageSquareOff, Phone, PhoneIncoming, PhoneOff, Smartphone } from 'lucide-react'
import { API } from './api'
import PatientPortal from './PatientPortal'
import type { CallbackSession } from './PatientPortal'
import { SMS_DEMO_ONLY, formatCountdown, ringSecondsLeft } from './callbackLogic.ts'
import './PatientCallbackConsole.css'

type DemoNumber = { number: string; label: string }
type IncomingCall = { id: string; caller: string; patient_name: string; number_masked: string; attempt: number; ring_seconds_left: number }

type UpcomingRetry = { id: string; attempt: number; scheduled_for: string; seconds_left: number; status: string }
type LastOutcome = { status: string; attempt: number; ended_at?: string | null; sms_status?: string | null }

const POLL_MS = 2000
const RING_SECONDS = 30
const PHONE_KEY = 'aiera-callback-phone-number'

const readStoredNumber = () => {
  try { return window.localStorage.getItem(PHONE_KEY) || '' } catch { return '' }
}

export default function PatientCallbackConsole() {
  const [numbers, setNumbers] = useState<DemoNumber[]>([])
  const [phoneNumber, setPhoneNumber] = useState('')
  const [incoming, setIncoming] = useState<IncomingCall | null>(null)
  const [ringStartedAt, setRingStartedAt] = useState(0)
  const [tick, setTick] = useState(Date.now())
  const [upcoming, setUpcoming] = useState<{ info: UpcomingRetry; receivedAt: number } | null>(null)
  const [last, setLast] = useState<LastOutcome | null>(null)
  const [session, setSession] = useState<CallbackSession | null>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [online, setOnline] = useState(true)
  const [soundReady, setSoundReady] = useState(false)
  const audioRef = useRef<AudioContext | null>(null)
  const incomingRef = useRef<IncomingCall | null>(null)
  incomingRef.current = incoming

  // The simulated phone: which registered number this tab is "carrying". Demo numbers come from the backend config.
  useEffect(() => {
    let active = true
    fetch(`${API}/patient/call/demo-numbers`)
      .then(response => response.ok ? response.json() : [])
      .then((list: DemoNumber[]) => {
        if (!active || !Array.isArray(list)) return
        setNumbers(list)
        const requested = new URLSearchParams(window.location.search).get('number') || readStoredNumber()
        setPhoneNumber(requested || list[0]?.number || '')
      })
      .catch(() => { if (active) setOnline(false) })
    return () => { active = false }
  }, [])

  const chooseNumber = (value: string) => {
    setPhoneNumber(value)
    setIncoming(null)
    setUpcoming(null)
    setLast(null)
    setNotice('')
    try { window.localStorage.setItem(PHONE_KEY, value) } catch { /* storage unavailable */ }
  }

  // Poll the backend for a call addressed to this number. Shared backend state: no real telephony.
  useEffect(() => {
    if (!phoneNumber || session) return
    let active = true
    const poll = async () => {
      try {
        const response = await fetch(`${API}/callbacks/incoming?number=${encodeURIComponent(phoneNumber)}`)
        if (!response.ok) throw new Error('poll failed')
        const data = await response.json()
        if (!active) return
        setOnline(true)
        const call: IncomingCall | undefined = data.incoming?.[0]
        setUpcoming(data.upcoming ? { info: data.upcoming, receivedAt: Date.now() } : null)
        setLast(data.last ?? null)
        if (call) {
          if (incomingRef.current?.id !== call.id) {
            setRingStartedAt(Date.now() - (RING_SECONDS - call.ring_seconds_left) * 1000)
            setNotice('')
          }
          setIncoming(call)
        } else if (incomingRef.current) {
          setNotice('Missed call from Aiera Care.')
          setIncoming(null)
        }
      } catch {
        if (active) setOnline(false)
      }
    }
    void poll()
    const timer = window.setInterval(poll, POLL_MS)
    return () => { active = false; window.clearInterval(timer) }
  }, [phoneNumber, session])

  // Browsers only allow sound after a gesture: unlock the ringtone on the first tap or key press.
  useEffect(() => {
    const unlock = () => {
      if (!audioRef.current) {
        const Context = window.AudioContext || (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
        if (Context) audioRef.current = new Context()
      }
      void audioRef.current?.resume().then(() => setSoundReady(audioRef.current?.state === 'running'))
    }
    window.addEventListener('pointerdown', unlock)
    window.addEventListener('keydown', unlock)
    return () => {
      window.removeEventListener('pointerdown', unlock)
      window.removeEventListener('keydown', unlock)
    }
  }, [])

  // Tick once a second while a retry countdown is showing.
  useEffect(() => {
    if (!upcoming) return
    const clock = window.setInterval(() => setTick(Date.now()), 1000)
    return () => window.clearInterval(clock)
  }, [upcoming?.info.id])

  // Ringtone, countdown and a flashing tab title while the phone rings.
  useEffect(() => {
    if (!incoming) return
    const originalTitle = document.title
    const ring = () => {
      const context = audioRef.current
      if (!context || context.state !== 'running') return
      const gain = context.createGain()
      gain.gain.setValueAtTime(0.09, context.currentTime)
      gain.gain.exponentialRampToValueAtTime(0.001, context.currentTime + 1.05)
      gain.connect(context.destination)
      for (const frequency of [440, 480]) {
        const oscillator = context.createOscillator()
        oscillator.frequency.value = frequency
        oscillator.connect(gain)
        oscillator.start()
        oscillator.stop(context.currentTime + 1.05)
      }
    }
    ring()
    const ringTimer = window.setInterval(ring, 2000)
    const clock = window.setInterval(() => setTick(Date.now()), 500)
    let flash = false
    const titleTimer = window.setInterval(() => {
      flash = !flash
      document.title = flash ? '📞 Incoming call – Aiera Care' : originalTitle
    }, 900)
    return () => {
      window.clearInterval(ringTimer)
      window.clearInterval(clock)
      window.clearInterval(titleTimer)
      document.title = originalTitle
    }
  }, [incoming?.id])

  const accept = async () => {
    if (!incoming || busy) return
    setBusy(true)
    setNotice('')
    try {
      const response = await fetch(`${API}/callbacks/${encodeURIComponent(incoming.id)}/accept`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ number: phoneNumber }),
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(response.status === 409 ? 'This call is no longer available.' : data.detail || 'The call could not be answered.')
      setIncoming(null)
      setSession({
        id: data.callback_id,
        callToken: data.call_token,
        conversationId: data.conversation_id,
        greetingParts: data.greeting_parts,
        tone: data.tone === 'urgent' ? 'urgent' : 'calm',
        onFinished: () => { setSession(null); setNotice('The last call has ended. This phone is ready for the next one.') },
      })
    } catch (reason) {
      setIncoming(null)
      setNotice(reason instanceof Error ? reason.message : 'The call could not be answered.')
    } finally {
      setBusy(false)
    }
  }

  const decline = async () => {
    if (!incoming || busy) return
    setBusy(true)
    try {
      await fetch(`${API}/callbacks/${encodeURIComponent(incoming.id)}/decline`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ number: phoneNumber }),
      })
      setNotice('Call declined.')
    } catch {
      setNotice('The call could not be declined; it will stop ringing on its own.')
    } finally {
      setIncoming(null)
      setBusy(false)
    }
  }

  if (session) return <PatientPortal callback={session} />

  const secondsLeft = incoming ? ringSecondsLeft(ringStartedAt, tick, RING_SECONDS) : 0
  const retryLeft = upcoming ? Math.max(0, upcoming.info.seconds_left - Math.floor((tick - upcoming.receivedAt) / 1000)) : 0
  return <main className="patient-portal cbc-page">
    <section className={`phone-call cbc-phone ${incoming ? 'cbc-ringing' : ''}`} aria-label="Patient Callback Console">
      {incoming ? <div className="cbc-incoming" role="alertdialog" aria-label={`Incoming call from ${incoming.caller}`} aria-live="assertive">
        <p className="cbc-eyebrow">INCOMING CALL · SIMULATED</p>
        <div className="cbc-avatar cbc-avatar-ring" aria-hidden="true"><span>A</span></div>
        <h1>{incoming.caller}</h1>
        <p className="cbc-calling">Calling <b>{incoming.patient_name}</b></p>
        <p className="cbc-sub">Registered mobile {incoming.number_masked}{incoming.attempt > 1 ? ` · attempt ${incoming.attempt}` : ''}</p>
        <p className="cbc-countdown" role="timer">Ringing · {secondsLeft}s</p>
        {!soundReady && <p className="cbc-sound-hint">Tap anywhere once to enable the ringtone.</p>}
        <div className="cbc-actions">
          <button type="button" className="cbc-decline" onClick={decline} disabled={busy} aria-label="Decline call"><PhoneOff /><span>Decline</span></button>
          <button type="button" className="cbc-accept" onClick={accept} disabled={busy} aria-label="Accept call" autoFocus><Phone /><span>{busy ? 'Connecting…' : 'Accept'}</span></button>
        </div>
      </div> : <>
        <header className="phone-call-header cbc-header">
          <a href="/hospital" aria-label="Back to portal selection" className="phone-back"><ArrowLeft /></a>
          <img src="/logo1-cropped.png" alt="" />
          <div className="phone-brand-title"><b>Patient Callback Console</b><span>Simulated phone</span></div>
        </header>
        <div className="cbc-standby">
          <div className="cbc-avatar cbc-avatar-idle" aria-hidden="true"><Smartphone /></div>
          <h1>Waiting for a call</h1>
          <p className={`cbc-live ${online ? '' : 'cbc-offline'}`} role="status">
            <span className="cbc-dot" />{online ? 'Listening for Aiera Care callbacks' : 'Cannot reach Aiera Care. Retrying…'}
          </p>
          <label className="cbc-number">
            <span>This phone's registered number <em>(simulated)</em></span>
            <select value={phoneNumber} onChange={event => chooseNumber(event.target.value)} aria-label="Simulated phone number">
              {numbers.map(item => <option key={item.number} value={item.number}>{item.number} · {item.label}</option>)}
            </select>
          </label>
          {upcoming && <section className="cbc-status cbc-status-retry" aria-label="Callback status">
            <p className="cbc-status-head"><Clock /> Callback status: <b>Retry scheduled</b></p>
            <p className="cbc-status-clock" role="timer" aria-live="off">{retryLeft > 0 ? formatCountdown(retryLeft) : 'Calling now…'}</p>
            <p className="cbc-status-sub">Aiera Care could not reach you. It will call again automatically at {new Date(upcoming.info.scheduled_for).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}. This is the only retry.</p>
          </section>}
          {!upcoming && last?.status === 'Not Answered' && <section className="cbc-status cbc-status-missed" aria-label="Callback status">
            <p className="cbc-status-head"><MessageSquareOff /> Callback status: <b>Not Answered</b></p>
            <p className="cbc-status-sub">Both calls from Aiera Care went unanswered, so no more calls will be placed.</p>
            <p className="cbc-status-sms">{last.sms_status === SMS_DEMO_ONLY ? SMS_DEMO_ONLY : last.sms_status || 'SMS notification pending'}</p>
          </section>}
          {notice && <p className="cbc-notice" role="status"><PhoneIncoming /> {notice}</p>}
          <p className="cbc-explain">Keep this tab open. When a doctor saves a response to your phone query, this phone rings automatically.</p>
          <p className="cbc-demo">Demo only: this is a simulated call between the Doctor Console and this tab. No real phone call is placed.</p>
        </div>
      </>}
    </section>
  </main>
}
