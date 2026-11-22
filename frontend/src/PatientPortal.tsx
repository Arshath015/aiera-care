import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { ArrowLeft, Battery, MessageSquare, Mic, MicOff, Phone, PhoneOff, Send, Signal, UserPlus, Video, Volume2, VolumeX, Wifi } from 'lucide-react'
import { api, API } from './api'
import './PatientPortal.css'

type CallPhase = 'idle' | 'verifying' | 'live' | 'ended'
type PatientIdentity = { id: string; name: string; op_id: string }
type TranscriptLine = { speaker: string; text: string; time: string }
type PatientTicket = { id: string; priority: string; status: string }
type CareTeamUpdate = { ticket_id: string; response: string }

export default function PatientPortal() {
  const [phase, setPhase] = useState<CallPhase>('idle')
  const [patientIdentifier, setPatientIdentifier] = useState('')
  const [spokenName, setSpokenName] = useState('')
  const [patient, setPatient] = useState<PatientIdentity | null>(null)
  const [patientToken, setPatientToken] = useState('')
  const [consent, setConsent] = useState(false)
  const [muted, setMuted] = useState(false)
  const [speakerEnabled, setSpeakerEnabled] = useState(true)
  const [keypadOpen, setKeypadOpen] = useState(false)
  const [messages, setMessages] = useState<TranscriptLine[]>([])
  const [text, setText] = useState('')
  const [conversationId, setConversationId] = useState('')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState('')
  const [listening, setListening] = useState(false)
  const [nameListening, setNameListening] = useState(false)
  const [verifyingIdentity, setVerifyingIdentity] = useState(false)
  const [sending, setSending] = useState(false)
  const [lastTicket, setLastTicket] = useState<PatientTicket | null>(null)
  const recognitionRef = useRef<any>(null)
  const mediaRecorderRef = useRef<any>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)

  useEffect(() => {
    if (phase !== 'live') return
    const timer = window.setInterval(() => setSeconds(value => value + 1), 1000)
    return () => window.clearInterval(timer)
  }, [phase])

  const clock = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`
  const timestamp = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

  const speak = async (value: string) => {
    if (!speakerEnabled || !patientToken) return
    try {
      const response = await fetch(`${API}/patient/voice/tts`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${patientToken}`,
        },
        body: JSON.stringify({ text: value, voice: 'af_sarah' }),
      })
      if (!response.ok) throw new Error('Local voice synthesis is unavailable.')
      const blob = await response.blob()
      const url = URL.createObjectURL(blob)
      if (!audioRef.current) audioRef.current = new Audio()
      audioRef.current.src = url
      audioRef.current.onended = () => URL.revokeObjectURL(url)
      await audioRef.current.play()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Aiera Care voice could not be played.')
    }
  }

  const startCall = (event: FormEvent) => {
    event.preventDefault()
    recognitionRef.current?.stop()
    setNameListening(false)
    setError('')
    if (!consent) {
      setError('Please consent to this simulated call before continuing.')
      return
    }
    setPhase('verifying')
    setSpokenName('')
    speak('Thanks for calling AIERA Care. Please say your registered name to confirm your identity.')
  }

  const verifyIdentity = async (name = spokenName) => {
    if (!name.trim() || verifyingIdentity) {
      if (!name.trim()) setError('Please say or type your registered name to continue.')
      return
    }
    setError('')
    setVerifyingIdentity(true)
    try {
      const response = await fetch(`${API}/patient/verify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patient_identifier: patientIdentifier, spoken_name: name.trim(), consent }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Patient identity could not be verified.')
      setPatient(result.patient)
      setPatientToken(result.token)
      setConversationId(result.conversation_id)
      setLastTicket(null)
      const updates = result.care_team_updates ?? []
      setMessages([
        { speaker: 'Aiera Care', text: result.greeting, time: timestamp() },
        ...updates.map((update: CareTeamUpdate) => ({
          speaker: 'Care team',
          text: `Response to request ${update.ticket_id}: ${update.response}`,
          time: timestamp(),
        })),
      ])
      setSeconds(0)
      setPhase('live')
      speak(updates.length ? `${result.greeting} The care team replied: ${updates[0].response}` : result.greeting)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Unable to verify your identity. Please try again.')
    } finally {
      setVerifyingIdentity(false)
    }
  }

  const listenForName = () => {
    if (nameListening) {
      recognitionRef.current?.stop()
      setNameListening(false)
      return
    }
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SpeechRecognition) {
      setError('Speech recognition is unavailable in this browser. Type your registered name to continue.')
      return
    }
    const recognition = new SpeechRecognition()
    recognition.lang = 'en-IN'
    recognition.continuous = false
    recognition.onresult = (event: any) => {
      const recognizedName = event.results[0][0].transcript
      setSpokenName(recognizedName)
      setNameListening(false)
      void verifyIdentity(recognizedName)
    }
    recognition.onerror = () => {
      setNameListening(false)
      setError('Name recognition was unavailable. Check microphone permission or type your registered name.')
    }
    recognition.onend = () => setNameListening(false)
    recognitionRef.current = recognition
    try {
      recognition.start()
      setError('')
      setNameListening(true)
    } catch {
      setNameListening(false)
      setError('The microphone could not start. Check browser permission or type your registered name.')
    }
  }

  const send = async (value = text) => {
    const question = value.trim()
    if (!question || !patientToken || sending) return
    setError('')
    setText('')
    setSending(true)
    setMessages(previous => [...previous, { speaker: 'You', text: question, time: timestamp() }])
    try {
      const result = await api('/patient/voice/session', patientToken, {
        method: 'POST',
        body: JSON.stringify({ text: question, consent, conversation_id: conversationId || undefined, language: 'English' }),
      })
      setConversationId(result.conversation_id)
      setLastTicket(result.ticket ?? null)
      setMessages(previous => [...previous, { speaker: 'AIERA Care', text: result.reply, time: timestamp() }])
      speak(result.reply)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The call could not be completed.')
    } finally {
      setSending(false)
    }
  }

  const toggleMicrophone = () => {
    if (muted) {
      setMuted(false)
      return
    }
    recognitionRef.current?.stop()
    if (mediaRecorderRef.current?.state === 'recording') mediaRecorderRef.current.stop()
    mediaStreamRef.current?.getTracks().forEach(track => track.stop())
    setListening(false)
    setMuted(true)
  }

  const listen = () => {
    if (muted) return
    if (listening) {
      mediaRecorderRef.current?.stop()
      setListening(false)
      return
    }
    const startLocalRecording = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
        mediaStreamRef.current = stream
        const preferred = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/webm', 'audio/mp4']
        const mimeType = preferred.find(type => MediaRecorder.isTypeSupported(type))
        const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
        const chunks: Blob[] = []
        recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
        recorder.onstop = async () => {
          stream.getTracks().forEach(track => track.stop())
          mediaStreamRef.current = null
          setListening(false)
          if (!chunks.length) return
          const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' })
          const form = new FormData()
          form.append('audio', blob, recorder.mimeType?.includes('mp4') ? 'voice.mp4' : recorder.mimeType?.includes('ogg') ? 'voice.ogg' : 'voice.webm')
          setSending(true)
          setError('')
          try {
            const response = await fetch(`${API}/patient/voice/transcribe`, {
              method: 'POST',
              headers: { Authorization: `Bearer ${patientToken}` },
              body: form,
            })
            const result = await response.json()
            if (!response.ok) throw new Error(result.detail || 'Speech could not be recognized.')
            await send(result.text)
          } catch (reason) {
            setError(reason instanceof Error ? reason.message : 'Speech could not be recognized.')
          } finally {
            setSending(false)
          }
        }
        mediaRecorderRef.current = recorder
        recorder.start()
        setListening(true)
      } catch (reason) {
        setListening(false)
        setError(reason instanceof Error ? reason.message : 'Microphone access was unavailable.')
      }
    }
    void startLocalRecording()
  }

  const endCall = () => {
    recognitionRef.current?.stop()
    if (mediaRecorderRef.current?.state === 'recording') mediaRecorderRef.current.stop()
    mediaStreamRef.current?.getTracks().forEach(track => track.stop())
    audioRef.current?.pause()
    setListening(false)
    setPhase('ended')
    if (conversationId && patientToken) {
      void api('/patient/voice/end', patientToken, {
        method: 'POST',
        body: JSON.stringify({ conversation_id: conversationId, duration_seconds: seconds }),
      }).catch(reason => setError(reason instanceof Error ? reason.message : 'Call ended, but its final status could not be saved.'))
    }
  }

  return <main className="patient-portal">
    <section className="iphone-call" aria-label="AIERA Care simulated patient phone call">
      <div className="iphone-status">
        <span>9:41</span>
        <div><Signal /><Wifi /><Battery /></div>
      </div>
      <div className="patient-call-brand"><a className="patient-back-link" href="/hospital" aria-label="Back to portal selection"><ArrowLeft /></a><img className="patient-brand-logo" src="/logo1-cropped.png" alt="" /><span>Aiera Care</span><b>SIMULATED</b></div>

      {phase === 'idle' && <form className="patient-call-idle" onSubmit={startCall}>
        <div className="ios-contact-avatar"><Phone /></div>
        <p className="call-eyebrow">OUTPATIENT SUPPORT</p>
        <h1>Aiera Care</h1>
        <p className="call-subtitle">A voice assistant for your hospital visit</p>
        <label className="patient-id-field">Patient ID or OP ID
          <input value={patientIdentifier} onChange={event => setPatientIdentifier(event.target.value)} placeholder="e.g. 1001 or PAT-1001" autoComplete="off" />
        </label>
        <p className="patient-id-hint">Demo IDs: 1001, PAT-1001, or an OP ID</p>
        <label className="patient-consent"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} /><span>I agree to this simulated call using fictional demo records.</span></label>
        {error && <p className="patient-error" role="alert">{error}</p>}
        <button className="ios-call-button" type="submit" disabled={!patientIdentifier.trim() || !consent} aria-label="Call AIERA Care"><Phone /></button>
        <p className="ios-call-caption">Tap to call</p>
        <a className="patient-chat-portal-link" href="/patient-chat">Open Patient Chat</a>
      </form>}

      {phase === 'verifying' && <form className="patient-verifying" onSubmit={event => { event.preventDefault(); void verifyIdentity() }}>
        <div className="ios-contact-avatar ai">A</div>
        <p className="call-eyebrow">PATIENT VERIFICATION</p>
        <h1>{verifyingIdentity ? 'Verifying' : 'Confirm your name'}</h1>
        <p>Patient ID: {patientIdentifier}</p>
        <label className="patient-name-field">Say your registered full name
          <input value={spokenName} onChange={event => setSpokenName(event.target.value)} placeholder="Speak or type your name" autoComplete="name" disabled={verifyingIdentity} />
        </label>
        <button className={nameListening ? 'name-listen-button listening' : 'name-listen-button'} type="button" onClick={listenForName} disabled={verifyingIdentity} aria-label={nameListening ? 'Stop listening for your name' : 'Speak your registered name'}><Mic />{nameListening ? 'Listening...' : 'Speak your name'}</button>
        {error && <p className="patient-error" role="alert">{error}</p>}
        <button className="verify-name-button" type="submit" disabled={!spokenName.trim() || verifyingIdentity}>{verifyingIdentity ? 'Verifying...' : 'Confirm name and connect'}</button>
        <button className="verification-back" type="button" disabled={verifyingIdentity} onClick={() => { recognitionRef.current?.stop(); setError(''); setNameListening(false); setPhase('idle') }}>Back to patient ID</button>
      </form>}

      {phase === 'live' && <div className="patient-call-live">
        <div className="patient-contact">
          <div className="ios-contact-avatar ai">A</div>
          <h1>Aiera Care</h1>
          <p>{patient?.name} · patient verified</p>
          <span>{clock} <i /> English · simulated call</span>
        </div>
        <div className="ios-controls">
          <button className={muted ? 'ios-control selected' : 'ios-control'} onClick={toggleMicrophone}><span>{muted ? <MicOff /> : <Mic />}</span>{muted ? 'Unmute' : 'Mute'}</button>
          <button className={keypadOpen ? 'ios-control selected' : 'ios-control'} onClick={() => setKeypadOpen(value => !value)}><span className="keypad-icon">⌗</span>Keypad</button>
          <button className={speakerEnabled ? 'ios-control selected' : 'ios-control'} onClick={() => { setSpeakerEnabled(value => { if (value) audioRef.current?.pause(); return !value }) }}><span>{speakerEnabled ? <Volume2 /> : <VolumeX />}</span>Speaker</button>
          <button className="ios-control unavailable" disabled title="Unavailable in simulated calls"><span><UserPlus /></span>Add call</button>
          <button className="ios-control unavailable" disabled title="Unavailable in simulated calls"><span><Video /></span>FaceTime</button>
          <button className="ios-control unavailable" disabled title="Unavailable in simulated calls"><span><Phone /></span>Contacts</button>
        </div>
        {keypadOpen && <div className="ios-keypad" aria-label="Simulated call keypad">{['1','2','3','4','5','6','7','8','9','*','0','#'].map(key => <button key={key} type="button">{key}</button>)}<p>Keypad is simulated and not connected to a phone network.</p></div>}
        <div className="patient-live-transcript">
          <div className="patient-transcript-heading"><span>LIVE CAPTIONS</span><span>Private demo</span></div>
          <div className="patient-transcript-lines">{messages.slice(-3).map((message, index) => <p className={message.speaker === 'You' ? 'caller-line' : ''} key={`${message.time}-${index}`}><b>{message.speaker}</b><span>{message.text}</span></p>)}</div>
        </div>
        <div className="patient-say">
          <button className={listening ? 'patient-mic listening' : 'patient-mic'} onClick={listen} disabled={muted} aria-label={listening ? 'Stop listening' : 'Speak to AIERA'}>{listening ? <MicOff /> : <Mic />}</button>
          <input value={text} onChange={event => setText(event.target.value)} onKeyDown={event => { if (event.key === 'Enter') void send() }} placeholder="Speak or type to AIERA" aria-label="Message AIERA Care" />
          <button className="patient-send" onClick={() => void send()} disabled={!text.trim() || sending} aria-label="Send message"><Send /></button>
        </div>
        {lastTicket && <div className="patient-escalation-notice" role="status"><MessageSquare /><span><b>Request sent to the care team · {lastTicket.id}</b><small>{lastTicket.priority} priority · {lastTicket.status}</small></span></div>}
        {error && <p className="patient-error live-error" role="alert">{error}</p>}
        <button className="ios-end-call" onClick={endCall} aria-label="End call"><PhoneOff /></button>
      </div>}

      {phase === 'ended' && <div className="patient-call-ended">
        <div className="ios-contact-avatar ai">A</div>
        <p className="call-eyebrow">CALL ENDED · {clock}</p>
        <h1>Aiera Care</h1>
        <p className="call-subtitle">Thank you for calling. Your conversation has been saved.</p>
        {error && <p className="patient-error" role="alert">{error}</p>}
        <button className="ios-call-again" onClick={() => { setPhase('idle'); setPatientToken(''); setPatient(null); setMessages([]); setConversationId(''); setPatientIdentifier(''); setConsent(false); setError(''); setLastTicket(null) }}><Phone /> Call again</button>
      </div>}

      <div className="iphone-home-indicator"><span /></div>
    </section>
  </main>
}
