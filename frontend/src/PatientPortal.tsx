import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import {
  ArrowDown, ArrowLeft, Battery, Delete, Grid3x3, MessageSquare,
  Mic, MicOff, Phone, PhoneOff, Signal, Square, Volume2, VolumeX, Wifi, X,
} from 'lucide-react'
import { api, API } from './api'
import {
  classifyEscalationResponse, formatErrorMessage, hasExplicitPatientNameClaim, hasIdentityConfirmationSignal, isNearBottom,
  isNewQuestionDuringEscalation, isReadResponseRequest, isTopicChangeIntro, isTypingTarget, normalizeSpeech,
  pickVariant, prefetchInOrder, pushToTalkKeyDown, pushToTalkKeyUp, shouldAutoScroll, splitConfirmation,
  splitForSpeech, SPEECH_MAX_IN_FLIGHT, withDoctorOffer,
} from './voiceLogic.ts'
import { isCallbackClosing } from './callbackLogic.ts'
import './PatientPortal.css'

// Push-to-talk call. The patient controls every speaking turn by holding the Spacebar (or tapping the microphone):
//   ready -> recording -> transcribing -> processing -> speaking -> ready
// The microphone is only open while `recording`; it is released before the agent answers or speaks.
type CallState =
  | 'idle'
  | 'calling'
  | 'ringing'
  | 'connected'
  | 'awaiting_patient_id'
  | 'verifying_patient'
  | 'ready'
  | 'recording'
  | 'transcribing'
  | 'processing'
  | 'speaking'
  | 'ended'

type PatientIdentity = { id: string; name: string; op_id: string }
type MedicalSource = { source: string; title: string; url: string }
type TranscriptLine = { speaker: string; text: string; time: string; sources?: MedicalSource[] }
type PatientTicket = { id: string; priority: string; status: string }
type EscalationOffer = {
  reason: string
  priority: 'Low' | 'Medium' | 'High' | 'Critical'
  department: string
  consultation_id: number | null
}
type PendingConcern = { question: string; offer: EscalationOffer; clarificationAsked: boolean }
type DoctorResponse = { ticket_id: string; question: string; response: string; responded_by: string }
type StopReason = 'tap' | 'release' | 'silence' | 'max' | 'cancel' | 'no-speech' | 'muted' | 'ended' | ''
type RecordingMode = 'ptt' | 'tap'
type CallbackConsent = 'off' | 'asking' | 'clarified' | 'parked' | 'done'
type RecordingSession = {
  id: string
  mode: RecordingMode
  releaseRequested: boolean
  cancelled: boolean
  stopping: boolean
  reason: StopReason
  tapAt: number
  startedAt: number
  speechSeen: boolean
  stream: MediaStream | null
  recorder: MediaRecorder | null
  chunks: Blob[]
  mimeType: string
  meterTimer: number | null
  clockTimer: number | null
  disconnect: (() => void) | null
}

const transitions: Record<CallState, CallState[]> = {
  idle: ['calling'],
  calling: ['ringing', 'ended'],
  ringing: ['connected', 'ended'],
  connected: ['awaiting_patient_id', 'ended'],
  awaiting_patient_id: ['verifying_patient', 'ended'],
  verifying_patient: ['awaiting_patient_id', 'speaking', 'ready', 'ended'],
  ready: ['recording', 'transcribing', 'processing', 'speaking', 'ended'],
  recording: ['ready', 'transcribing', 'ended'],
  transcribing: ['ready', 'processing', 'speaking', 'ended'],
  processing: ['ready', 'speaking', 'ended'],
  speaking: ['ready', 'processing', 'ended'],
  ended: ['idle'],
}

const keypad = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '*', '0', '#']
const dtmfFrequencies: Record<string, [number, number]> = {
  '1': [697, 1209], '2': [697, 1336], '3': [697, 1477],
  '4': [770, 1209], '5': [770, 1336], '6': [770, 1477],
  '7': [852, 1209], '8': [852, 1336], '9': [852, 1477],
  '*': [941, 1209], '0': [941, 1336], '#': [941, 1477],
}
const NOT_REGISTERED_MESSAGE = "Sorry, we couldn't find this phone number in our hospital records. Please contact the hospital or visit the hospital to register or update your mobile number."
const ID_RETRY_MESSAGE = "Sorry, I couldn't verify that Patient ID. Please check it and try again."
const LOCKED_MESSAGE = "Sorry, I couldn't verify your details. For your security, this call will now end. Please contact the hospital for help."
type DemoNumber = { number: string; label: string }
type CallerCheck = { registered: boolean; caller_token: string }
const MAX_RECORDING_MS = 25000
const NO_SPEECH_TIMEOUT_MS = 9000
const END_OF_SPEECH_SILENCE_MS = 1100
const MIN_BLOB_BYTES = 1500
const MIN_TAP_GAP_MS = 350

const voiceTrace = (stage: string, turnId: string, details: Record<string, number | string | boolean> = {}) => {
  const entry = {
    timestamp: new Date().toISOString(),
    perfMs: Math.round(performance.now()),
    turnId,
    stage,
    ...details,
  }
  const traceStore = window as typeof window & { __voiceTrace?: unknown[] }
  ;(traceStore.__voiceTrace ??= []).push(entry)
  console.info('[patient-voice-trace]', JSON.stringify(entry))
}

const pickRecorderMime = () => {
  if (typeof MediaRecorder === 'undefined') return ''
  return ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4']
    .find(type => MediaRecorder.isTypeSupported(type)) ?? ''
}

const formatClock = (totalSeconds: number) =>
  `${String(Math.floor(totalSeconds / 60)).padStart(2, '0')}:${String(totalSeconds % 60).padStart(2, '0')}`

// A doctor-initiated callback the Patient Callback Console has accepted. The call reuses this whole
// screen (tap-to-speak, Kokoro voice, multi-agent answers); only the opening differs: the agent greets by
// name, asks for the Patient ID, and shares the doctor's response only after verification.
export type CallbackSession = {
  id: string
  callToken: string
  conversationId: string
  greetingParts: string[]
  tone?: 'calm' | 'urgent'
  onFinished: () => void
}

export default function PatientPortal({ callback }: { callback?: CallbackSession }) {
  const [callState, setCallState] = useState<CallState>('idle')
  const [patientIdentifier, setPatientIdentifier] = useState('')
  const [patient, setPatient] = useState<PatientIdentity | null>(null)
  const [consent, setConsent] = useState(false)
  const [muted, setMuted] = useState(false)
  const [speakerEnabled, setSpeakerEnabled] = useState(true)
  const [keypadOpen, setKeypadOpen] = useState(true)
  const [dtmfInput, setDtmfInput] = useState('')
  const [messages, setMessages] = useState<TranscriptLine[]>([])
  const [recordingMode, setRecordingMode] = useState<RecordingMode>('ptt')
  const [showJump, setShowJump] = useState(false)
  const [processingQuestion, setProcessingQuestion] = useState('')
  const [failedQuestion, setFailedQuestion] = useState('')
  const [streamedReply, setStreamedReply] = useState('')
  const [seconds, setSeconds] = useState(0)
  const [connectedAt, setConnectedAt] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [lastTicket, setLastTicket] = useState<PatientTicket | null>(null)
  const [ticketVisible, setTicketVisible] = useState(false)
  const [outputNotice, setOutputNotice] = useState('')
  const [recordingLive, setRecordingLive] = useState(false)
  const [recordingSeconds, setRecordingSeconds] = useState(0)
  const [awaitingDecision, setAwaitingDecision] = useState(false)
  const [demoNumbers, setDemoNumbers] = useState<DemoNumber[]>([])
  const [callerNumber, setCallerNumber] = useState('')

  const callStateRef = useRef<CallState>('idle')
  const callGenerationRef = useRef(0)
  const callTraceIdRef = useRef('')
  const callStartedAtRef = useRef(0)
  const verificationCompletedAtRef = useRef(0)
  const verificationAttemptRef = useRef(0)
  const patientTokenRef = useRef('')
  const conversationIdRef = useRef('')
  const verifyLockRef = useRef(false)
  const requestLockRef = useRef(false)
  const mutedRef = useRef(false)
  const speakerEnabledRef = useRef(true)
  const recordingRef = useRef<RecordingSession | null>(null)
  const lastTapAtRef = useRef(0)
  const turnSequenceRef = useRef(0)
  const lastSubmittedRef = useRef({ text: '', time: 0 })
  const pendingConcernRef = useRef<PendingConcern | null>(null)
  const pendingResponsesRef = useRef<DoctorResponse[]>([])
  const callerCheckRef = useRef<Promise<CallerCheck | null> | null>(null)
  const callerTokenRef = useRef('')
  const idFailuresRef = useRef(0)
  const callbackAckPendingRef = useRef(false)
  const callbackConsentRef = useRef<CallbackConsent>('off')
  const holdingSpaceRef = useRef(false)
  const keyHandlersRef = useRef<{ down: (event: KeyboardEvent) => void; up: (event: KeyboardEvent) => void; away: () => void }>({
    down: () => undefined, up: () => undefined, away: () => undefined,
  })
  const streamRef = useRef<HTMLDivElement | null>(null)
  const stuckToBottomRef = useRef(true)
  const messageCountRef = useRef(0)
  const responseDecisionRef = useRef<{ open: boolean; clarified: boolean }>({ open: false, clarified: false })
  const identityCheckPendingRef = useRef(false)
  const audioContextRef = useRef<AudioContext | null>(null)
  const speechPlaybackResolveRef = useRef<(() => void) | null>(null)
  const speechPlaybackIdRef = useRef(0)
  const localAudioSourceRef = useRef<AudioBufferSourceNode | null>(null)
  const ttsRequestRef = useRef<AbortController | null>(null)
  const requestAbortRef = useRef<AbortController | null>(null)
  const transcribeAbortRef = useRef<AbortController | null>(null)
  const ringIntervalRef = useRef<number | null>(null)
  const timersRef = useRef<number[]>([])
  const secondsRef = useRef(0)
  const consentRef = useRef(false)

  const isCallState = (expected: CallState) => callStateRef.current === expected

  const transition = (next: CallState) => {
    const current = callStateRef.current
    if (current === next) return true
    if (!transitions[current].includes(next)) {
      console.warn(`Blocked invalid phone-call transition: ${current} -> ${next}`)
      return false
    }
    callStateRef.current = next
    setCallState(next)
    return true
  }

  const timestamp = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

  const appendMessage = (speaker: string, value: string, sources?: MedicalSource[]) => {
    setMessages(previous => [...previous, { speaker, text: value, time: timestamp(), sources }])
  }

  const getAudioContext = () => {
    if (!audioContextRef.current) {
      const AudioContextConstructor = window.AudioContext
        || (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      if (!AudioContextConstructor) return null
      audioContextRef.current = new AudioContextConstructor()
    }
    if (audioContextRef.current.state === 'suspended') void audioContextRef.current.resume()
    return audioContextRef.current
  }

  const playTone = (frequencies: number[], durationMs: number, volume = 0.075) => {
    const context = getAudioContext()
    if (!context) return
    const gain = context.createGain()
    gain.gain.setValueAtTime(volume, context.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, context.currentTime + durationMs / 1000)
    gain.connect(context.destination)
    frequencies.forEach(frequency => {
      const oscillator = context.createOscillator()
      oscillator.type = 'sine'
      oscillator.frequency.value = frequency
      oscillator.connect(gain)
      oscillator.start()
      oscillator.stop(context.currentTime + durationMs / 1000)
    })
    window.setTimeout(() => gain.disconnect(), durationMs + 30)
  }

  const stopRinging = () => {
    if (ringIntervalRef.current !== null) {
      window.clearInterval(ringIntervalRef.current)
      ringIntervalRef.current = null
    }
  }

  const clearCallTimers = () => {
    timersRef.current.forEach(timer => window.clearTimeout(timer))
    timersRef.current = []
    stopRinging()
  }

  const schedule = (callback: () => void, delay: number) => {
    const timer = window.setTimeout(callback, delay)
    timersRef.current.push(timer)
    return timer
  }

  // ---------- Agent speech (Kokoro TTS) ----------

  const stopSpeech = () => {
    speechPlaybackIdRef.current += 1
    ttsRequestRef.current?.abort()
    ttsRequestRef.current = null
    if (localAudioSourceRef.current) {
      try {
        localAudioSourceRef.current.stop()
      } catch (reason) {
        if (!(reason instanceof DOMException && reason.name === 'InvalidStateError')) throw reason
      }
    }
    speechPlaybackResolveRef.current?.()
    speechPlaybackResolveRef.current = null
  }

  const speakText = async (
    value: string,
    audioAsset?: string,
    traceId?: string,
    purpose: 'greeting' | 'response' = 'response',
    remote?: { url: string; token: string; parts: string[] },
    style: 'calm' | 'urgent' = 'calm',
  ) => {
    const playbackId = ++speechPlaybackIdRef.current
    const speechTraceId = traceId || `${callTraceIdRef.current}-tts-${++turnSequenceRef.current}`
    const ttsStartedAt = performance.now()
    const controller = new AbortController()
    try {
      if (purpose === 'greeting') {
        voiceTrace('greeting-synthesis-requested', speechTraceId, {
          textLength: value.length,
          verificationToSynthesisStartMs: verificationCompletedAtRef.current
            ? Math.round(performance.now() - verificationCompletedAtRef.current)
            : -1,
        })
      }
      // Long replies are spoken in short chunks: the first chunk is synthesized and starts playing
      // while the next one is already being generated, so speech starts sooner.
      const chunks = remote ? remote.parts : audioAsset ? [value] : splitForSpeech(value)
      voiceTrace('tts-request-started', speechTraceId, {
        source: audioAsset ? 'bundled-audio' : 'kokoro',
        textLength: value.length,
        chunks: chunks.length,
      })
      ttsRequestRef.current = controller
      const context = getAudioContext()
      if (!context) throw new Error('Web Audio playback is unavailable')
      const fetchChunk = async (chunkText: string, index: number): Promise<AudioBuffer | null> => {
        const requestedAt = performance.now()
        const response = remote
          ? await fetch(remote.url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${remote.token}` },
            body: JSON.stringify({ text: chunkText, style }),
            signal: controller.signal,
          })
          : audioAsset
          ? await fetch(audioAsset, { signal: controller.signal })
          : await fetch(`${API}/patient/voice/tts`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: `Bearer ${patientTokenRef.current}`,
            },
            body: JSON.stringify({
              text: chunkText,
              voice: 'af_sarah',
              client_turn_id: chunks.length > 1 ? `${speechTraceId}-c${index + 1}` : speechTraceId,
              purpose,
              style,
            }),
            signal: controller.signal,
          })
        if (!audioAsset) {
          voiceTrace('tts-response-headers-received', speechTraceId, {
            chunk: index + 1,
            elapsedMs: Math.round(performance.now() - requestedAt),
            status: response.status,
            serverTiming: response.headers.get('server-timing') || 'unavailable',
          })
        }
        if (!response.ok) throw new Error(`Kokoro TTS failed (${response.status})`)
        const audioBytes = await response.arrayBuffer()
        if (playbackId !== speechPlaybackIdRef.current) return null
        return context.decodeAudioData(audioBytes)
      }
      let index = 0
      for await (const audioBuffer of prefetchInOrder(chunks, fetchChunk, SPEECH_MAX_IN_FLIGHT)) {
        if (!audioBuffer || playbackId !== speechPlaybackIdRef.current) return
        if (context.state === 'suspended') await context.resume()
        const source = context.createBufferSource()
        const gain = context.createGain()
        source.buffer = audioBuffer
        gain.gain.value = speakerEnabledRef.current ? 1 : 0.35
        source.connect(gain)
        gain.connect(context.destination)
        localAudioSourceRef.current = source
        await new Promise<void>(resolve => {
          let settledOnce = false
          const settled = () => {
            if (settledOnce) return
            settledOnce = true
            if (speechPlaybackResolveRef.current === settled) speechPlaybackResolveRef.current = null
            if (localAudioSourceRef.current === source) localAudioSourceRef.current = null
            resolve()
          }
          speechPlaybackResolveRef.current = settled
          source.onended = settled
          source.start()
          if (index === 0) {
            voiceTrace('audio-playback-started', speechTraceId, {
              elapsedMs: Math.round(performance.now() - ttsStartedAt),
              verificationToPlaybackMs: purpose === 'greeting' && verificationCompletedAtRef.current
                ? Math.round(performance.now() - verificationCompletedAtRef.current)
                : -1,
              durationMs: Math.round(audioBuffer.duration * 1000),
            })
          }
        })
        index += 1
      }
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === 'AbortError') return
      if (playbackId !== speechPlaybackIdRef.current) return
      controller.abort()
      console.error('Kokoro voice unavailable', reason)
      setNotice('Voice playback is unavailable. The answer is shown on screen.')
    } finally {
      if (ttsRequestRef.current === controller) ttsRequestRef.current = null
    }
  }

  const speakAndReady = async (
    value: string, traceId?: string, purpose: 'greeting' | 'response' = 'response', style: 'calm' | 'urgent' = 'calm',
  ) => {
    const generation = callGenerationRef.current
    if (!transition('speaking')) return
    await speakText(value, undefined, traceId, purpose, undefined, style)
    if (generation === callGenerationRef.current && isCallState('speaking')) {
      transition('ready')
      voiceTrace('turn-ready', traceId || 'unassigned', {})
    }
  }

  // ---------- Tap-to-speak recording ----------

  const releaseRecording = (session: RecordingSession, traceId: string) => {
    if (session.meterTimer !== null) window.clearInterval(session.meterTimer)
    if (session.clockTimer !== null) window.clearInterval(session.clockTimer)
    session.meterTimer = null
    session.clockTimer = null
    session.disconnect?.()
    session.disconnect = null
    const tracks = session.stream?.getTracks() ?? []
    tracks.forEach(track => track.stop())
    session.stream = null
    voiceTrace('microphone-released', traceId, { tracks: tracks.length, allEnded: tracks.every(track => track.readyState === 'ended') })
  }

  const cancelRecording = (reason: StopReason, message = '') => {
    const session = recordingRef.current
    if (!session) return
    session.cancelled = true
    session.reason = reason
    recordingRef.current = null
    voiceTrace('recording-cancelled', session.id, { reason })
    if (session.recorder && session.recorder.state !== 'inactive') {
      try { session.recorder.stop() } catch { /* already stopped */ }
    }
    releaseRecording(session, session.id)
    setRecordingLive(false)
    setRecordingSeconds(0)
    if (message) setNotice(message)
    if (isCallState('recording')) transition('ready')
  }

  const stopRecording = (reason: StopReason) => {
    const session = recordingRef.current
    if (!session || session.stopping || session.cancelled) return
    session.stopping = true
    session.reason = reason
    if (session.meterTimer !== null) window.clearInterval(session.meterTimer)
    session.meterTimer = null
    voiceTrace('recording-stopped', session.id, {
      reason,
      recordedMs: session.startedAt ? Math.round(performance.now() - session.startedAt) : 0,
      speechDetected: session.speechSeen,
    })
    const recorder = session.recorder
    if (recorder && recorder.state !== 'inactive') {
      // Leave the "recording" state at once so a second press can never stop or restart this turn.
      setRecordingLive(false)
      transition('transcribing')
      try { recorder.stop() } catch { /* handled by onstop/fallback */ }
      // Safety net: if the browser never fires `stop`, still release the microphone.
      window.setTimeout(() => {
        if (session.stream) releaseRecording(session, session.id)
      }, 2000)
    } else {
      cancelRecording('cancel')
    }
  }

  const startLevelMeter = (session: RecordingSession) => {
    const context = getAudioContext()
    if (!context || !session.stream) return
    const source = context.createMediaStreamSource(session.stream)
    const analyser = context.createAnalyser()
    analyser.fftSize = 1024
    source.connect(analyser)
    session.disconnect = () => {
      try { source.disconnect() } catch { /* already disconnected */ }
      try { analyser.disconnect() } catch { /* already disconnected */ }
    }
    const samples = new Float32Array(analyser.fftSize)
    let noiseFloor = 0.004
    let lastSpeechAt = 0
    let voicedMs = 0
    session.meterTimer = window.setInterval(() => {
      if (recordingRef.current !== session || session.stopping) return
      analyser.getFloatTimeDomainData(samples)
      let sumSquares = 0
      for (let index = 0; index < samples.length; index += 1) sumSquares += samples[index] * samples[index]
      const rms = Math.sqrt(sumSquares / samples.length)
      const now = performance.now()
      const threshold = Math.max(0.012, noiseFloor * 3.2)
      if (rms >= threshold) {
        voicedMs += 60
        lastSpeechAt = now
        if (!session.speechSeen && voicedMs >= 150) {
          session.speechSeen = true
          voiceTrace('speech-detected', session.id, {
            sinceRecordingStartMs: Math.round(now - session.startedAt),
            rms: Number(rms.toFixed(4)),
          })
        }
      } else if (!session.speechSeen) {
        noiseFloor = noiseFloor * 0.9 + rms * 0.1
      }
      const elapsed = now - session.startedAt
      // Push-to-talk: the patient decides when they are done by releasing the Spacebar, so a pause never cuts them off.
      if (session.mode === 'tap' && session.speechSeen && now - lastSpeechAt > END_OF_SPEECH_SILENCE_MS) {
        stopRecording('silence')
      } else if (session.mode === 'tap' && !session.speechSeen && elapsed > NO_SPEECH_TIMEOUT_MS) {
        cancelRecording('no-speech', "I didn't hear anything. Hold the Spacebar when you're ready to speak.")
      } else if (elapsed > MAX_RECORDING_MS) {
        stopRecording('max')
      }
    }, 60)
  }

  const startRecording = async (mode: RecordingMode = 'tap') => {
    if (!isCallState('ready') || mutedRef.current || recordingRef.current) return
    const now = performance.now()
    if (mode === 'tap' && now - lastTapAtRef.current < MIN_TAP_GAP_MS) return
    lastTapAtRef.current = now
    const generation = callGenerationRef.current
    const session: RecordingSession = {
      id: `${callTraceIdRef.current}-turn-${++turnSequenceRef.current}`,
      mode,
      releaseRequested: false,
      cancelled: false,
      stopping: false,
      reason: '',
      tapAt: now,
      startedAt: 0,
      speechSeen: false,
      stream: null,
      recorder: null,
      chunks: [],
      mimeType: '',
      meterTimer: null,
      clockTimer: null,
      disconnect: null,
    }
    recordingRef.current = session
    setRecordingMode(mode)
    setError('')
    setNotice('')
    setFailedQuestion('')
    setTicketVisible(false)
    setRecordingLive(false)
    setRecordingSeconds(0)
    transition('recording')
    voiceTrace('turn-tap-start', session.id, { mode, awaitingDecision: Boolean(pendingConcernRef.current) })
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
        throw new Error('This browser cannot record audio. Open the call in Chrome, Edge or Safari.')
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
        video: false,
      })
      if (session.cancelled || recordingRef.current !== session || generation !== callGenerationRef.current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      session.stream = stream
      voiceTrace('microphone-stream-started', session.id, {
        sinceTapMs: Math.round(performance.now() - session.tapAt),
        echoCancellation: Boolean(stream.getAudioTracks()[0]?.getSettings().echoCancellation),
      })
      const mimeType = pickRecorderMime()
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
      session.recorder = recorder
      session.mimeType = recorder.mimeType || mimeType || 'audio/webm'
      recorder.ondataavailable = event => {
        if (event.data.size > 0) session.chunks.push(event.data)
      }
      recorder.onstart = () => {
        if (session.cancelled || recordingRef.current !== session) return
        session.startedAt = performance.now()
        voiceTrace('recorder-started', session.id, { sinceTapMs: Math.round(session.startedAt - session.tapAt) })
        // The "Recording" indicator only appears now, when audio is really being captured,
        // so the patient never starts a sentence before the recorder is listening.
        setRecordingLive(true)
        startLevelMeter(session)
        session.clockTimer = window.setInterval(() => {
          setRecordingSeconds(Math.floor((performance.now() - session.startedAt) / 1000))
        }, 250)
        // The key was released while the microphone was still starting: send whatever was captured.
        if (session.releaseRequested) window.setTimeout(() => stopRecording('release'), 350)
      }
      recorder.onerror = () => {
        holdingSpaceRef.current = false
        cancelRecording('cancel', 'The microphone stopped unexpectedly. Hold the Spacebar to try again.')
      }
      recorder.onstop = () => { void finishRecording(session, generation) }
      recorder.start(200)
    } catch (reason) {
      if (recordingRef.current === session) recordingRef.current = null
      holdingSpaceRef.current = false
      releaseRecording(session, session.id)
      setRecordingLive(false)
      const denied = reason instanceof DOMException && (reason.name === 'NotAllowedError' || reason.name === 'SecurityError')
      setError(denied
        ? 'Microphone access is blocked. Allow the microphone for this site in the browser, then hold the Spacebar again.'
        : formatErrorMessage(reason, 'The microphone could not be started.'))
      if (isCallState('recording')) transition('ready')
    }
  }

  const finishRecording = async (session: RecordingSession, generation: number) => {
    releaseRecording(session, session.id)
    if (recordingRef.current === session) recordingRef.current = null
    setRecordingLive(false)
    setRecordingSeconds(0)
    if (session.cancelled || generation !== callGenerationRef.current || isCallState('ended')) return
    const recordedMs = session.startedAt ? performance.now() - session.startedAt : 0
    const blob = new Blob(session.chunks, { type: session.mimeType || 'audio/webm' })
    session.chunks = []
    if (blob.size < MIN_BLOB_BYTES || recordedMs < 400) {
      setNotice('That was too short. Hold the Spacebar while you speak, then release it to send.')
      transition('ready')
      return
    }
    await processRecordedAudio(blob, session.id)
  }

  // ---------- Spacebar push-to-talk ----------

  const inLiveConversation = () => ['ready', 'recording', 'transcribing', 'processing', 'speaking'].includes(callStateRef.current)

  const handleSpaceDown = (event: KeyboardEvent) => {
    const target = event.target as HTMLElement | null
    const action = pushToTalkKeyDown({
      code: event.code,
      repeat: event.repeat,
      typing: isTypingTarget(target?.tagName, target?.isContentEditable),
      inCall: inLiveConversation(),
      canSpeak: isCallState('ready') && !requestLockRef.current,
      muted: mutedRef.current,
      holding: holdingSpaceRef.current,
    })
    if (action === 'ignore') return
    event.preventDefault()   // no page scroll, and a focused button is never "clicked" by the Spacebar
    if (action === 'start') {
      holdingSpaceRef.current = true
      void startRecording('ptt')
    } else if (mutedRef.current && !event.repeat && isCallState('ready')) {
      setNotice('The microphone is muted. Unmute to speak.')
    }
  }

  const handleSpaceUp = (event: KeyboardEvent) => {
    const target = event.target as HTMLElement | null
    const action = pushToTalkKeyUp({
      code: event.code,
      typing: isTypingTarget(target?.tagName, target?.isContentEditable),
      inCall: inLiveConversation(),
      holding: holdingSpaceRef.current,
    })
    if (action === 'ignore') return
    event.preventDefault()
    if (action !== 'stop') return
    holdingSpaceRef.current = false
    const session = recordingRef.current
    if (!session || session.mode !== 'ptt') return
    if (!session.startedAt) {
      session.releaseRequested = true   // still starting the microphone: stop as soon as it is recording
      return
    }
    stopRecording('release')
  }

  // The key-up never arrives if the window loses focus mid-press, so never leave the microphone open.
  const handleFocusAway = () => {
    if (!holdingSpaceRef.current) return
    holdingSpaceRef.current = false
    if (recordingRef.current) cancelRecording('cancel', 'Recording stopped because this window lost focus. Hold the Spacebar to try again.')
  }

  keyHandlersRef.current = { down: handleSpaceDown, up: handleSpaceUp, away: handleFocusAway }

  const handleMicrophoneButton = () => {
    if (mutedRef.current) return
    if (isCallState('ready')) void startRecording()
    else if (isCallState('recording')) {
      // Ignore an instant double-tap that would stop the recording before it has started.
      if (!recordingRef.current?.startedAt) return
      if (performance.now() - recordingRef.current.startedAt < 300) return
      stopRecording('tap')
    }
  }

  // ---------- Transcription ----------

  const processRecordedAudio = async (audio: Blob, turnId: string) => {
    if (!transition('transcribing')) return
    const generation = callGenerationRef.current
    const controller = new AbortController()
    transcribeAbortRef.current = controller
    const requestedAt = performance.now()
    voiceTrace('transcription-requested', turnId, { bytes: audio.size, type: audio.type })
    try {
      const form = new FormData()
      form.append('audio', audio, `turn.${audio.type.includes('wav') ? 'wav' : audio.type.includes('ogg') ? 'ogg' : audio.type.includes('mp4') ? 'mp4' : 'webm'}`)
      const response = await fetch(`${API}/patient/voice/transcribe`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${patientTokenRef.current}` },
        body: form,
        signal: controller.signal,
      })
      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        const detail = formatErrorMessage(body, '')
        voiceTrace('transcription-failed', turnId, { status: response.status, elapsedMs: Math.round(performance.now() - requestedAt) })
        if (generation !== callGenerationRef.current || isCallState('ended')) return
        if (response.status === 422 || response.status === 400) {
          setNotice("I couldn't hear a clear question. Hold the Spacebar and try again.")
        } else {
          setError(detail || 'Speech recognition is unavailable right now. Please try again.')
        }
        if (isCallState('transcribing')) transition('ready')
        return
      }
      const result = await response.json()
      if (generation !== callGenerationRef.current || isCallState('ended')) return
      const text = typeof result.text === 'string' ? result.text.trim() : ''
      voiceTrace('transcription-completed', turnId, {
        elapsedMs: Math.round(performance.now() - requestedAt),
        words: text.split(/\s+/).filter(Boolean).length,
        text: text.slice(0, 200),
      })
      if (!text) {
        setNotice("I couldn't hear a clear question. Hold the Spacebar and try again.")
        transition('ready')
        return
      }
      const resolvesPendingIdentity = identityCheckPendingRef.current
        && (hasIdentityConfirmationSignal(text, patient?.name ?? '') || hasExplicitPatientNameClaim(text))
      if (result.low_confidence === true && !resolvesPendingIdentity) {
        identityCheckPendingRef.current = true
        const prompt = patient?.name
          ? `Sorry, I may have misheard you. Am I speaking with ${patient.name} right now? Please say yes if that's correct.`
          : 'Sorry, I may have misheard you. Please repeat your name clearly before continuing.'
        appendMessage('Aiera Care', prompt)
        await speakAndReady(prompt, turnId)
        return
      }
      await handlePatientUtterance(text, turnId)
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === 'AbortError') return
      if (generation !== callGenerationRef.current || isCallState('ended')) return
      setError(formatErrorMessage(reason, 'Speech recognition could not be reached. Please try again.'))
      if (isCallState('transcribing')) transition('ready')
    } finally {
      if (transcribeAbortRef.current === controller) transcribeAbortRef.current = null
    }
  }

  // ---------- Conversation ----------

  const handlePatientUtterance = async (spoken: string, traceId: string) => {
    const normalized = normalizeSpeech(spoken)
    if (identityCheckPendingRef.current) {
      const verifiedName = patient?.name ?? ''
      const confirmed = hasIdentityConfirmationSignal(spoken, verifiedName)
      if (!confirmed && !hasExplicitPatientNameClaim(spoken)) {
        appendMessage('You', spoken)
        const prompt = verifiedName
          ? `For your privacy, I can't discuss personal information until you confirm that you're ${verifiedName}. Please say yes if that's correct.`
          : 'For your privacy, please repeat your name clearly before continuing.'
        appendMessage('Aiera Care', prompt)
        await speakAndReady(prompt, traceId)
        return
      }
      identityCheckPendingRef.current = false
    }
    const now = Date.now()
    if (normalized === lastSubmittedRef.current.text && now - lastSubmittedRef.current.time < 4000) {
      voiceTrace('duplicate-utterance-ignored', traceId, { words: normalized.split(' ').length })
      transition('ready')
      return
    }
    // A lone word is almost always noise or a misheard sound, except short answers such as "yes".
    const wordList = normalized.split(' ').filter(Boolean)
    if (wordList.length < 2 && !/^(?:yes|yeah|yep|yup|no|nope|nah|sure|okay|ok|hello|hi|hey|help|thanks|bye)$/.test(normalized)) {
      voiceTrace('utterance-discarded-too-short', traceId, { words: wordList.length, text: spoken.slice(0, 40) })
      setNotice("I didn't catch that. Hold the Spacebar and ask again.")
      transition('ready')
      return
    }
    lastSubmittedRef.current = { text: normalized, time: now }
    appendMessage('You', spoken)
    voiceTrace('utterance-submitted', traceId, { text: spoken.slice(0, 200) })

    if (callback && callbackConsentRef.current !== 'off' && callbackConsentRef.current !== 'done') {
      if (await handleCallbackConsentTurn(spoken, traceId)) return
    }

    if (callback && callbackAckPendingRef.current) {
      // The patient answered after hearing the doctor's response: that is the acknowledgement.
      callbackAckPendingRef.current = false
      void api(`/callbacks/${encodeURIComponent(callback.id)}/acknowledge`, patientTokenRef.current, { method: 'POST' }).catch(() => undefined)
      if (isCallbackClosing(spoken)) {
        const goodbye = 'Thank you for your time. Take care, goodbye.'
        appendMessage('Aiera Care', goodbye)
        await speakAndReady(goodbye, traceId)
        endCall()
        return
      }
    }

    if (pendingResponsesRef.current.length) {
      if (await handleDoctorResponseTurn(spoken, traceId)) return
    }
    const concern = pendingConcernRef.current
    if (!concern) {
      await submitQuestion(spoken, traceId)
      return
    }
    const decision = classifyEscalationResponse(spoken)
    const split = splitConfirmation(spoken)
    if (decision === 'yes' || (split.confirmed && decision !== 'no')) {
      // "Yeah, sure. And how long will it take for him to respond?": a yes with a question attached. Create the
      // request now from the pending question, then answer the rest in the same turn.
      await confirmEscalation(split.confirmed ? split.confirmation : spoken, traceId, split.confirmed ? split.rest : '')
    } else if (decision === 'no') {
      await declineEscalation(spoken, traceId)
    } else if (isNewQuestionDuringEscalation(spoken)) {
      // The patient moved on: drop the pending doctor request without sending it.
      const phrase = normalizeSpeech(spoken)
      const bareIntro = isTopicChangeIntro(phrase)
        && !/\b(?:what|when|where|why|how|which|should|could|is|are|do|does|did|will|before|after)\b/
          .test(phrase.replace(/\b(?:can i ask|let me ask|i have a question|i have another)\b/g, ''))
      pendingConcernRef.current = null
      setAwaitingDecision(false)
      if (bareIntro) {
        appendMessage('Aiera Care', 'Of course, go ahead.')
        await speakAndReady('Of course, go ahead.', traceId)
      } else {
        await submitQuestion(spoken, traceId)
      }
    } else if (normalized.split(' ').filter(Boolean).length >= 3) {
      pendingConcernRef.current = null
      setAwaitingDecision(false)
      await submitQuestion(spoken, traceId)
    } else if (!concern.clarificationAsked) {
      concern.clarificationAsked = true
      const prompt = 'Would you like me to pass this to your doctor, yes or no?'
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
    } else {
      pendingConcernRef.current = null
      setAwaitingDecision(false)
      const prompt = "No problem, I haven't sent anything. What else can I help with?"
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
    }
  }

  // Callback only: the verified patient asked to hear the doctor's response. This is the one place it is released.
  const deliverCallbackResponse = async (traceId: string) => {
    if (!callback) return
    callbackConsentRef.current = 'done'
    transition('processing')
    try {
      const delivered = await api(`/callbacks/${encodeURIComponent(callback.id)}/deliver`, patientTokenRef.current, { method: 'POST' })
      appendMessage('Aiera Care', delivered.spoken_text)
      if (delivered.was_shortened) appendMessage(delivered.responded_by || 'Care team', delivered.full_text)
      appendMessage('Aiera Care', delivered.closing)
      callbackAckPendingRef.current = true
      await speakAndReady(`${delivered.spoken_text} ${delivered.closing}`, traceId)
    } catch (reason) {
      callbackConsentRef.current = 'parked'
      setError(formatErrorMessage(reason, 'The doctor response could not be loaded.'))
      if (isCallState('processing')) transition('ready')
    }
  }

  // Handles the patient's answer to "Would you like to hear the response?". Returns true when fully handled.
  const handleCallbackConsentTurn = async (spoken: string, traceId: string) => {
    const state = callbackConsentRef.current
    if (!callback || state === 'off' || state === 'done') return false
    const decision = classifyEscalationResponse(spoken)
    if (decision === 'yes' && (state === 'asking' || state === 'clarified')) {
      await deliverCallbackResponse(traceId)
      return true
    }
    if (isReadResponseRequest(spoken)) {
      await deliverCallbackResponse(traceId)
      return true
    }
    if (state === 'parked') return false
    if (decision === 'no') {
      callbackConsentRef.current = 'parked'
      const prompt = "No problem. Just ask me whenever you'd like to hear it. Is there anything else I can help with?"
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
      return true
    }
    const words = normalizeSpeech(spoken).split(' ').filter(Boolean)
    if (words.length >= 3 || isNewQuestionDuringEscalation(spoken)) {
      // They asked something else first: answer that. The response stays available if they ask for it.
      callbackConsentRef.current = 'parked'
      return false
    }
    if (state === 'asking') {
      callbackConsentRef.current = 'clarified'
      const prompt = 'Would you like to hear your doctor\'s response, yes or no?'
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
      return true
    }
    callbackConsentRef.current = 'parked'
    return false
  }

  const readDoctorResponses = async (traceId: string) => {
    const responses = [...pendingResponsesRef.current]
    responseDecisionRef.current = { open: false, clarified: false }
    transition('processing')
    const spokenParts: string[] = []
    for (const item of responses) {
      try {
        const delivered = await api(`/patient/voice/responses/${encodeURIComponent(item.ticket_id)}/deliver`, patientTokenRef.current, { method: 'POST' })
        const doctor = delivered.responded_by && delivered.responded_by !== 'Your doctor' ? `Your doctor, ${delivered.responded_by}, says` : 'Your doctor says'
        const intro = responses.length > 1 ? `About your question, ${String(delivered.question).replace(/[?.!]+$/, '')}. ${doctor}:` : `${doctor}:`
        appendMessage(delivered.responded_by || 'Care team', delivered.response)
        spokenParts.push(`${intro} ${delivered.response}`)
        pendingResponsesRef.current = pendingResponsesRef.current.filter(entry => entry.ticket_id !== item.ticket_id)
      } catch (reason) {
        setError(formatErrorMessage(reason, 'The doctor response could not be loaded.'))
      }
    }
    setAwaitingDecision(Boolean(pendingConcernRef.current))
    if (!spokenParts.length) {
      transition('ready')
      return
    }
    const closing = 'Is there anything else I can help with?'
    appendMessage('Aiera Care', closing)
    await speakAndReady(`${spokenParts.join(' ')} ${closing}`, traceId)
  }

  // Handles the patient's answer to "Would you like me to read the response?" and later requests to
  // hear it. Returns true when the turn was fully handled here.
  const handleDoctorResponseTurn = async (spoken: string, traceId: string) => {
    const decision = classifyEscalationResponse(spoken)
    const wantsRead = isReadResponseRequest(spoken)
    const state = responseDecisionRef.current
    if (wantsRead || (state.open && decision === 'yes')) {
      await readDoctorResponses(traceId)
      return true
    }
    if (!state.open) return false
    if (decision === 'no') {
      responseDecisionRef.current = { open: false, clarified: false }
      setAwaitingDecision(false)
      const prompt = "Okay, I'll keep it for later. Just ask me to read it whenever you like. How else can I help?"
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
      return true
    }
    const words = normalizeSpeech(spoken).split(' ').filter(Boolean)
    if (words.length >= 3 || isNewQuestionDuringEscalation(spoken)) {
      // They moved on to something else; the response stays available if they ask for it later.
      responseDecisionRef.current = { open: false, clarified: false }
      setAwaitingDecision(false)
      return false
    }
    if (!state.clarified) {
      responseDecisionRef.current = { open: true, clarified: true }
      const prompt = "Would you like me to read your doctor's response, yes or no?"
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
      return true
    }
    responseDecisionRef.current = { open: false, clarified: false }
    setAwaitingDecision(false)
    return false
  }

  const submitQuestion = async (question: string, traceId: string, prefix = '') => {
    if (!question.trim() || !patientTokenRef.current || isCallState('ended')) return
    if (requestLockRef.current) return
    requestLockRef.current = true
    const generation = callGenerationRef.current
    setError('')
    setStreamedReply('')
    setProcessingQuestion(question)
    voiceTrace('agent-request-started', traceId, { inputLength: question.length })
    transition('processing')
    const controller = new AbortController()
    requestAbortRef.current = controller
    const requestTimeout = window.setTimeout(() => controller.abort(), 45000)
    let result: Awaited<ReturnType<typeof api>> | null = null
    try {
      const response = await fetch(`${API}/patient/voice/session/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${patientTokenRef.current}`,
        },
        signal: controller.signal,
        body: JSON.stringify({
          text: question,
          consent: consentRef.current,
          conversation_id: conversationIdRef.current || undefined,
          client_turn_id: traceId,
          language: 'English',
        }),
      })
      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        throw new Error(formatErrorMessage(body, `The call request failed (${response.status}).`))
      }
      if (!response.body) throw new Error('The browser could not receive the call response.')
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let streamedResult: Awaited<ReturnType<typeof api>> | null = null
      const readEvent = (rawEvent: string) => {
        const data = rawEvent.split(/\r?\n/).find(line => line.startsWith('data:'))
        if (!data) return
        const event = JSON.parse(data.slice(5).trim())
        if (event.type === 'token') setStreamedReply(previous => previous + event.text)
        if (event.type === 'reset') setStreamedReply('')
        if (event.type === 'result') streamedResult = event.result
        if (event.type === 'error') throw new Error(formatErrorMessage(event.message, 'The call response stream failed.'))
      }
      try {
        while (true) {
          const { value, done } = await reader.read()
          buffer += decoder.decode(value, { stream: !done })
          const events = buffer.split(/\r?\n\r?\n/)
          buffer = events.pop() ?? ''
          events.forEach(readEvent)
          if (done) break
        }
        if (buffer.trim()) readEvent(buffer)
      } finally {
        reader.releaseLock()
      }
      result = streamedResult
      if (!result) throw new Error('The call response stream ended before an answer arrived.')
      voiceTrace('agent-response-received', traceId, {
        responseLength: typeof result.reply === 'string' ? result.reply.length : 0,
        escalationOffered: Boolean(result.escalation_offer),
      })
    } catch (reason) {
      voiceTrace('agent-request-failed', traceId, { aborted: controller.signal.aborted })
      if (generation === callGenerationRef.current && !isCallState('ended')) {
        setFailedQuestion(question)
        setError(controller.signal.aborted
          ? 'The response timed out. Your question is saved; tap Try again.'
          : formatErrorMessage(reason, 'The call request could not be completed. Please try again.'))
        if (isCallState('processing')) transition('ready')
      }
      return
    } finally {
      window.clearTimeout(requestTimeout)
      if (requestAbortRef.current === controller) requestAbortRef.current = null
      requestLockRef.current = false
      setStreamedReply('')
    }
    if (generation !== callGenerationRef.current || isCallState('ended')) return
    conversationIdRef.current = result.conversation_id
    identityCheckPendingRef.current = result.intent === 'identity_verification'
    const answer: string = result.escalation_offer ? withDoctorOffer(result.reply) : result.reply
    const reply = prefix ? `${prefix} ${answer}` : answer
    appendMessage('Aiera Care', reply, result.sources)
    if (result.ticket) {
      // The server created the request (the patient agreed): nothing is pending any more.
      setLastTicket(result.ticket)
      setTicketVisible(true)
      pendingConcernRef.current = null
      setAwaitingDecision(false)
    } else if (result.escalation_offer) {
      pendingConcernRef.current = { question, offer: result.escalation_offer, clarificationAsked: false }
      setAwaitingDecision(true)
    }
    await speakAndReady(reply, traceId, 'response', result.tone === 'urgent' ? 'urgent' : 'calm')
  }

  const confirmEscalation = async (confirmationText: string, traceId: string, followup = '') => {
    const concern = pendingConcernRef.current
    if (!concern || requestLockRef.current) return
    requestLockRef.current = true
    const generation = callGenerationRef.current
    setError('')
    transition('processing')
    const controller = new AbortController()
    requestAbortRef.current = controller
    try {
      const result = await api('/patient/voice/escalations', patientTokenRef.current, {
        method: 'POST',
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: conversationIdRef.current,
          question: concern.question,
          confirmation_text: confirmationText,
          ...concern.offer,
        }),
      })
      if (generation !== callGenerationRef.current || isCallState('ended')) return
      setLastTicket(result.ticket)
      setTicketVisible(true)
      pendingConcernRef.current = null
      setAwaitingDecision(false)
      requestLockRef.current = false
      if (followup) {
        // The patient also asked something: answer it now, from the request that was just created.
        const urgent = ['High', 'Critical'].includes(result.ticket?.priority)
        await submitQuestion(followup, traceId, result.created
          ? (urgent ? "Done, I've raised this as a high-priority request." : "Done, I've passed this to your doctor's team.")
          : 'That request is already with your doctor\'s team.')
        return
      }
      appendMessage('Aiera Care', result.created
        ? "Your question has been sent to the care team."
        : 'Your question has already been sent to the care team.')
      const urgentRequest = ['High', 'Critical'].includes(result.ticket?.priority)
      const seed = String(result.ticket?.id ?? traceId)
      await speakAndReady(urgentRequest
        ? pickVariant(["Done. I've raised this as a high-priority request for your doctor's team.", "I've marked this high priority and sent it to your doctor's team."], seed)
        : pickVariant(["Done. I've passed this to your doctor's team.", "All set, your doctor's team has it now. Anything else I can help with?", "I've sent that to your doctor's team."], seed), traceId, 'response', urgentRequest ? 'urgent' : 'calm')
    } catch (reason) {
      if (controller.signal.aborted || generation !== callGenerationRef.current || isCallState('ended')) return
      requestLockRef.current = false
      setError(formatErrorMessage(reason, 'The care-team request could not be sent. Please try again.'))
      const prompt = 'I could not send that request just now. Say yes to try again, or ask something else.'
      appendMessage('Aiera Care', prompt)
      await speakAndReady(prompt, traceId)
    } finally {
      if (requestAbortRef.current === controller) requestAbortRef.current = null
      requestLockRef.current = false
    }
  }

  const declineEscalation = async (confirmationText: string, traceId: string) => {
    const concern = pendingConcernRef.current
    if (!concern) return
    requestLockRef.current = true
    const generation = callGenerationRef.current
    setError('')
    transition('processing')
    let prompt = "Okay, I haven't sent anything. What else can I help with?"
    try {
      await api('/patient/voice/escalations', patientTokenRef.current, {
        method: 'POST',
        body: JSON.stringify({
          conversation_id: conversationIdRef.current,
          question: concern.question,
          confirmation_text: confirmationText,
          ...concern.offer,
        }),
      })
    } catch (reason) {
      setError(formatErrorMessage(reason, 'I could not record your choice. No doctor request was sent.'))
      prompt = "I couldn't record that, but nothing was sent to your doctor. What else can I help with?"
    } finally {
      pendingConcernRef.current = null
      setAwaitingDecision(false)
      requestLockRef.current = false
    }
    if (generation !== callGenerationRef.current || isCallState('ended')) return
    appendMessage('Aiera Care', prompt)
    await speakAndReady(prompt, traceId)
  }

  const retryFailedQuestion = () => {
    const question = failedQuestion
    if (!question || !isCallState('ready')) return
    setFailedQuestion('')
    void submitQuestion(question, `${callTraceIdRef.current}-turn-${++turnSequenceRef.current}`)
  }

  // ---------- Call control ----------

  const verifyPatient = async () => {
    if (!isCallState('awaiting_patient_id') || verifyLockRef.current) return
    if (!patientIdentifier.trim()) {
      setError('Enter your hospital Patient ID using the keypad.')
      return
    }
    verifyLockRef.current = true
    setError('')
    stopSpeech()
    transition('verifying_patient')
    const verificationTraceId = `${callTraceIdRef.current}-verification-${++verificationAttemptRef.current}`
    const verificationStartedAt = performance.now()
    voiceTrace('patient-id-submitted', verificationTraceId, {
      elapsedSinceCallStartMs: callStartedAtRef.current ? Math.round(verificationStartedAt - callStartedAtRef.current) : -1,
    })
    try {
      const response = callback
        ? await fetch(`${API}/callbacks/${encodeURIComponent(callback.id)}/verify`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${callback.callToken}`, 'X-Client-Trace-Id': verificationTraceId },
          body: JSON.stringify({ patient_identifier: patientIdentifier }),
        })
        : await fetch(`${API}/patient/verify`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Client-Trace-Id': verificationTraceId },
          body: JSON.stringify({ patient_identifier: patientIdentifier, consent: consentRef.current, caller_token: callerTokenRef.current }),
        })
      const result = await response.json()
      verificationCompletedAtRef.current = performance.now()
      voiceTrace('patient-verification-completed', verificationTraceId, {
        elapsedMs: Math.round(verificationCompletedAtRef.current - verificationStartedAt),
        status: response.status,
      })
      if (!response.ok) {
        const detail = typeof result.detail === 'string' ? result.detail : ''
        if (response.status === 403 && detail === NOT_REGISTERED_MESSAGE) {
          await restrictCall(NOT_REGISTERED_MESSAGE, '/voice/not-registered.wav')
          return
        }
        if (response.status === 429) {
          await restrictCall(LOCKED_MESSAGE, '/voice/locked.wav')
          return
        }
        throw new Error(detail || 'We could not verify that ID. Check it and try again.')
      }
      if (!isCallState('verifying_patient')) return
      idFailuresRef.current = 0
      identityCheckPendingRef.current = false
      patientTokenRef.current = result.token
      conversationIdRef.current = result.conversation_id
      setPatient(result.patient)
      setLastTicket(null)
      pendingConcernRef.current = null
      setAwaitingDecision(false)
      setKeypadOpen(false)
      setDtmfInput('')
      if (callback) {
        // Verified. Nothing medical is read yet: the agent first says the doctor has reviewed the concern and asks
        // whether the patient wants to hear the response. The response is fetched only after they say yes.
        setError('')
        voiceTrace('callback-patient-verified', verificationTraceId, {})
        if (result.urgent && result.delivered) {
          // High-priority or critical: the doctor's advice is delivered at once, firmly and without a permission question.
          const urgentNote = result.delivered
          appendMessage('Aiera Care', urgentNote.spoken_text)
          if (urgentNote.was_shortened) appendMessage(urgentNote.responded_by || 'Care team', urgentNote.full_text)
          if (urgentNote.closing) appendMessage('Aiera Care', urgentNote.closing)
          callbackConsentRef.current = 'done'
          callbackAckPendingRef.current = true
          void speakAndReady(urgentNote.closing ? `${urgentNote.spoken_text} ${urgentNote.closing}` : urgentNote.spoken_text, verificationTraceId, 'response', 'urgent')
          return
        }
        const prompt: string = result.consent_prompt || `Thank you. Your doctor has reviewed your earlier concern. Would you like to hear the response?`
        callbackConsentRef.current = 'asking'
        appendMessage('Aiera Care', prompt)
        void speakAndReady(prompt, verificationTraceId)
        return
      }
      const updates: DoctorResponse[] = Array.isArray(result.care_team_updates) ? result.care_team_updates : []
      // The greeting already offers to read these; the patient answers by voice.
      pendingResponsesRef.current = updates
      responseDecisionRef.current = { open: updates.length > 0, clarified: false }
      setAwaitingDecision(updates.length > 0)
      const greeting = result.greeting || `Thank you for calling, ${result.patient.name}. How can I help you today?`
      setMessages([{ speaker: 'Aiera Care', text: greeting, time: timestamp() }])
      setError('')
      voiceTrace('personalized-greeting-ready', verificationTraceId, { textLength: greeting.length })
      void speakAndReady(greeting, verificationTraceId, 'greeting')
    } catch (reason) {
      voiceTrace('patient-verification-failed', verificationTraceId, {
        elapsedMs: Math.round(performance.now() - verificationStartedAt),
        errorType: reason instanceof Error ? reason.name : 'unknown',
      })
      if (isCallState('ended')) return
      setError(formatErrorMessage(reason, 'We could not verify that ID. Check it and try again.'))
      transition('awaiting_patient_id')
      // Spoken, so the whole verification stays a voice conversation.
      idFailuresRef.current += 1
      void speakText(ID_RETRY_MESSAGE, '/voice/id-retry.wav')
    } finally {
      verifyLockRef.current = false
    }
  }

  const playKeyTone = (key: string) => {
    const frequencies = dtmfFrequencies[key]
    if (frequencies) playTone(frequencies, 105, 0.055)
  }

  const pressKey = (key: string) => {
    if (isCallState('awaiting_patient_id')) {
      if (key === '*') {
        setPatientIdentifier(value => value.slice(0, -1))
      } else if (key === '#') {
        void verifyPatient()
      } else if (/^\d$/.test(key)) {
        setPatientIdentifier(value => value.length < 24 ? value + key : value)
      }
      if (key !== '#') setError('')
    } else if (['ready', 'recording', 'transcribing', 'processing', 'speaking'].includes(callStateRef.current)) {
      setDtmfInput(value => value.length < 30 ? value + key : value)
    }
    playKeyTone(key)
  }

  const toggleMute = () => {
    if (['idle', 'ended', 'calling', 'ringing'].includes(callStateRef.current)) return
    const next = !mutedRef.current
    mutedRef.current = next
    setMuted(next)
    if (next && recordingRef.current) cancelRecording('muted', 'Microphone muted. Unmute to speak.')
  }

  const toggleSpeaker = () => {
    const enabled = !speakerEnabled
    speakerEnabledRef.current = enabled
    setSpeakerEnabled(enabled)
    setOutputNotice(`${enabled ? 'Speaker' : 'Earpiece'} volume selected`)
    schedule(() => setOutputNotice(''), 1800)
  }

  // The caller's number is not registered (or the call is locked): say so by voice, then end the call.
  // Nothing about any patient or Patient ID is revealed.
  const restrictCall = async (message: string, audio: string) => {
    const generation = callGenerationRef.current
    appendMessage('Aiera Care', message)
    voiceTrace('call-restricted', callTraceIdRef.current || 'unassigned', { reason: audio.includes('locked') ? 'too-many-attempts' : 'number-not-registered' })
    await speakText(message, audio)
    if (generation !== callGenerationRef.current || isCallState('ended')) return
    setError(message)
    endCall()
  }

  const endCall = () => {
    holdingSpaceRef.current = false
    if (callStateRef.current === 'idle' || callStateRef.current === 'ended') return
    identityCheckPendingRef.current = false
    const token = patientTokenRef.current
    const conversation = conversationIdRef.current
    const duration = secondsRef.current
    callGenerationRef.current += 1
    clearCallTimers()
    requestAbortRef.current?.abort()
    requestAbortRef.current = null
    transcribeAbortRef.current?.abort()
    transcribeAbortRef.current = null
    cancelRecording('ended')
    stopSpeech()
    requestLockRef.current = false
    pendingConcernRef.current = null
    pendingResponsesRef.current = []
    responseDecisionRef.current = { open: false, clarified: false }
    setAwaitingDecision(false)
    if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
      void audioContextRef.current.close()
      audioContextRef.current = null
    }
    callStateRef.current = 'ended'
    setCallState('ended')
    mutedRef.current = false
    setMuted(false)
    if (callback) {
      void api(`/callbacks/${encodeURIComponent(callback.id)}/end`, token || callback.callToken, {
        method: 'POST',
        body: JSON.stringify({ duration_seconds: duration }),
      }).catch(reason => {
        setError(formatErrorMessage(
          reason instanceof Error
            ? `Call ended, but its final status could not be saved: ${reason.message}`
            : reason,
          'Call ended, but its final status could not be saved.',
        ))
      })
    } else if (token && conversation) {
      void api('/patient/voice/end', token, {
        method: 'POST',
        body: JSON.stringify({ conversation_id: conversation, duration_seconds: duration }),
      }).catch(reason => {
        setError(formatErrorMessage(
          reason instanceof Error
            ? `Call ended, but its final status could not be saved: ${reason.message}`
            : reason,
          'Call ended, but its final status could not be saved.',
        ))
      })
    }
  }

  const resetCall = () => {
    holdingSpaceRef.current = false
    if (callStateRef.current !== 'ended') return
    identityCheckPendingRef.current = false
    callStateRef.current = 'idle'
    setCallState('idle')
    patientTokenRef.current = ''
    conversationIdRef.current = ''
    consentRef.current = false
    setPatientIdentifier('')
    setPatient(null)
    setConsent(false)
    speakerEnabledRef.current = true
    setSpeakerEnabled(true)
    setKeypadOpen(true)
    setDtmfInput('')
    setMessages([])
    setProcessingQuestion('')
    setFailedQuestion('')
    setSeconds(0)
    secondsRef.current = 0
    setConnectedAt(null)
    setError('')
    setNotice('')
    pendingConcernRef.current = null
    pendingResponsesRef.current = []
    responseDecisionRef.current = { open: false, clarified: false }
    setAwaitingDecision(false)
    setLastTicket(null)
    setTicketVisible(false)
  }

  const startCall = (event: FormEvent) => {
    event.preventDefault()
    if (callStateRef.current !== 'idle' || !consent) return
    consentRef.current = true
    callGenerationRef.current += 1
    identityCheckPendingRef.current = false
    const generation = callGenerationRef.current
    callTraceIdRef.current = `${generation}-call`
    callStartedAtRef.current = performance.now()
    verificationCompletedAtRef.current = 0
    verificationAttemptRef.current = 0
    turnSequenceRef.current = 0
    voiceTrace('call-started', callTraceIdRef.current)
    idFailuresRef.current = 0
    callerTokenRef.current = ''
    // Step one of every call: check the caller's number. It runs while the phone rings and always
    // completes before the Patient ID prompt.
    callerCheckRef.current = fetch(`${API}/patient/call/caller`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ caller_number: callerNumber }),
    })
      .then(response => response.ok ? response.json() as Promise<CallerCheck> : null)
      .catch(() => null)
    setError('')
    setNotice('')
    setSeconds(0)
    secondsRef.current = 0
    setConnectedAt(null)
    setPatientIdentifier('')
    setMessages([])
    setProcessingQuestion('')
    setFailedQuestion('')
    transition('calling')
    playTone([440, 480], 150)
    // Ask for microphone permission up front (inside the call gesture) and release it straight away.
    // The microphone is only opened again while the patient is recording a turn.
    if (navigator.mediaDevices?.getUserMedia) {
      navigator.mediaDevices.getUserMedia({ audio: true, video: false })
        .then(stream => stream.getTracks().forEach(track => track.stop()))
        .catch(() => undefined)
    }
    schedule(() => {
      if (callGenerationRef.current !== generation || callStateRef.current !== 'calling') return
      transition('ringing')
      const ring = () => playTone([440, 480], 1050)
      ring()
      ringIntervalRef.current = window.setInterval(ring, 1900)
    }, 350)
    schedule(() => {
      if (callGenerationRef.current !== generation || callStateRef.current !== 'ringing') return
      stopRinging()
      playTone([480], 180, 0.09)
      transition('connected')
      setConnectedAt(Date.now())
      void (async () => {
        const check = await callerCheckRef.current
        if (callGenerationRef.current !== generation || callStateRef.current !== 'connected') return
        if (!check) {
          setError('The call could not be connected. Please try again.')
          endCall()
          return
        }
        if (!check.registered) {
          await restrictCall(NOT_REGISTERED_MESSAGE, '/voice/not-registered.wav')
          return
        }
        callerTokenRef.current = check.caller_token
        const greeting = 'Thank you for calling Aiera Care. Please enter your Patient ID.'
        appendMessage('Aiera Care', greeting)
        transition('awaiting_patient_id')
        setKeypadOpen(true)
        void speakText(greeting, '/voice/welcome.wav')
      })()
    }, 3000)
  }

  useEffect(() => {
    if (!callback) return
    callGenerationRef.current += 1
    const generation = callGenerationRef.current
    callTraceIdRef.current = `${generation}-callback`
    callStartedAtRef.current = performance.now()
    consentRef.current = true
    conversationIdRef.current = callback.conversationId
    turnSequenceRef.current = 0
    idFailuresRef.current = 0
    callbackAckPendingRef.current = false
    callbackConsentRef.current = 'off'
    voiceTrace('callback-call-started', callTraceIdRef.current)
    transition('calling')
    transition('ringing')
    transition('connected')
    setConnectedAt(Date.now())
    const greeting = callback.greetingParts.join(' ')
    setMessages([{ speaker: 'Aiera Care', text: greeting, time: timestamp() }])
    transition('awaiting_patient_id')
    setKeypadOpen(true)
    void speakText(greeting, undefined, callTraceIdRef.current, 'response', {
      url: `${API}/callbacks/${encodeURIComponent(callback.id)}/tts`,
      token: callback.callToken,
      parts: callback.greetingParts,
    }, callback.tone ?? 'calm')
    return () => {
      // React StrictMode re-runs effects in development; let the call start again cleanly.
      callStateRef.current = 'idle'
      setCallState('idle')
    }
  }, [callback?.id])

  // Demo only: the browser cannot know a real caller ID, so the call screen simulates one from the
  // configured dummy numbers (or ?caller=<number> in the address).
  useEffect(() => {
    let active = true
    fetch(`${API}/patient/call/demo-numbers`)
      .then(response => response.ok ? response.json() : [])
      .then((numbers: DemoNumber[]) => {
        if (!active || !Array.isArray(numbers) || !numbers.length) return
        setDemoNumbers(numbers)
        const requested = new URLSearchParams(window.location.search).get('caller')
        setCallerNumber(requested || numbers[0].number)
      })
      .catch(() => { if (active) setCallerNumber(new URLSearchParams(window.location.search).get('caller') || '') })
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (connectedAt === null || callState === 'idle' || callState === 'ended') return
    const update = () => {
      const duration = Math.max(0, Math.floor((Date.now() - connectedAt) / 1000))
      secondsRef.current = duration
      setSeconds(duration)
    }
    update()
    const timer = window.setInterval(update, 1000)
    return () => window.clearInterval(timer)
  }, [connectedAt, callState])

  useEffect(() => {
    const down = (event: KeyboardEvent) => keyHandlersRef.current.down(event)
    const up = (event: KeyboardEvent) => keyHandlersRef.current.up(event)
    const away = () => keyHandlersRef.current.away()
    const hidden = () => { if (document.hidden) away() }
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    window.addEventListener('blur', away)
    document.addEventListener('visibilitychange', hidden)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', away)
      document.removeEventListener('visibilitychange', hidden)
    }
  }, [])

  // One continuous chat: follow new messages while the patient is at the bottom, and leave them alone once
  // they scroll up to review earlier ones. Their own new message always brings the view back down.
  const onStreamScroll = () => {
    const element = streamRef.current
    if (!element) return
    const near = isNearBottom(element.scrollTop, element.clientHeight, element.scrollHeight)
    stuckToBottomRef.current = near
    if (near) setShowJump(false)
  }
  const scrollToLatest = (smooth = true) => {
    const element = streamRef.current
    if (!element) return
    stuckToBottomRef.current = true
    setShowJump(false)
    element.scrollTo({ top: element.scrollHeight, behavior: smooth ? 'smooth' : 'auto' })
  }
  useEffect(() => {
    const element = streamRef.current
    if (!element) return
    const grew = messages.length > messageCountRef.current
    const newPatientMessage = grew && messages[messages.length - 1]?.speaker === 'You'
    messageCountRef.current = messages.length
    const frame = window.requestAnimationFrame(() => {
      if (shouldAutoScroll({ stuckToBottom: stuckToBottomRef.current, newPatientMessage })) scrollToLatest(grew)
      else if (grew) setShowJump(true)
    })
    return () => window.cancelAnimationFrame(frame)
  }, [messages.length, callState, streamedReply, ticketVisible, error])

  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(''), 6000)
    return () => window.clearTimeout(timer)
  }, [notice])

  useEffect(() => () => {
    callGenerationRef.current += 1
    clearCallTimers()
    requestAbortRef.current?.abort()
    transcribeAbortRef.current?.abort()
    cancelRecording('ended')
    stopSpeech()
    if (audioContextRef.current && audioContextRef.current.state !== 'closed') void audioContextRef.current.close()
    audioContextRef.current = null
  }, [])

  // Debug-only hook (open /patient?debug=1): run a pre-recorded audio file through the same
  // transcribe -> agent -> speech pipeline as a recorded turn. Not part of the patient flow.
  useEffect(() => {
    if (new URLSearchParams(window.location.search).get('debug') !== '1') return
    const debugWindow = window as typeof window & { __aieraVoiceDebug?: unknown }
    debugWindow.__aieraVoiceDebug = {
      state: () => callStateRef.current,
      submitAudioUrl: async (url: string) => {
        if (callStateRef.current !== 'ready') throw new Error(`Call is not ready for a turn (state: ${callStateRef.current})`)
        const blob = await (await fetch(url)).blob()
        await processRecordedAudio(blob, `${callTraceIdRef.current}-turn-${++turnSequenceRef.current}`)
        return callStateRef.current
      },
    }
    return () => { delete debugWindow.__aieraVoiceDebug }
  }, [])

  // ---------- Render ----------

  const clock = formatClock(seconds)
  const inConversation = ['ready', 'recording', 'transcribing', 'processing', 'speaking'].includes(callState)
  const preCallStatus: Partial<Record<CallState, string>> = {
    calling: 'Calling Aiera Care…',
    ringing: 'Ringing…',
    connected: 'Connected',
    awaiting_patient_id: 'Enter your hospital Patient ID',
    verifying_patient: 'Verifying your Patient ID…',
  }

  type MicView = 'ready' | 'arming' | 'recording' | 'processing' | 'speaking' | 'muted'
  const micView: MicView = muted ? 'muted'
    : callState === 'recording' ? (recordingLive ? 'recording' : 'arming')
      : callState === 'transcribing' || callState === 'processing' ? 'processing'
        : callState === 'speaking' ? 'speaking'
          : 'ready'
  const micChip: Record<MicView, string> = {
    ready: 'Ready to speak',
    arming: 'Starting microphone…',
    recording: 'Recording',
    processing: 'Processing',
    speaking: 'Agent speaking',
    muted: 'Muted',
  }
  const micHint: Record<MicView, string> = {
    ready: awaitingDecision ? 'Hold Space and say yes, no, or ask something else' : 'Hold the Spacebar to speak, release to send',
    arming: 'Getting the microphone ready…',
    recording: recordingMode === 'ptt' ? 'Release the Spacebar to send' : 'Speak now — tap to send, or pause and it sends itself',
    processing: callState === 'transcribing' ? 'Understanding what you said…' : 'Looking up your records…',
    speaking: 'Please listen. The microphone is off while I speak',
    muted: 'Unmute to speak',
  }

  const showHeader = !inConversation
  return <main className="patient-portal">
    <section className={`phone-call ${callState === 'idle' || callState === 'ended' ? 'phone-call-entry' : ''} ${inConversation ? 'phone-call-live' : ''}`} aria-label="Aiera Care patient phone call">
      {showHeader && <header className="phone-call-header">
        <a href="/hospital" aria-label="Back to portal selection" className="phone-back"><ArrowLeft /></a>
        <img src="/logo1-cropped.png" alt="" />
        <div className="phone-brand-title"><b>Aiera Care</b><span>+91 080 4400 1122</span></div>
        <div className="phone-status-icons" aria-hidden="true"><Signal /><Wifi /><Battery /></div>
      </header>}

      {inConversation && <>
        <header className="pc-call-bar">
          <span className="pc-call-avatar" aria-hidden="true">A</span>
          <div className="pc-call-bar-id">
            <b>Aiera Care</b>
            <small>{patient ? `Speaking with ${patient.name}` : 'Secure patient session'}</small>
          </div>
          <time className="pc-call-clock" aria-label={`Call duration ${clock}`}>{clock}</time>
        </header>

        <div className="pc-call-main">
          <section className="pc-convo" aria-label="Conversation">
            <div
              className="pc-stream"
              ref={streamRef}
              onScroll={onStreamScroll}
              role="log"
              aria-live="polite"
              aria-relevant="additions"
              aria-label="Conversation with Aiera Care"
              tabIndex={0}
            >
              {messages.map((message, index) => {
                const mine = message.speaker === 'You'
                const care = !mine && message.speaker !== 'Aiera Care'
                return <div key={`${message.time}-${index}`} className={`pc-row ${mine ? 'pc-row-you' : 'pc-row-agent'}`}>
                  <div className={`pc-bubble ${mine ? 'pc-bubble-you' : 'pc-bubble-agent'} ${care ? 'pc-bubble-care' : ''}`}>
                    {!mine && <small>{message.speaker}</small>}
                    <p>{message.text}</p>
                    {message.sources?.length ? <div className="phone-message-sources">Sources: {message.sources.map(source => <a key={source.url} href={source.url} target="_blank" rel="noreferrer">{source.source}: {source.title}</a>)}</div> : null}
                    <time>{message.time}</time>
                  </div>
                </div>
              })}
              {callState === 'transcribing' && <div className="pc-row pc-row-you"><div className="pc-bubble pc-bubble-you pc-bubble-pending"><p><span className="phone-spinner" /> Understanding what you said…</p></div></div>}
              {callState === 'processing' && <div className="pc-row pc-row-agent"><div className="pc-bubble pc-bubble-agent pc-bubble-pending">
                <p><span className="phone-spinner" /> {streamedReply || (processingQuestion ? 'Looking up your records…' : 'Thinking…')}</p>
              </div></div>}
              {lastTicket && ticketVisible && <TicketNotice ticket={lastTicket} />}
            </div>
            {showJump && <button type="button" className="pc-jump" onClick={() => scrollToLatest(true)}><ArrowDown /> Latest message</button>}

            {error && <div className="pc-convo-alert" role="alert">
              <span>{error}</span>
              {failedQuestion && <button type="button" onClick={retryFailedQuestion}>Try again</button>}
            </div>}
            {!error && notice && <div className="pc-convo-notice" role="status">{notice}</div>}
          </section>

          <div className="pc-turn-dock">
            <div className={`pc-turn-chip pc-chip-${micView}`} role="status" aria-live="polite">
              <span className="pc-turn-dot" />{micChip[micView]}
              {micView === 'recording' && <time>{formatClock(recordingSeconds)}</time>}
              {micView === 'recording' && <button type="button" className="pc-turn-cancel" onClick={() => cancelRecording('cancel')} aria-label="Cancel recording"><X /> Cancel</button>}
            </div>

            <div className="pc-dock-row">
              <button type="button" className={`pc-dock-small ${muted ? 'selected' : ''}`} onClick={toggleMute} aria-pressed={muted} aria-label={muted ? 'Unmute microphone' : 'Mute microphone'}>
                <span>{muted ? <MicOff /> : <Mic />}</span>{muted ? 'Unmute' : 'Mute'}
              </button>
              <button type="button" className={`pc-dock-small ${keypadOpen ? 'selected' : ''}`} onClick={() => setKeypadOpen(value => !value)} aria-pressed={keypadOpen} aria-label="Keypad">
                <span><Grid3x3 /></span>Keypad
              </button>
              <button
                type="button"
                className={`pc-mic-button pc-mic-${micView}`}
                onClick={handleMicrophoneButton}
                disabled={micView === 'processing' || micView === 'speaking' || micView === 'muted' || micView === 'arming'}
                aria-label={micView === 'recording' ? 'Stop recording and send' : micView === 'ready' ? 'Hold the Spacebar to speak, or tap to start recording' : micChip[micView]}
              >
                {micView === 'recording' ? <Square /> : micView === 'muted' ? <MicOff /> : <Mic />}
                {micView === 'recording' && <i className="pc-mic-pulse" aria-hidden="true" />}
                {(micView === 'processing' || micView === 'arming') && <i className="pc-mic-spin" aria-hidden="true" />}
              </button>
              <button type="button" className={`pc-dock-small ${speakerEnabled ? 'selected' : ''}`} onClick={toggleSpeaker} aria-pressed={speakerEnabled} aria-label={speakerEnabled ? 'Speaker on' : 'Earpiece'}>
                <span>{speakerEnabled ? <Volume2 /> : <VolumeX />}</span>{speakerEnabled ? 'Speaker' : 'Earpiece'}
              </button>
              <button type="button" className="pc-dock-small pc-dock-end" onClick={endCall} aria-label="End call">
                <span><PhoneOff /></span>End
              </button>
            </div>
            <p className="pc-turn-hint">{micHint[micView]}</p>
            {outputNotice && <span className="phone-output-notice" role="status">{outputNotice}</span>}
          </div>

          {keypadOpen && <div className="pc-keypad-sheet" aria-label="In-call keypad">
            <div className="phone-dtmf-display" aria-live="polite">{dtmfInput || ' '}</div>
            <div className="phone-key-grid">{keypad.map(key => <button key={key} type="button" onClick={() => pressKey(key)} aria-label={`Key ${key}`}><b>{key}</b></button>)}</div>
            <div className="pc-keypad-sheet-actions">
              {dtmfInput && <button type="button" className="phone-clear-dtmf" onClick={() => setDtmfInput('')}><Delete /> Clear tones</button>}
              <button type="button" className="phone-clear-dtmf" onClick={() => setKeypadOpen(false)}>Hide keypad</button>
            </div>
          </div>}
        </div>
      </>}

      <div className={`phone-call-body ${inConversation ? 'is-hidden' : ''}`}>
        {callState === 'idle' && !callback && <form className="phone-idle" onSubmit={startCall}>
          <div className="phone-contact-avatar"><Phone /></div>
          <p className="phone-eyebrow">AIERA MULTISPECIALITY</p>
          <h1>Patient Support</h1>
          <p className="phone-subtitle">Call the hospital assistant for help with your approved visit records.</p>
          <div className="phone-number-card"><span>Hospital number</span><b>+91 080 4400 1122</b></div>
          <label className="phone-caller">
            <span>Calling from <em>(demo caller ID)</em></span>
            <select value={callerNumber} onChange={event => setCallerNumber(event.target.value)} aria-label="Simulated caller number">
              {demoNumbers.map(item => <option key={item.number} value={item.number}>{item.number} · {item.label}</option>)}
              {callerNumber && !demoNumbers.some(item => item.number === callerNumber) && <option value={callerNumber}>{callerNumber}</option>}
            </select>
          </label>
          <label className="phone-consent"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} /><span>I agree to use my hospital record and microphone. My voice is recorded only while I hold the Spacebar (or tap the microphone) to speak and is processed on the hospital server for speech recognition.</span></label>
          {error && <p className="phone-error" role="alert">{error}</p>}
          <button className="phone-call-action" type="submit" disabled={!consent || !callerNumber} aria-label="Call Aiera Care"><Phone /></button>
          <span className="phone-action-caption">Call</span>
          <a className="phone-chat-link" href="/patient-chat"><MessageSquare /> Open Patient Chat</a>
        </form>}

        {callState === 'ended' && <div className="phone-ended">
          <div className="phone-contact-avatar"><PhoneOff /></div>
          <p className="phone-eyebrow">{callback ? 'CALLBACK ENDED' : 'CALL ENDED'} · {clock}</p>
          <h1>Aiera Care</h1>
          <p className="phone-subtitle">{callback ? 'The callback has ended. Its status and transcript are saved on the doctor\'s ticket.' : 'Your call has ended. Any confirmed care-team request remains available to the hospital team.'}</p>
          {lastTicket && <TicketNotice ticket={lastTicket} />}
          {error && <p className="phone-error" role="alert">{error}</p>}
          {callback
            ? <button className="phone-call-again" type="button" onClick={callback.onFinished}><Phone /> Back to standby</button>
            : <><button className="phone-call-again" type="button" onClick={resetCall}><Phone /> Call again</button>
              <a className="phone-chat-link" href="/patient-chat"><MessageSquare /> Return to Patient Portal</a></>}
        </div>}

        {!['idle', 'ended'].includes(callState) && !inConversation && <>
          <div className="phone-live-heading">
            <div className="phone-contact-avatar live">{callState === 'awaiting_patient_id' || callState === 'verifying_patient' ? <Phone /> : 'A'}</div>
            <h1>Aiera Care</h1>
            <p>+91 080 4400 1122</p>
            <div className="phone-live-status" aria-live="polite">
              <span className="phone-status-dot" />{preCallStatus[callState]}
              {connectedAt !== null && <time>{clock}</time>}
            </div>
          </div>

          {(callState === 'calling' || callState === 'ringing' || callState === 'connected') && <div className="phone-connecting" aria-live="polite">
            <span className={`phone-call-pulse ${callState}`}><Phone /></span>
            <strong>{preCallStatus[callState]}</strong>
            <span>{callState === 'connected' ? 'The hospital assistant is connecting…' : 'Aiera Care · +91 080 4400 1122'}</span>
          </div>}

          {(callState === 'awaiting_patient_id' || callState === 'verifying_patient') && <>
            <section className="phone-verification" aria-labelledby="phone-id-title">
              <div>
                <p className="phone-eyebrow">SECURE VERIFICATION</p>
                <h2 id="phone-id-title">Enter your Patient ID</h2>
                <p>Use the ID registered with your hospital. Your details stay hidden until verification succeeds.</p>
              </div>
              <div className="phone-id-display" aria-label={`Patient ID digits entered: ${patientIdentifier.length}`}>
                <input
                  className="phone-id-input"
                  value={patientIdentifier}
                  onChange={event => { setPatientIdentifier(event.target.value.replace(/[^A-Za-z0-9-]/g, '').toUpperCase().slice(0, 24)); setError('') }}
                  onKeyDown={event => { if (event.key === 'Enter') void verifyPatient() }}
                  placeholder="Enter ID"
                  aria-label="Patient ID (type it here or use the keypad)"
                  autoComplete="off"
                  disabled={callState === 'verifying_patient'}
                />
                {callState === 'verifying_patient' && <span className="phone-spinner" aria-label="Verifying" />}
              </div>
              {error && <p className="phone-error" role="alert">{error}</p>}
            </section>
            <div className="phone-keypad" aria-label="In-call keypad">
              <div className="phone-key-grid">{keypad.map(key => <button key={key} type="button" onClick={() => pressKey(key)} disabled={callState === 'verifying_patient'} aria-label={key === '*' ? 'Delete last digit' : key === '#' ? 'Submit Patient ID' : `Key ${key}`}><b>{key}</b>{/^[2-9]$/.test(key) && <small>{key === '2' ? 'ABC' : key === '3' ? 'DEF' : key === '4' ? 'GHI' : key === '5' ? 'JKL' : key === '6' ? 'MNO' : key === '7' ? 'PQRS' : key === '8' ? 'TUV' : 'WXYZ'}</small>}{key === '*' && <small>DELETE</small>}{key === '#' && <small>ENTER</small>}</button>)}</div>
              <button className="phone-verify-button" type="button" onClick={() => void verifyPatient()} disabled={!patientIdentifier || callState === 'verifying_patient'}>{callState === 'verifying_patient' ? 'Verifying…' : 'Verify Patient ID'}</button>
            </div>
          </>}

          <div className="phone-bottom-controls">
            <button className="phone-end-call" type="button" onClick={endCall} aria-label={['calling', 'ringing'].includes(callState) ? 'Cancel call' : 'End call'}><PhoneOff /></button>
            <span>{preCallStatus[callState]}</span>
          </div>
        </>}
      </div>
    </section>
  </main>
}

function TicketNotice({ ticket }: { ticket: PatientTicket }) {
  return <div className="phone-ticket-notice" role="status"><MessageSquare /><span><b>Request {ticket.id}</b><small>{ticket.priority} priority · {ticket.status}</small></span></div>
}
