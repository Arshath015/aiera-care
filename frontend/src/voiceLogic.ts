// Pure voice-conversation logic (no React, no browser APIs) so it can be unit tested with `npm test`.

export const normalizeSpeech = (value: string) => value.toLocaleLowerCase()
  .replace(/[’']/g, '')
  .replace(/[^a-z0-9\s]/g, ' ')
  .replace(/\s+/g, ' ')
  .trim()

export const matchesPatientName = (spoken: string, patientName: string) => {
  const normalizedName = normalizeSpeech(patientName)
  const normalizedSpoken = normalizeSpeech(spoken)
  return Boolean(normalizedName && ` ${normalizedSpoken} `.includes(` ${normalizedName} `))
}

export const hasIdentityConfirmationSignal = (spoken: string, patientName: string) => {
  const phrase = normalizeSpeech(spoken)
  const firstName = normalizeSpeech(patientName).split(' ')[0]
  return /\b(?:yes|yeah|yep|yup|correct|speaking)\b/.test(phrase)
    || matchesPatientName(spoken, patientName)
    || Boolean(firstName && ` ${phrase} `.includes(` ${firstName} `))
}

export const hasExplicitPatientNameClaim = (spoken: string) =>
  /\b(?:my name is|call me|i am|im|this is)\b/.test(normalizeSpeech(spoken))

export const isSimpleIdentityConfirmation = (spoken: string) =>
  /^(?:yes|yeah|yep|yup|correct|thats me|that is me|yes i am)$/.test(normalizeSpeech(spoken))


// "Oh, yes, please" is still a yes: hesitation words before the answer are ignored.
const LEADING_FILLERS = /^(?:(?:oh|uh+|um+|hm+|ah|er|well|so|alright|all right)\b[\s,.!-]*)+/i

export const formatErrorMessage = (reason: unknown, fallback: string): string => {
  const safeFallback = fallback.trim() && fallback.trim() !== '[object Object]'
    ? fallback.trim()
    : 'An unexpected error occurred.'
  const render = (value: unknown, seen: Set<object>): string | undefined => {
    if (typeof value === 'string') {
      const message = value.trim()
      return message && message !== '[object Object]' ? message : undefined
    }
    if (!value || typeof value !== 'object') return undefined
    if (seen.has(value)) return undefined
    seen.add(value)
    if (value instanceof Error) return render(value.message, seen)
    const record = value as { detail?: unknown; message?: unknown }
    const nestedMessage = render(record.detail, seen) || render(record.message, seen)
    if (nestedMessage) return nestedMessage
    try {
      const serialized = JSON.stringify(value)
      return serialized && serialized !== '{}' && serialized !== '[]' ? serialized : undefined
    } catch {
      return undefined
    }
  }
  return render(reason, new Set()) || safeFallback
}

// Natural spoken refusals and agreement while the agent is waiting for a doctor-request decision.
export const classifyEscalationResponse = (value: string): 'yes' | 'no' | 'unclear' => {
  const phrase = normalizeSpeech(value).replace(LEADING_FILLERS, '')
  if (/^(?:no|nope|nah)\b/.test(phrase)
    || /^(?:not now|not yet|not right now|maybe later|later|leave it(?: for now)?|cancel(?: it| that| this)?|no need|never ?mind|forget it|i(?: am|m) (?:fine|good|okay)|that(?:s| is) (?:fine|okay|all)|its fine|it is fine)$/.test(phrase)
    || /^(?:i )?(?:dont|do not) (?:want|need) (?:to )?(?:send|ask|contact|that|it)?(?: it| that| this| my question| my concern)?$/.test(phrase)
    || /^(?:please )?(?:dont|do not) (?:send|ask|contact)(?: it| that| this| my question| my concern)?$/.test(phrase)) {
    return 'no'
  }
  if (/^(?:(?:yes|yeah|yep|yup|sure|okay|ok|absolutely|of course|please)(?: |$))+$/.test(phrase)) return 'yes'
  if (/^(?:yes|yeah|yep|yup|sure|okay|ok|absolutely|definitely|of course|please|please do|do that|do it)(?: please)?(?: go ahead)?(?: and (?:send|ask|contact|forward|tell|inform|notify|let|raise|escalate)\b.*)?$/.test(phrase)
    || /^(?:yes|yeah|yep|yup|sure|okay|ok|absolutely|definitely|of course)(?: please)? (?:send|ask|contact|forward|tell|inform|notify|let|raise|escalate)\b.+$/.test(phrase)
    || /^(?:that would be (?:great|good|helpful|nice)|sounds good|go ahead|i would like that|id like that|i do|yes i do|i want that)(?: please)?$/.test(phrase)
    || /^(?:please )?(?:go ahead(?: and send (?:it|that|this))?|send (?:it|that|this|my question|my concern)(?: to (?:my |the )?(?:doctor|care team))?|ask (?:my |the )?(?:doctor|care team)|contact (?:my |the )?(?:doctor|care team)|let (?:my |the )?(?:doctor|care team) know|(?:kindly )?(?:inform|tell|notify) (?:my |the )?(?:doctor|care team)|(?:go ahead and )?(?:raise|escalate) (?:the |a )?(?:high[- ]priority )?(?:request|concern|it|this|that))$/.test(phrase)) {
    return 'yes'
  }
  return 'unclear'
}
// "read it", "what did the doctor say", "play the response" ... a request to hear the doctor's answer.
export const isReadResponseRequest = (value: string) => {
  const phrase = normalizeSpeech(value)
  return /\b(?:read|play|hear|tell|give|repeat)\b.{0,25}\b(?:response|reply|answer|message)\b/.test(phrase)
    || /\b(?:read|play|hear|repeat)(?: me)?(?: it| that| them)\b/.test(phrase)
    || /\bwhat (?:did|does|has) (?:the |my )?doctor (?:say|said|reply|replied|respond|responded)\b(?!.*\b(?:condition|visit|consultation|diagnosis|prescription|medicine|lotion))/.test(phrase)
    || /\b(?:doctor|care team)(?:s)? (?:response|reply|answer)\b/.test(phrase)
}
export const isTopicChangeIntro = (phrase: string) =>
  /\b(?:another question|different question|new question|one more question|i have a question|i have another|something else|ask something else|actually|hold on|wait|can i ask|let me ask)\b/.test(phrase)
export const isNewQuestionDuringEscalation = (value: string) => {
  const phrase = normalizeSpeech(value)
  const words = phrase.split(' ').filter(Boolean)
  const startsLikeQuestion = /^(?:what|when|where|why|how|which|who|can|could|should|would|is|are|do|does|did|will|may|before|after)\b/.test(phrase)
  return isTopicChangeIntro(phrase) || (startsLikeQuestion && words.length >= 3) || (value.includes('?') && words.length >= 3)
}


// Keep speech chunks around 60 characters, while buffering short punctuation fragments until they
// can be joined to a useful clause. Synthesis remains bounded to two requests at a time.
export const SPEECH_CHUNK_MAX_CHARS = 60
export const SPEECH_CHUNK_MIN_CHARS = 45
export const SPEECH_MAX_CHUNKS = 4
export const SPEECH_MAX_IN_FLIGHT = 2

export const splitLongSentence = (sentence: string): string[] => {
  if (sentence.length <= SPEECH_CHUNK_MAX_CHARS) return [sentence]
  const middle = sentence.length / 2
  let best = -1
  let bestIsComma = false
  for (const match of sentence.matchAll(/, | and | but | with | for | at | to | before | after | or /g)) {
    const at = match.index ?? 0
    if (at < 18 || at > sentence.length - 14) continue
    if (best < 0 || Math.abs(at - middle) < Math.abs(best - middle)) {
      best = at
      bestIsComma = match[0].startsWith(',')
    }
  }
  if (best < 0) return [sentence]
  const cut = bestIsComma ? best + 1 : best
  return [...splitLongSentence(sentence.slice(0, cut).trim()), ...splitLongSentence(sentence.slice(cut).trim())]
}
export const splitForSpeech = (text: string): string[] => {
  const sentences = text.replace(/\s+/g, ' ').trim().split(/(?<=[.!?])\s+/).filter(Boolean)
  const pieces = sentences.flatMap(splitLongSentence)
  const merged: string[] = []
  let buffered = ''
  for (const piece of pieces) {
    if (!buffered) {
      buffered = piece
      continue
    }
    if (buffered.length < SPEECH_CHUNK_MIN_CHARS || merged.length >= SPEECH_MAX_CHUNKS - 1) {
      buffered += ` ${piece}`
      continue
    }
    merged.push(buffered)
    buffered = piece
  }
  if (buffered.length < SPEECH_CHUNK_MIN_CHARS && merged.length) merged[merged.length - 1] += ` ${buffered}`
  else if (buffered) merged.push(buffered)
  return merged.length ? merged : [text]
}

export async function* prefetchInOrder<T>(
  chunks: readonly string[],
  synthesize: (chunk: string, index: number) => Promise<T>,
  maxInFlight = SPEECH_MAX_IN_FLIGHT,
): AsyncGenerator<T> {
  if (!Number.isInteger(maxInFlight) || maxInFlight < 1) {
    throw new RangeError('maxInFlight must be a positive integer')
  }
  const concurrency = Math.min(maxInFlight, SPEECH_MAX_IN_FLIGHT)
  const pending: Promise<T>[] = []
  let nextIndex = 0
  const startNext = () => {
    const index = nextIndex
    nextIndex += 1
    const request = Promise.resolve().then(() => synthesize(chunks[index], index))
    request.catch(() => undefined)
    pending.push(request)
  }

  while (nextIndex < chunks.length && pending.length < concurrency) startNext()
  while (pending.length) {
    const value = await pending.shift()!
    if (nextIndex < chunks.length) startNext()
    yield value
  }
}



// ---------- Spacebar push-to-talk ----------
// Pure decisions about what a key event should do, so the rules can be unit tested without a browser.

// Typing into a field must never start the microphone or be blocked.
export const isTypingTarget = (tagName: string | undefined, isContentEditable = false) =>
  isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes((tagName ?? '').toUpperCase())

export type PushToTalkKeyState = {
  code: string
  repeat?: boolean
  typing: boolean
  inCall: boolean      // the live conversation screen is showing
  canSpeak: boolean    // the call is ready for the patient's turn
  muted: boolean
  holding: boolean     // the Spacebar is already held for a recording
}

// 'start'  - begin recording (first press while ready)
// 'block'  - swallow the key (no page scroll, no button activation) but do nothing else
// 'ignore' - not ours: let the browser handle it normally
export const pushToTalkKeyDown = (event: PushToTalkKeyState): 'start' | 'block' | 'ignore' => {
  if (event.code !== 'Space' || event.typing || !event.inCall) return 'ignore'
  if (event.repeat || event.holding) return 'block'       // key auto-repeat never restarts or stops anything
  if (event.canSpeak && !event.muted) return 'start'
  return 'block'                                           // busy (processing / agent speaking) or muted
}

// 'stop'   - the held key was released: stop recording and send it
// 'block'  - a stray Space release during the call: swallow it
// 'ignore' - not ours
export const pushToTalkKeyUp = (event: { code: string; typing: boolean; inCall: boolean; holding: boolean }): 'stop' | 'block' | 'ignore' => {
  if (event.code !== 'Space' || event.typing) return 'ignore'
  if (event.holding) return 'stop'
  return event.inCall ? 'block' : 'ignore'
}

// ---------- Chat-style scrolling ----------
// Follow new messages only while the patient is already reading the latest ones. If they scrolled up to
// review earlier messages, never pull them back down.
export const NEAR_BOTTOM_PX = 72
export const isNearBottom = (scrollTop: number, clientHeight: number, scrollHeight: number, threshold = NEAR_BOTTOM_PX) =>
  scrollHeight - scrollTop - clientHeight <= threshold

export const shouldAutoScroll = (options: { stuckToBottom: boolean; newPatientMessage: boolean }) =>
  options.stuckToBottom || options.newPatientMessage


// "Yes, please send, and how long will it take?" -> confirmation "Yes, please send" + the question still to answer.
// A bare "yes please" has no question. Mirrors split_confirmation() in the backend.
const CONFIRM_START = /^(?:yes|yeah|yep|yup|sure|okay|ok|please|go ahead|do it|absolutely|of course|(?:kindly )?(?:inform|tell|notify) (?:my |the )?(?:doctor|care team)|let (?:my |the )?(?:doctor|care team) know|(?:raise|escalate) (?:the |a )?(?:high[- ]priority )?(?:request|concern|it|this|that))\b/i
const CONFIRM_WORDS = /^(?:(?:yes|yeah|yep|yup|sure|okay|ok|absolutely|of course|please|kindly|go ahead|do it|and|also|then|let (?:my |the )?(?:doctor|care team) know|(?:inform|tell|notify) (?:my |the )?(?:doctor|care team)|raise (?:the |a )?(?:high[- ]priority )?(?:request|concern|it|this|that)|raise (?:it|this|that) as (?:a )?high[- ]priority(?: request)?|escalate (?:the )?(?:request|concern|it|this|that)|send(?: it| that| this| my question| my concern)?|ask(?: him| her| them| my doctor| the doctor| the care team)?|forward(?: it| that)?|pass(?: it| that| this)? on)\b[\s,. -]*)+/i
export const splitConfirmation = (value: string): { confirmed: boolean; confirmation: string; rest: string } => {
  const original = value.replace(/\s+/g, ' ').trim()
  const cleaned = original.replace(LEADING_FILLERS, '')
  if (!CONFIRM_START.test(cleaned)) return { confirmed: false, confirmation: '', rest: original }
  const matched = cleaned.match(CONFIRM_WORDS)
  const confirmation = matched ? matched[0].replace(/[\s,.-]+$/, '').replace(/[\s,]+(?:and|also|then)$/i, '') : cleaned
  let rest = matched ? cleaned.slice(matched[0].length).replace(/^[\s,.-]+|[\s,.-]+$/g, '') : ''
  // Two stray words ("yes I do") are still just an agreement; a real follow-up is longer or is a question.
  if (rest.split(' ').filter(Boolean).length < 3 && !rest.includes('?')) rest = ''
  return { confirmed: true, confirmation: confirmation || cleaned, rest }
}

// Varied wording: the same line is never used for every patient or every turn. Deterministic for a given seed.
export const pickVariant = (options: string[], seed: string) => {
  let hash = 0
  for (const character of seed) hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  return options[hash % options.length]
}

// A reply that already ends by asking something is not followed by a second question.
export const withDoctorOffer = (reply: string) =>
  reply.trim().endsWith('?') ? reply : `${reply} Would you like me to ask your doctor about this?`
