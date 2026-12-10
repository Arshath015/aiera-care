import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  classifyEscalationResponse, formatErrorMessage, hasExplicitPatientNameClaim, hasIdentityConfirmationSignal,
  isNearBottom, isNewQuestionDuringEscalation, isReadResponseRequest, isSimpleIdentityConfirmation, isTypingTarget,
  matchesPatientName, pickVariant, prefetchInOrder, pushToTalkKeyDown, pushToTalkKeyUp, shouldAutoScroll,
  splitConfirmation, splitForSpeech, withDoctorOffer,
} from './voiceLogic.ts'

test('natural spoken agreement and refusal are understood', () => {
  for (const yes of [
    'Yes', 'yes please', 'Sure', 'go ahead', 'Yes, please.', 'that would be great', 'send it to my doctor',
    'Yes, please let my doctor know', 'Kindly inform the doctor', 'Go ahead and raise the high priority request',
  ]) {
    assert.equal(classifyEscalationResponse(yes), 'yes', yes)
  }
  for (const no of ['No', 'Not now.', 'maybe later', 'no thanks', 'never mind', "I'm fine"]) {
    assert.equal(classifyEscalationResponse(no), 'no', no)
  }
  assert.equal(classifyEscalationResponse('what about the lotion'), 'unclear')
})

test('structured errors are extracted safely and never become [object Object]', () => {
  assert.equal(formatErrorMessage({ detail: { message: 'A request is already pending.' } }, 'Fallback'),
    'A request is already pending.')
  assert.equal(formatErrorMessage({ message: 'The service is unavailable.' }, 'Fallback'),
    'The service is unavailable.')
  assert.equal(formatErrorMessage({ errors: [{ message: 'Invalid input.' }] }, 'Fallback'),
    '{"errors":[{"message":"Invalid input."}]}')
  assert.equal(formatErrorMessage('[object Object]', 'Fallback'), 'Fallback')
  assert.notEqual(formatErrorMessage({ detail: 'Request failed.' }, 'Fallback'), '[object Object]')
})

test('the patient can ask the agent to read the doctor response', () => {
  for (const phrase of [
    'Yes please read it', 'Read the response', 'read it to me', 'What did the doctor say?',
    "Please read the doctor's response", 'tell me the answer',
  ]) {
    assert.equal(isReadResponseRequest(phrase), true, phrase)
  }
})

test('ordinary questions are not mistaken for a request to read the doctor response', () => {
  for (const phrase of [
    'Can you tell me what the doctor prescribed', 'When should I come back', 'What did the doctor say about my condition',
    'No', 'Should I clean my foot before applying the lotion',
  ]) {
    assert.equal(isReadResponseRequest(phrase), false, phrase)
  }
})

test('a new question or "actually I have another question" is recognised as moving on', () => {
  assert.equal(isNewQuestionDuringEscalation('Actually I have another question'), true)
  assert.equal(isNewQuestionDuringEscalation('When should I come back for the follow up'), true)
  assert.equal(isNewQuestionDuringEscalation('yes'), false)
})

test('long replies are spoken in short chunks so speech starts sooner', () => {
  const reply = 'Your doctor prescribed cetirizine 10 mg tablets to take at night for three days and calamine lotion for local application.'
  const chunks = splitForSpeech(reply)
  assert.ok(chunks.length >= 2 && chunks.length <= 4)
  assert.ok(chunks[0].length <= 60, `first chunk too long: ${chunks[0]}`)
  assert.equal(chunks.join(' ').replace(/\s+/g, ' '), reply, 'no words may be lost or reordered')
})

test('short replies and the greeting stay a single chunk', () => {
  assert.deepEqual(splitForSpeech('Welcome, Arun. How can I help?'), ['Welcome, Arun. How can I help?'])
  assert.deepEqual(splitForSpeech('Hello, how can I help you today?'), ['Hello, how can I help you today?'])
  assert.deepEqual(splitForSpeech('Your doctor advised you to follow up after 5 days.'), ['Your doctor advised you to follow up after 5 days.'])
})

test('identity confirmation must match the verified patient or be a simple affirmative', () => {
  assert.equal(matchesPatientName('Yes, I am Workflow Test Patient.', 'Workflow Test Patient'), true)
  assert.equal(matchesPatientName("Yes, I'm Alderman.", 'Workflow Test Patient'), false)
  assert.equal(isSimpleIdentityConfirmation('Yes'), true)
  assert.equal(isSimpleIdentityConfirmation("Yes, I'm Alderman"), false)
})

test('combined identity confirmation keeps the full utterance eligible for the agent', () => {
  const turn = 'Yes, this is Workflow Test Patient, my leg is bleeding'
  assert.equal(hasIdentityConfirmationSignal(turn, 'Workflow Test Patient'), true)
  assert.equal(hasIdentityConfirmationSignal('Correct, my itching is worse', 'Workflow Test Patient'), true)
  assert.equal(hasIdentityConfirmationSignal('Workflow, my leg is bleeding', 'Workflow Test Patient'), true)
  assert.equal(hasExplicitPatientNameClaim("I'm Alderman"), true)
  assert.equal(hasExplicitPatientNameClaim('my leg is bleeding'), false)
})

test('TTS prefetch preserves chunk order and caps concurrent synthesis at two', async () => {
  const chunks = ['one', 'two', 'three', 'four']
  const started: number[] = []
  const spoken: string[] = []
  let inFlight = 0
  let maximumInFlight = 0

  for await (const result of prefetchInOrder(chunks, async (chunk, index) => {
    started.push(index)
    inFlight += 1
    maximumInFlight = Math.max(maximumInFlight, inFlight)
    await new Promise(resolve => setTimeout(resolve, 5))
    inFlight -= 1
    return `${index}:${chunk}`
  }, 3)) {
    spoken.push(result)
  }

  assert.deepEqual(started, [0, 1, 2, 3])
  assert.deepEqual(spoken, ['0:one', '1:two', '2:three', '3:four'])
  assert.equal(maximumInFlight, 2)
})

const key = (overrides = {}) => ({ code: 'Space', repeat: false, typing: false, inCall: true, canSpeak: true, muted: false, holding: false, ...overrides })

test('pressing Space while the call is ready starts recording', () => {
  assert.equal(pushToTalkKeyDown(key()), 'start')
})

test('key auto-repeat and a second press while holding never restart the recording', () => {
  assert.equal(pushToTalkKeyDown(key({ repeat: true, holding: true })), 'block')
  assert.equal(pushToTalkKeyDown(key({ repeat: true })), 'block')
  assert.equal(pushToTalkKeyDown(key({ holding: true })), 'block')
})

test('Space is swallowed (no page scroll or button click) but does not record while the agent is busy or the mic is muted', () => {
  assert.equal(pushToTalkKeyDown(key({ canSpeak: false })), 'block')
  assert.equal(pushToTalkKeyDown(key({ muted: true })), 'block')
})

test('Space is left alone while typing and outside the live conversation', () => {
  assert.equal(pushToTalkKeyDown(key({ typing: true })), 'ignore')
  assert.equal(pushToTalkKeyDown(key({ inCall: false })), 'ignore')
  assert.equal(pushToTalkKeyDown(key({ code: 'Enter' })), 'ignore')
  assert.equal(pushToTalkKeyUp({ code: 'Space', typing: true, inCall: true, holding: true }), 'ignore')
  assert.equal(pushToTalkKeyUp({ code: 'KeyA', typing: false, inCall: true, holding: true }), 'ignore')
})

test('releasing Space stops and sends the recording; a stray release is swallowed', () => {
  assert.equal(pushToTalkKeyUp({ code: 'Space', typing: false, inCall: true, holding: true }), 'stop')
  assert.equal(pushToTalkKeyUp({ code: 'Space', typing: false, inCall: true, holding: false }), 'block')
  assert.equal(pushToTalkKeyUp({ code: 'Space', typing: false, inCall: false, holding: false }), 'ignore')
})

test('input fields, text areas and editable regions count as typing', () => {
  assert.equal(isTypingTarget('input'), true)
  assert.equal(isTypingTarget('TEXTAREA'), true)
  assert.equal(isTypingTarget('DIV', true), true)
  assert.equal(isTypingTarget('BUTTON'), false)
  assert.equal(isTypingTarget(undefined), false)
})

test('the chat follows new messages only while the patient is reading the latest ones', () => {
  assert.equal(isNearBottom(900, 400, 1300), true)       // at the bottom
  assert.equal(isNearBottom(840, 400, 1300), true)       // within the threshold
  assert.equal(isNearBottom(200, 400, 1300), false)      // scrolled up to review earlier messages
  assert.equal(shouldAutoScroll({ stuckToBottom: true, newPatientMessage: false }), true)
  assert.equal(shouldAutoScroll({ stuckToBottom: false, newPatientMessage: false }), false)
  assert.equal(shouldAutoScroll({ stuckToBottom: false, newPatientMessage: true }), true)
})

test('"yes please send, and how long will it take?" is a confirmation plus a question to answer in the same turn', () => {
  const split = splitConfirmation('Yes, please send, and how long will it take?')
  assert.equal(split.confirmed, true)
  assert.equal(split.confirmation, 'Yes, please send')
  assert.equal(split.rest, 'how long will it take?')
  assert.equal(splitConfirmation('Yes please send and will the doctor call me').rest, 'will the doctor call me')
})

test('a bare agreement has no question attached, and a non-agreement is untouched', () => {
  for (const bare of ['Yes, please send.', 'yes please', 'Sure, go ahead', 'yes I do']) {
    const split = splitConfirmation(bare)
    assert.equal(split.confirmed, true, bare)
    assert.equal(split.rest, '', bare)
  }
  assert.deepEqual(splitConfirmation('How long will it take?'), { confirmed: false, confirmation: '', rest: 'How long will it take?' })
  assert.deepEqual(splitConfirmation('Let me know when I can come'), {
    confirmed: false,
    confirmation: '',
    rest: 'Let me know when I can come',
  })
  assert.equal(splitConfirmation('Kindly inform the doctor').confirmed, true)
})

test('wording varies by seed but is stable for the same seed', () => {
  const options = ['one', 'two', 'three']
  assert.equal(pickVariant(options, 'TKT-A'), pickVariant(options, 'TKT-A'))
  assert.ok(new Set(['TKT-A', 'TKT-B', 'TKT-C', 'TKT-D', 'TKT-E', 'TKT-F'].map(seed => pickVariant(options, seed))).size > 1)
})

test('the doctor offer is added only when the reply does not already ask a question', () => {
  assert.equal(withDoctorOffer('Shall I mark this high priority?'), 'Shall I mark this high priority?')
  assert.equal(withDoctorOffer('Your record does not cover that.'),
    'Your record does not cover that. Would you like me to ask your doctor about this?')
})

test('a yes that starts with a hesitation word is still a yes', () => {
  for (const yes of ['Oh, yes, please', 'Um, yes please', 'Well, okay', 'Uh yeah sure']) {
    assert.equal(classifyEscalationResponse(yes), 'yes', yes)
    assert.equal(splitConfirmation(yes).confirmed, true, yes)
  }
  assert.equal(classifyEscalationResponse('Oh no'), 'no')
  assert.equal(splitConfirmation('So, what is my dose?').confirmed, false)
})
