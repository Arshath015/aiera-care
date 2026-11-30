import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  CALLBACK_STATUSES, SMS_DEMO_ONLY, SMS_PENDING, callbackTimeline, callbackTime, callbackTone, formatCountdown,
  isActiveCallback, isCallbackClosing, outcomeSummary, ringSecondsLeft, verificationLabel,
} from './callbackLogic.ts'
import type { CallbackSummary } from './callbackLogic.ts'

test('every callback state is supported, including the scheduled retry and the final Not Answered', () => {
  assert.deepEqual([...CALLBACK_STATUSES], ['Pending', 'Scheduled', 'Ringing', 'Accepted', 'Declined', 'No Answer', 'Not Answered', 'Completed', 'Failed'])
})

test('Pending, Scheduled, Ringing and Accepted callbacks are active (block duplicates and keep polling)', () => {
  for (const status of CALLBACK_STATUSES) {
    assert.equal(isActiveCallback(status), ['Pending', 'Scheduled', 'Ringing', 'Accepted'].includes(status), status)
  }
})

test('badge tones separate live, completed, failed and unanswered calls', () => {
  assert.equal(callbackTone('Ringing'), 'live')
  assert.equal(callbackTone('Completed'), 'done')
  assert.equal(callbackTone('Failed'), 'bad')
  assert.equal(callbackTone('Declined'), 'muted')
  assert.equal(callbackTone('No Answer'), 'muted')
  assert.equal(callbackTone('Scheduled'), 'live')
  assert.equal(callbackTone('Not Answered'), 'bad')
})

test('the retry countdown is shown as minutes and seconds', () => {
  assert.equal(formatCountdown(1800), '30:00')
  assert.equal(formatCountdown(1751), '29:11')
  assert.equal(formatCountdown(59), '00:59')
  assert.equal(formatCountdown(3725), '1:02:05')
  assert.equal(formatCountdown(-4), '00:00')
})

test('the SMS follow-up statuses use the demo-only wording', () => {
  assert.equal(SMS_PENDING, 'SMS notification pending')
  assert.equal(SMS_DEMO_ONLY, 'SMS not sent \u2014 demo only')
})

test('the outcome line explains where the retry sequence stands', () => {
  assert.match(outcomeSummary({ status: 'Scheduled', attempt: 2, trigger: 'automatic retry' }), /retry is scheduled/)
  assert.equal(outcomeSummary({ status: 'Not Answered', attempt: 2, trigger: 'automatic retry' }), 'Neither call was answered.')
  assert.equal(outcomeSummary({ status: 'Completed', attempt: 1, trigger: 'response saved' }), '')
})

test('the timeline lists the retry time for the automatic retry only', () => {
  const retry = { status: 'Scheduled', trigger: 'automatic retry', created_at: '2026-11-30T15:00:00', scheduled_for: '2026-11-30T15:30:00' } as CallbackSummary
  assert.deepEqual(callbackTimeline(retry).map(step => `${step.label} ${step.time}`), ['Requested 15:00', 'Retry due 15:30'])
})

test('times are compacted for the call timeline', () => {
  assert.equal(callbackTime('2026-11-30T15:04:05'), '15:04')
  assert.equal(callbackTime(null), '')
  const callback = {
    status: 'Completed', created_at: '2026-11-30T15:00:00', ringing_at: '2026-11-30T15:00:02',
    answered_at: '2026-11-30T15:00:09', ended_at: '2026-11-30T15:02:40',
  } as CallbackSummary
  assert.deepEqual(callbackTimeline(callback).map(step => step.label), ['Requested', 'Ringing', 'Answered', 'Completed'])
  assert.deepEqual(callbackTimeline({ status: 'No Answer', created_at: '2026-11-30T15:00:00', ended_at: '2026-11-30T15:00:35' } as CallbackSummary).map(step => step.label), ['Requested', 'Ended'])
})

test('verification results are described plainly for the doctor', () => {
  assert.equal(verificationLabel({ verification_result: 'Verified', verification_attempts: 1 }), 'Verified')
  assert.equal(verificationLabel({ verification_result: 'Verified', verification_attempts: 2 }), 'Verified (attempt 2)')
  assert.equal(verificationLabel({ verification_result: 'Locked', verification_attempts: 3 }), 'Not verified · locked after 3 attempts')
  assert.equal(verificationLabel({ verification_result: 'Not started', verification_attempts: 0 }), 'Not started')
})

test('"no", "that is all" and "thank you" end the call; real questions do not', () => {
  for (const phrase of ['No', 'no thanks', "That's all", 'Thank you.', 'nothing else', "I'm good", "No, that's all doctor"]) {
    assert.equal(isCallbackClosing(phrase), true, phrase)
  }
  for (const phrase of ['Can I take paracetamol with it?', 'When should I come back', 'no I have another question', 'yes']) {
    assert.equal(isCallbackClosing(phrase), false, phrase)
  }
})

test('the ring countdown never goes below zero', () => {
  assert.equal(ringSecondsLeft(0, 10_000, 30), 20)
  assert.equal(ringSecondsLeft(0, 45_000, 30), 0)
})
