import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  TICKET_STATUSES, compactTime, isResolvedStatus, matchesPhoneFilter, phoneCallNeedsAttention, statusTone,
} from './escalationLogic.ts'

test('the status dropdown offers the full ticket lifecycle in order', () => {
  assert.deepEqual([...TICKET_STATUSES], ['Open', 'Assigned', 'In Review', 'Awaiting Patient', 'Resolved', 'Closed', 'Reopened'])
})

test('only Resolved and Closed count as resolved', () => {
  for (const status of TICKET_STATUSES) {
    assert.equal(isResolvedStatus(status), status === 'Resolved' || status === 'Closed', status)
  }
})

test('status badges use one tone per lifecycle stage', () => {
  assert.equal(statusTone('Open'), 'open')
  assert.equal(statusTone('In Review'), 'open')
  assert.equal(statusTone('Awaiting Patient'), 'waiting')
  assert.equal(statusTone('Reopened'), 'reopened')
  assert.equal(statusTone('Resolved'), 'done')
  assert.equal(statusTone('Closed'), 'done')
})

test('a call with an open escalation is unresolved; a resolved or closed one is not', () => {
  const call = { status: 'Escalated' }
  assert.equal(phoneCallNeedsAttention(call, { status: 'Open' }), true)
  assert.equal(phoneCallNeedsAttention(call, { status: 'Awaiting Patient' }), true)
  assert.equal(phoneCallNeedsAttention(call, { status: 'Reopened' }), true)
  assert.equal(phoneCallNeedsAttention(call, { status: 'Resolved' }), false)
  assert.equal(phoneCallNeedsAttention(call, { status: 'Closed' }), false)
})

test('a call without an escalation only needs attention when it is marked Escalated', () => {
  assert.equal(phoneCallNeedsAttention({ status: 'Resolved' }, null), false)
  assert.equal(phoneCallNeedsAttention({ status: 'Active' }, undefined), false)
  assert.equal(phoneCallNeedsAttention({ status: 'Escalated' }, null), true)
})

test('the conversation dropdown filters Unresolved, Resolved and All correctly', () => {
  assert.equal(matchesPhoneFilter(true, 'unresolved'), true)
  assert.equal(matchesPhoneFilter(false, 'unresolved'), false)
  assert.equal(matchesPhoneFilter(false, 'resolved'), true)
  assert.equal(matchesPhoneFilter(true, 'resolved'), false)
  assert.equal(matchesPhoneFilter(true, 'all'), true)
  assert.equal(matchesPhoneFilter(false, 'all'), true)
})

test('chat timestamps are compacted to HH:MM', () => {
  assert.equal(compactTime('10:00:14'), '10:00')
  assert.equal(compactTime('2026-11-30 15:00'), '15:00')
  assert.equal(compactTime('9:05:01'), '9:05')
  assert.equal(compactTime(''), '')
  assert.equal(compactTime(undefined), '')
  assert.equal(compactTime('yesterday'), 'yesterday')
})
