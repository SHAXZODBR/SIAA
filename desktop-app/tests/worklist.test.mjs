/**
 * Unit tests for src/services/worklist.ts.
 * Run: cd desktop-app && npm test
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTs, i18nKeys, readText } from './_loadTs.mjs';

const m = await loadTs('src/services/worklist.ts');
const S = (id, extra = {}) => ({ id, patientId: '9000001', ...extra });

test('new studies from the server are put in front, known ones are left untouched', () => {
  const current = [S('a', { restored: false, note: 'in memory' }), S('b')];
  const res = m.mergeNewStudies(current, [S('c'), S('a', { note: 'server copy' }), S('d')]);
  assert.equal(res.added, 2);
  assert.deepEqual(res.studies.map((s) => s.id), ['c', 'd', 'a', 'b']);
  assert.equal(res.studies[2].note, 'in memory');
});

test('nothing new returns the same list object, so nothing re-renders', () => {
  const current = [S('a'), S('b')];
  const res = m.mergeNewStudies(current, [S('b'), S('a')]);
  assert.equal(res.added, 0);
  assert.equal(res.studies, current);
  assert.equal(m.mergeNewStudies(current, []).studies, current);
});

test('rows without an id and repeated rows are ignored', () => {
  const res = m.mergeNewStudies([], [S('x'), S(''), null, S('x'), S('y')]);
  assert.deepEqual(res.studies.map((s) => s.id), ['x', 'y']);
  assert.equal(res.added, 2);
});

test('the app asks for the list once a minute and tells the user in their language', () => {
  const app = readText('src/App.tsx');
  assert.ok(app.includes('const WORKLIST_POLL_MS = 60000;'));
  assert.ok(app.includes('setInterval(refresh, WORKLIST_POLL_MS)'));
  for (const lang of ['en', 'ru', 'uz']) assert.ok(i18nKeys(lang).has('health.studiesArrived'), lang);
});
