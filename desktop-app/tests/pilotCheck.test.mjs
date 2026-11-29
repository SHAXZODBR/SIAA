/**
 * Unit tests for src/services/pilotCheck.ts: the pure logic behind the pilot
 * check card (Findings tab) and the pilot page in Preferences.
 *
 * Run: cd desktop-app && npm test
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTs, i18nKeys, readText } from './_loadTs.mjs';

const m = await loadTs('src/services/pilotCheck.ts');

test('every reading, finding class and age band has wording in all three languages', () => {
  const keys = [
    ...Object.values(m.PILOT_READING_KEYS), ...Object.values(m.PILOT_CLASS_KEYS), ...Object.values(m.PILOT_BAND_KEYS),
  ];
  assert.equal(keys.length, 3 + 7 + 3);
  for (const lang of ['en', 'ru', 'uz']) {
    const have = i18nKeys(lang);
    for (const k of keys) assert.ok(have.has(k), `${lang} lacks ${k}`);
  }
});

test('the choices offered are exactly the ones the server accepts', () => {
  const server = readText('../src/inference/pilot_log.py');
  const tuple = (name) => [...new RegExp(`^${name} = \\(([^)]*)\\)`, 'm').exec(server)[1].matchAll(/'([^']+)'/g)].map((x) => x[1]);
  assert.deepEqual(m.PILOT_READINGS, tuple('READINGS'));
  assert.deepEqual(m.PILOT_FINDING_CLASSES, tuple('FINDING_CLASSES'));
  assert.deepEqual(Object.keys(m.PILOT_BAND_KEYS), tuple('AGE_BANDS'));
});

test('only roles that may sign a report may save a reading', () => {
  assert.equal(m.canSavePilotCheck('radiologist'), true);
  assert.equal(m.canSavePilotCheck(' Admin '), true);
  assert.equal(m.canSavePilotCheck('technician'), false);
  assert.equal(m.canSavePilotCheck(null), false);
});

test('parsePilotCheck maps the server row and refuses a malformed one', () => {
  const c = m.parsePilotCheck({
    study_id: 's-9000001', reading: 'abnormal', finding_class: 'stroke', priority_finding: true,
    decision: 'agree', ai_flag: true, model_fingerprint: 'aaaabbbbcccc', updated_at: '2031-01-05T10:00:00',
  });
  assert.deepEqual(c, {
    studyId: 's-9000001', reading: 'abnormal', findingClass: 'stroke', priorityFinding: true,
    decision: 'agree', aiFlag: true, modelFingerprint: 'aaaabbbbcccc', updatedAt: '2031-01-05T10:00:00',
  });
  const n = m.parsePilotCheck({ study_id: 'x', reading: 'normal', finding_class: 'cancer', priority_finding: 0, ai_flag: null });
  assert.equal(n.findingClass, null);        // unknown class is dropped, not shown
  assert.equal(n.priorityFinding, null);     // 0 is not a boolean answer
  assert.equal(n.decision, 'na');
  assert.equal(m.parsePilotCheck(null), null);
  assert.equal(m.parsePilotCheck({ reading: 'maybe' }), null);
  assert.equal(m.parsePilotCheck([]), null);
});

const SUMMARY = {
  model_fingerprint: 'aaaabbbbcccc', checked: 23, scored: 20, scored_abnormal: 10, scored_normal: 10,
  not_scored: 3, other_versions: 1,
  sensitivity: { k: 8, n: 10, value: 0.8, ci: [0.49, 0.94] },
  specificity: { k: 3, n: 10, value: 0.3, ci: [0.11, 0.6] },
  ppv: { k: 8, n: 15, value: 0.5333 }, npv: { k: 3, n: 5, value: 0.6 }, flag_rate: { k: 15, n: 20, value: 0.75 },
  by_age_band: [
    { band: 'under 40', checked: 7, sensitivity: { k: 0, n: 2, value: 0 }, specificity: { k: 3, n: 5, value: 0.6 } },
    { band: '40-59', checked: 7, sensitivity: { k: 2, n: 2, value: 1 }, specificity: { k: 0, n: 5, value: 0 } },
    { band: '60+', checked: 6, sensitivity: { k: 6, n: 6, value: 1 }, specificity: { k: 0, n: 0, value: null } },
  ],
  age_rule_40_or_more: { sensitivity: { k: 8, n: 10, value: 0.8 }, specificity: { k: 5, n: 10, value: 0.5 } },
  priority_flagged: { k: 6, n: 8, value: 0.75 }, other_flagged: { k: 9, n: 12, value: 0.75 },
  targets: { checked: 100, normal: 40, sensitivity: 0.85, specificity: 0.4,
    enough_studies: false, sensitivity_met: false, specificity_met: false },
};

test('parsePilotSummary keeps the figures and refuses another shape', () => {
  const s = m.parsePilotSummary(SUMMARY);
  assert.equal(s.scored, 20);
  assert.deepEqual(s.sensitivity, { k: 8, n: 10, value: 0.8, ci: [0.49, 0.94] });
  assert.deepEqual(s.flagRate, { k: 15, n: 20, value: 0.75, ci: null });
  assert.equal(s.byAgeBand.length, 3);
  assert.equal(s.byAgeBand[2].specificity.value, null);
  assert.deepEqual(s.ageRule.specificity, { k: 5, n: 10, value: 0.5, ci: null });
  assert.deepEqual(s.targets, {
    checked: 100, normal: 40, sensitivity: 0.85, specificity: 0.4,
    enoughStudies: false, sensitivityMet: false, specificityMet: false,
  });
  assert.equal(m.parsePilotSummary({ detail: 'Not Found' }), null);
  assert.equal(m.parsePilotSummary(null), null);
  // an empty log: no rate is invented, "met" stays unknown
  const empty = m.parsePilotSummary({
    checked: 0, sensitivity: { k: 0, n: 0, value: null, ci: null }, specificity: { k: 0, n: 0, value: null, ci: null },
    targets: { checked: 100, normal: 40, sensitivity: 0.85, specificity: 0.4, enough_studies: false,
      sensitivity_met: null, specificity_met: null },
  });
  assert.equal(empty.sensitivity.value, null);
  assert.equal(empty.targets.sensitivityMet, null);
  assert.deepEqual(empty.byAgeBand, []);
});

test('figures are formatted without inventing precision', () => {
  assert.equal(m.formatShare(0.8333), '83%');
  assert.equal(m.formatShare(null), '—');
  assert.equal(m.formatRate({ k: 8, n: 10, value: 0.8, ci: null }), '8 / 10 · 80%');
  assert.equal(m.formatRate({ k: 0, n: 0, value: null, ci: null }), '—');
  assert.equal(m.formatRate(undefined), '—');
  assert.equal(m.progressPercent(37, 100), 37);
  assert.equal(m.progressPercent(140, 100), 100);
  assert.equal(m.progressPercent(0, 40), 0);
  assert.equal(m.progressPercent(5, 0), 0);
});

test('the export is accepted only when it is the log table', () => {
  const enc = (s) => new TextEncoder().encode(s);
  assert.equal(m.looksLikePilotCsv(enc('﻿study_id,date,radiologist\r\n')), true);
  assert.equal(m.looksLikePilotCsv(enc('study_id,date\r\n')), true);
  assert.equal(m.looksLikePilotCsv(enc('{"detail":"Admin privileges required"}')), false);
  assert.equal(m.looksLikePilotCsv(new Uint8Array([0x73, 0x74, 0x75, 0x64, 0x79, 0x5f, 0x69, 0x64, 0x2c, 0x00])), false);
  assert.equal(m.looksLikePilotCsv(null), false);
  assert.match(m.defaultPilotLogName(new Date(2031, 0, 5, 9, 7)), /^sentinel-pilot-log-20310105-0907\.csv$/);
});

test('the card and the page are mounted where the manual says they are', () => {
  assert.ok(readText('src/components/RightPanel.tsx').includes('<PilotCheckCard studyId={result.studyId} />'));
  const settings = readText('src/components/SettingsModal.tsx');
  assert.ok(settings.includes("{ id: 'pilot', labelKey: 'settings.pilot'"));
  assert.ok(settings.includes("{section === 'pilot' && <PilotSection />}"));
});
