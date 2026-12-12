/**
 * Unit tests for src/services/findingMeasure.ts: the pure logic behind a finding
 * that is localised and measured (the restricted-diffusion rule): parsing the
 * server's numbers, wording them in three languages, and choosing which
 * finding's own slice the viewer shows.
 *
 * Run: cd desktop-app && npm test
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTs, i18nKeys, readText } from './_loadTs.mjs';

const m = await loadTs('src/services/findingMeasure.ts');

const SERVER = {
  volume_ml: 4.16, total_volume_ml: 4.31, n_regions: 2, max_diameter_mm: 21.4, adc_mean: 486,
  slice_index: 15, slice_count: 24, image_number: 37, rule_version: 'dwi-rule-v3',
};
const WORDS = {
  'findings.unitMl': 'ml', 'findings.unitMm': 'mm', 'findings.volume': 'Volume', 'findings.totalVolume': 'All regions together',
  'findings.regions': 'Regions', 'findings.diameter': 'Largest size in the slice', 'findings.adcMean': 'Mean ADC',
  'findings.slice': 'Where', 'findings.sliceOf': 'slice {k} of {n}, counted from below', 'findings.imageNumber': 'DWI image No. {n}',
};
const t = (key, vars = {}) => Object.entries(vars).reduce((s, [k, v]) => s.replaceAll(`{${k}}`, String(v)), WORDS[key] ?? key);

test('server numbers are parsed; junk gives null, never a made-up value', () => {
  const got = m.mapMeasurements(SERVER);
  assert.deepEqual(got, {
    volumeMl: 4.16, totalVolumeMl: 4.31, nRegions: 2, maxDiameterMm: 21.4, adcMean: 486,
    sliceIndex: 15, sliceCount: 24, imageNumber: 37,
  });
  for (const junk of [null, undefined, 'x', 7, [], {}, { volume_ml: 'n/a' }, { volume_ml: -1, max_diameter_mm: NaN }]) {
    assert.equal(m.mapMeasurements(junk), null);
  }
  const partial = m.mapMeasurements({ volume_ml: '0.8', slice_index: 0, n_regions: 1.5, image_number: -3 });
  assert.equal(partial.volumeMl, 0.8);
  assert.equal(partial.sliceIndex, null);       // 0 is not a 1-based slice
  assert.equal(partial.nRegions, null);
  assert.equal(partial.imageNumber, null);
});

test('numbers go back to the server in its own spelling', () => {
  const back = m.toApiMeasurements(m.mapMeasurements(SERVER));
  const { rule_version: _dropped, ...numbers } = SERVER;
  assert.deepEqual(back, numbers);
  assert.equal(m.toApiMeasurements(null), undefined);
  assert.equal(m.toApiMeasurements(undefined), undefined);
  assert.deepEqual(m.toApiMeasurements(m.mapMeasurements({ volume_ml: 1 })), { volume_ml: 1 });
});

test('decimal comma in Russian and Uzbek, point in English', () => {
  assert.equal(m.formatNumber(4.16, 'en'), '4.2');
  assert.equal(m.formatNumber(4.16, 'ru'), '4,2');
  assert.equal(m.formatNumber(4.16, 'uz'), '4,2');
  assert.equal(m.formatNumber(21.4, 'ru', 0), '21');
});

test('volume, size and place are worded from what is known only', () => {
  const mm = m.mapMeasurements(SERVER);
  assert.equal(m.volumeText(mm, 'en', t), '4.2 ml');
  assert.equal(m.diameterText(mm, 'en', t), '21 mm');
  assert.equal(m.sliceText(mm, t), 'DWI image No. 37');
  assert.equal(m.measurementLine(mm, 'en', t), '4.2 ml · 21 mm · DWI image No. 37');
  const noNumber = m.mapMeasurements({ ...SERVER, image_number: undefined });
  assert.equal(m.sliceText(noNumber, t), 'slice 15 of 24, counted from below');
  const odd = m.mapMeasurements({ volume_ml: 1, slice_index: 30, slice_count: 24 });
  assert.equal(m.sliceText(odd, t), '');                       // a slice beyond the stack is not shown
  assert.equal(m.measurementLine(odd, 'en', t), '1.0 ml');
  for (const fn of [m.volumeText, m.diameterText]) assert.equal(fn(null, 'en', t), '');
  assert.equal(m.sliceText(null, t), '');
  assert.equal(m.measurementLine(undefined, 'ru', t), '');
});

test('rows of the expanded card: totals only when there is more than one region', () => {
  const rows = m.measurementRows(m.mapMeasurements(SERVER), 'ru', t);
  assert.deepEqual(rows.map((r) => r.label), ['Volume', 'Regions', 'All regions together', 'Largest size in the slice', 'Mean ADC', 'Where']);
  assert.equal(rows[0].value, '4,2 ml');
  assert.equal(rows[2].value, '4,3 ml');
  assert.match(rows[4].value, /^486 × 10⁻⁶ mm²\/s$/);
  const one = m.measurementRows(m.mapMeasurements({ ...SERVER, n_regions: 1 }), 'en', t);
  assert.ok(!one.some((r) => r.label === 'Regions' || r.label === 'All regions together'));
  assert.deepEqual(m.measurementRows(null, 'en', t), []);
});

test('a rule score is told apart from a probability', () => {
  assert.equal(m.isRuleScore({ scoreKind: 'rule' }), true);
  assert.equal(m.isRuleScore({ scoreKind: null }), false);
  assert.equal(m.isRuleScore({}), false);
});

const F = (over) => ({ className: 'abnormal', detector: 'triage', positive: true, confidence: 0.8, heatmapBase64: '', ...over });

test('the viewer shows the layer of the selected finding, or of the top flagged one, or none', () => {
  const triage = F({});
  const rule = F({ className: 'restricted_diffusion', detector: 'restricted_diffusion', confidence: 1, heatmapBase64: 'data:outline' });
  const heat = F({ className: 'glioma_tumor', detector: 'tumor_class', confidence: 0.6, heatmapBase64: 'data:heat' });
  const neg = F({ className: 'no_tumor', detector: 'tumor_class', positive: false, confidence: 0.99, heatmapBase64: 'data:neg' });
  const all = [triage, heat, rule, neg];
  assert.equal(m.pickOverlayFinding(all, null, false), null);                 // overlay switched off
  assert.equal(m.pickOverlayFinding(all, null, true), rule);                  // top flagged finding with a layer
  assert.equal(m.pickOverlayFinding(all, heat, true), heat);                  // the one the doctor clicked
  assert.equal(m.pickOverlayFinding(all, triage, true), null);                // it has no layer: plain preview
  assert.equal(m.pickOverlayFinding([triage, neg], null, true), null);        // a negative finding is never auto-shown
  assert.equal(m.pickOverlayFinding(all, { className: 'restricted_diffusion', detector: 'restricted_diffusion' }, true), rule);
  assert.equal(m.pickOverlayFinding([], null, true), null);
});

test('every interface word of a measured finding exists in all three languages', () => {
  const keys = [
    'findings.volume', 'findings.totalVolume', 'findings.regions', 'findings.diameter', 'findings.adcMean',
    'findings.slice', 'findings.sliceOf', 'findings.imageNumber', 'findings.unitMl', 'findings.unitMm',
    'findings.ruleScore', 'findings.measuredNote', 'viewer.findingSlice',
  ];
  for (const lang of ['en', 'ru', 'uz']) {
    const have = i18nKeys(lang);
    for (const k of keys) assert.ok(have.has(k), `${lang} lacks ${k}`);
  }
});

test('the finding names shown on screen are the ones the server registers', () => {
  const screen = readText('src/services/findingTranslations.ts');
  const server = readText('../src/inference/model_registry.py');
  const row = (src, cls) => {
    const at = src.indexOf(`${cls}:`) >= 0 ? src.indexOf(`${cls}:`) : src.indexOf(`'${cls}':`);
    assert.ok(at >= 0, `no entry for ${cls}`);
    const block = src.slice(at, src.indexOf('}', at));
    const pick = (lang) => new RegExp(`'?${lang}'?:\\s*(['"])(.*?)\\1`).exec(block)?.[2];
    return { ru: pick('ru'), uz: pick('uz'), en: pick('en') };
  };
  for (const cls of ['restricted_diffusion', 'no_restricted_diffusion']) {
    const a = row(screen, cls);
    const b = row(server.slice(server.indexOf('BRAIN_RESTRICTED_DIFFUSION = ModelCard(')), cls);
    assert.ok(a.ru && a.uz && a.en, `screen wording incomplete for ${cls}`);
    assert.deepEqual(a, b, `screen and server disagree on ${cls}`);
  }
});

test('a rule finding is never drawn as a percentage or over another slice', () => {
  const card = readText('src/components/RightPanel.tsx');
  assert.match(card, /rule \? \(\s*<div className="text-right ml-2 flex-shrink-0" data-score="rule">/);
  assert.match(card, /\{!rule && thresholdPct != null &&/);
  const viewer = readText('src/components/DicomViewer.tsx');
  assert.match(viewer, /if \(ownImg\) \{\s*drawScanImage\(ctx, w, h, ownImg\);/);
  assert.match(viewer, /if \(heatFinding && heatImg && \(!wantsOwn \|\| ownImg\)\)/);   // no outline without its own slice
  assert.match(viewer, /isRuleScore\(heatFinding\)\s*\? measurementLine/);
});

test('no other screen or document prints a percentage for a rule finding', () => {
  const row = readText('src/components/Sidebar.tsx');
  assert.match(row, /tail: isRuleScore\(f\) \? volumeText\(f\.measurements, lang, t\) : `\$\{Math\.round\(f\.confidence \* 100\)\}%`/);
  assert.ok(!/badge\.top\.confidence/.test(row), 'the worklist row must use the prepared tail');
  // a validated flag decides the badge; an unvalidated measured finding gets a line of its own
  assert.match(row, /const pool = validated\.length > 0 \? validated : positives;/);
  assert.match(row, /data-row="measured-unvalidated"/);
  const pdf = readText('src/services/pdfExport.ts');
  assert.match(pdf, /<td class="finding-conf">\$\{rule \? '—' : `\$\{conf\}%`\}<\/td>/);
  assert.match(pdf, /<td class="finding-bar-cell">\$\{rule \? '' : `/);
  const local = readText('src/services/reportGenerator.ts');
  const branch = local.indexOf('if (isRuleScore(finding)) {');
  assert.ok(branch > 0 && branch < local.indexOf('const conf = Math.round(finding.confidence * 100);'),
    'the rule branch must come before any confidence is computed');
  const viewer = readText('src/components/DicomViewer.tsx');
  assert.match(viewer, /const label = isRuleScore\(heatFinding\) && tail\s*\? tail/);
});
