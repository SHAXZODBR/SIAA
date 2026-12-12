/**
 * Pure helpers for a finding that is localised and measured (today: the
 * restricted-diffusion rule on DWI + ADC). They parse the server's
 * `measurements`, format the numbers in the interface language and decide
 * which finding's own slice the viewer shows.
 *
 * Like pilotCheck.ts this module has NO runtime imports, so `npm test` can
 * load it directly (desktop-app/tests/findingMeasure.test.mjs). No axios, no
 * store, no React here.
 */
import type { I18nKey } from '../i18n/en';
import type { Finding, FindingMeasurements, Lang } from '../types';

type Translate = (key: I18nKey, vars?: Record<string, string | number>) => string;

function num(v: unknown): number | null {
  const n = typeof v === 'number' ? v : (typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

function posInt(v: unknown): number | null {
  const n = num(v);
  return n != null && n >= 1 && Number.isInteger(n) ? n : null;
}

/** Server `measurements` → typed numbers; null when there is nothing usable. */
export function mapMeasurements(raw: unknown): FindingMeasurements | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const m: FindingMeasurements = {
    volumeMl: num(r.volume_ml),
    totalVolumeMl: num(r.total_volume_ml),
    nRegions: posInt(r.n_regions),
    maxDiameterMm: num(r.max_diameter_mm),
    adcMean: num(r.adc_mean),
    sliceIndex: posInt(r.slice_index),
    sliceCount: posInt(r.slice_count),
    imageNumber: posInt(r.image_number),
  };
  return m.volumeMl == null && m.maxDiameterMm == null ? null : m;
}

/** The same numbers in the server's spelling, for POST /report/regenerate and /report/ask. */
export function toApiMeasurements(m: FindingMeasurements | null | undefined): Record<string, number> | undefined {
  if (!m) return undefined;
  const out: Record<string, number> = {};
  const put = (k: string, v: number | null) => { if (v != null) out[k] = v; };
  put('volume_ml', m.volumeMl);
  put('total_volume_ml', m.totalVolumeMl);
  put('n_regions', m.nRegions);
  put('max_diameter_mm', m.maxDiameterMm);
  put('adc_mean', m.adcMean);
  put('slice_index', m.sliceIndex);
  put('slice_count', m.sliceCount);
  put('image_number', m.imageNumber);
  return Object.keys(out).length ? out : undefined;
}

/** '4.2' in English, '4,2' in Russian and Uzbek. */
export function formatNumber(value: number, lang: Lang, digits = 1): string {
  const text = value.toFixed(digits);
  return lang === 'en' ? text : text.replace('.', ',');
}

export function isRuleScore(f: Pick<Finding, 'scoreKind'>): boolean {
  return f.scoreKind === 'rule';
}

/** '4.2 ml' — the volume of the largest region; '' when unknown. */
export function volumeText(m: FindingMeasurements | null | undefined, lang: Lang, t: Translate): string {
  return m && m.volumeMl != null ? `${formatNumber(m.volumeMl, lang)} ${t('findings.unitMl')}` : '';
}

/** '21 mm' — the largest size of the largest region in its slice; '' when unknown. */
export function diameterText(m: FindingMeasurements | null | undefined, lang: Lang, t: Translate): string {
  return m && m.maxDiameterMm != null ? `${formatNumber(m.maxDiameterMm, lang, 0)} ${t('findings.unitMm')}` : '';
}

/** Where to look: the scanner's own image number when known, else the slice counted from below. */
export function sliceText(m: FindingMeasurements | null | undefined, t: Translate): string {
  if (!m) return '';
  if (m.imageNumber != null) return t('findings.imageNumber', { n: m.imageNumber });
  if (m.sliceIndex != null && m.sliceCount != null && m.sliceIndex <= m.sliceCount) {
    return t('findings.sliceOf', { k: m.sliceIndex, n: m.sliceCount });
  }
  return '';
}

/** One line for the card and the viewer label: '4.2 ml · 21 mm · DWI image No. 37'. */
export function measurementLine(m: FindingMeasurements | null | undefined, lang: Lang, t: Translate): string {
  return [volumeText(m, lang, t), diameterText(m, lang, t), sliceText(m, t)].filter(Boolean).join(' · ');
}

/** Label / value rows for the expanded card: only what the server reported. */
export function measurementRows(m: FindingMeasurements | null | undefined, lang: Lang, t: Translate): Array<{ label: string; value: string }> {
  if (!m) return [];
  const rows: Array<{ label: string; value: string }> = [];
  const vol = volumeText(m, lang, t);
  if (vol) rows.push({ label: t('findings.volume'), value: vol });
  if (m.nRegions != null && m.nRegions > 1) {
    rows.push({ label: t('findings.regions'), value: String(m.nRegions) });
    if (m.totalVolumeMl != null) {
      rows.push({ label: t('findings.totalVolume'), value: `${formatNumber(m.totalVolumeMl, lang)} ${t('findings.unitMl')}` });
    }
  }
  const diam = diameterText(m, lang, t);
  if (diam) rows.push({ label: t('findings.diameter'), value: diam });
  if (m.adcMean != null) rows.push({ label: t('findings.adcMean'), value: `${Math.round(m.adcMean)} × 10⁻⁶ ${t('findings.unitMm')}²/s` });
  const where = sliceText(m, t);
  if (where) rows.push({ label: t('findings.slice'), value: where });
  return rows;
}

/**
 * The finding whose overlay the viewer draws: the selected one when it has an
 * overlay, else (nothing selected) the flagged finding with the highest score.
 * null when the overlay is switched off. A finding that brings its own slice
 * (imageBase64) is shown ON that slice, never on the study preview.
 */
export function pickOverlayFinding<T extends Pick<Finding, 'className' | 'detector' | 'positive' | 'confidence' | 'heatmapBase64'>>(
  findings: T[], selected: Pick<Finding, 'className' | 'detector'> | null, showOverlay: boolean,
): T | null {
  if (!showOverlay) return null;
  if (selected) {
    const match = findings.find((f) => f.className === selected.className && (f.detector || null) === (selected.detector || null));
    return match && match.heatmapBase64 ? match : null;
  }
  const candidates = findings.filter((f) => f.positive && f.heatmapBase64);
  if (candidates.length === 0) return null;
  return candidates.reduce((a, b) => (b.confidence > a.confidence ? b : a));
}
