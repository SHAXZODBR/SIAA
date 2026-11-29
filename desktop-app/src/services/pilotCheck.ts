/**
 * Pure helpers behind the pilot check: the radiologist's own one-click reading
 * of a study (Findings tab) and the pilot page in Preferences. They parse the
 * server's answers (GET/PUT /study/{id}/pilot_check, GET /pilot/summary) and
 * format the figures.
 *
 * Like adminTools.ts this module has NO runtime imports, so `npm test` can
 * load it directly (desktop-app/tests/pilotCheck.test.mjs). No axios, no
 * store, no React here.
 */
import type { I18nKey } from '../i18n/en';
import type {
  PilotAgeBand, PilotCheck, PilotFindingClass, PilotRate, PilotReading, PilotSummary,
} from '../types';

export const PILOT_READINGS: PilotReading[] = ['normal', 'abnormal', 'na'];
export const PILOT_FINDING_CLASSES: PilotFindingClass[] = [
  'tumor', 'stroke', 'hemorrhage', 'demyelination', 'atrophy', 'vascular', 'other',
];

export const PILOT_READING_KEYS: Record<PilotReading, I18nKey> = {
  normal: 'pilot.reading.normal',
  abnormal: 'pilot.reading.abnormal',
  na: 'pilot.reading.na',
};

export const PILOT_CLASS_KEYS: Record<PilotFindingClass, I18nKey> = {
  tumor: 'pilot.class.tumor',
  stroke: 'pilot.class.stroke',
  hemorrhage: 'pilot.class.hemorrhage',
  demyelination: 'pilot.class.demyelination',
  atrophy: 'pilot.class.atrophy',
  vascular: 'pilot.class.vascular',
  other: 'pilot.class.other',
};

/** Age bands as the server names them (protocol section 5) → interface wording. */
export const PILOT_BAND_KEYS: Record<string, I18nKey> = {
  'under 40': 'pilot.band.under40',
  '40-59': 'pilot.band.40to59',
  '60+': 'pilot.band.60plus',
};

/** Roles that may save a reading: the ones that may sign a report (server: sign_report). */
export function canSavePilotCheck(role: string | null | undefined): boolean {
  const r = String(role ?? '').trim().toLowerCase();
  return r === 'admin' || r === 'radiologist';
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function boolOrNull(v: unknown): boolean | null {
  return typeof v === 'boolean' ? v : null;
}

/** `pilot_check` of the server's answer; null when there is none or it is malformed. */
export function parsePilotCheck(d: unknown): PilotCheck | null {
  if (!isRecord(d)) return null;
  const reading = d.reading as PilotReading;
  if (!PILOT_READINGS.includes(reading)) return null;
  const cls = d.finding_class as PilotFindingClass;
  const decision = d.decision === 'agree' || d.decision === 'disagree' ? d.decision : 'na';
  return {
    studyId: String(d.study_id ?? ''),
    reading,
    findingClass: PILOT_FINDING_CLASSES.includes(cls) ? cls : null,
    priorityFinding: boolOrNull(d.priority_finding),
    decision,
    aiFlag: boolOrNull(d.ai_flag),
    modelFingerprint: typeof d.model_fingerprint === 'string' && d.model_fingerprint ? d.model_fingerprint : null,
    updatedAt: typeof d.updated_at === 'string' && d.updated_at ? d.updated_at : null,
  };
}

function count(v: unknown): number {
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.floor(v) : 0;
}

export function parsePilotRate(d: unknown): PilotRate {
  const r = isRecord(d) ? d : {};
  const ci = Array.isArray(r.ci) && r.ci.length === 2 && r.ci.every((x) => typeof x === 'number')
    ? [r.ci[0] as number, r.ci[1] as number] as [number, number]
    : null;
  const n = count(r.n);
  return {
    k: count(r.k),
    n,
    value: n > 0 && typeof r.value === 'number' && Number.isFinite(r.value) ? r.value : null,
    ci,
  };
}

/** GET /pilot/summary → typed summary; null when the body is not the contract's shape. */
export function parsePilotSummary(d: unknown): PilotSummary | null {
  if (!isRecord(d) || !isRecord(d.sensitivity) || !isRecord(d.specificity) || !isRecord(d.targets)) return null;
  const t = d.targets;
  const bands: PilotAgeBand[] = (Array.isArray(d.by_age_band) ? d.by_age_band : [])
    .filter(isRecord)
    .map((b) => ({
      band: String(b.band ?? ''),
      checked: count(b.checked),
      sensitivity: parsePilotRate(b.sensitivity),
      specificity: parsePilotRate(b.specificity),
    }));
  const rule = isRecord(d.age_rule_40_or_more) ? d.age_rule_40_or_more : {};
  return {
    modelFingerprint: typeof d.model_fingerprint === 'string' && d.model_fingerprint ? d.model_fingerprint : null,
    checked: count(d.checked),
    scored: count(d.scored),
    scoredNormal: count(d.scored_normal),
    scoredAbnormal: count(d.scored_abnormal),
    notScored: count(d.not_scored),
    otherVersions: count(d.other_versions),
    sensitivity: parsePilotRate(d.sensitivity),
    specificity: parsePilotRate(d.specificity),
    ppv: parsePilotRate(d.ppv),
    npv: parsePilotRate(d.npv),
    flagRate: parsePilotRate(d.flag_rate),
    byAgeBand: bands,
    ageRule: { sensitivity: parsePilotRate(rule.sensitivity), specificity: parsePilotRate(rule.specificity) },
    priorityFlagged: parsePilotRate(d.priority_flagged),
    otherFlagged: parsePilotRate(d.other_flagged),
    targets: {
      checked: count(t.checked),
      normal: count(t.normal),
      sensitivity: typeof t.sensitivity === 'number' ? t.sensitivity : 0,
      specificity: typeof t.specificity === 'number' ? t.specificity : 0,
      enoughStudies: t.enough_studies === true,
      sensitivityMet: boolOrNull(t.sensitivity_met),
      specificityMet: boolOrNull(t.specificity_met),
    },
  };
}

/** 0.8333 → "83%"; null → "—". */
export function formatShare(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${Math.round(value * 100)}%` : '—';
}

/** "8 / 10 · 80%", or "—" when nothing has been counted yet. */
export function formatRate(rate: PilotRate | null | undefined): string {
  if (!rate || rate.n <= 0) return '—';
  return `${rate.k} / ${rate.n} · ${formatShare(rate.value)}`;
}

/** Share of a target reached, clamped to 0..100 (progress bars). */
export function progressPercent(n: number, target: number): number {
  if (!(target > 0) || !(n > 0)) return 0;
  return Math.min(100, Math.round((n / target) * 100));
}

/** sentinel-pilot-log-YYYYMMDD-HHMM.csv in local time. */
export function defaultPilotLogName(now: Date = new Date()): string {
  const p = (x: number) => String(x).padStart(2, '0');
  return `sentinel-pilot-log-${now.getFullYear()}${p(now.getMonth() + 1)}${p(now.getDate())}`
    + `-${p(now.getHours())}${p(now.getMinutes())}.csv`;
}

/**
 * The export must be the log and nothing else: text (no zero byte) whose first
 * column header is study_id, with or without a UTF-8 byte-order mark.
 */
export function looksLikePilotCsv(bytes: Uint8Array | null | undefined): boolean {
  if (!bytes || bytes.length < 8 || bytes.includes(0)) return false;
  const start = bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf ? 3 : 0;
  const head = String.fromCharCode(...bytes.subarray(start, start + 9));
  return head === 'study_id,';
}
