// ===== Core Types for Sentinel Medical AI =====

export type Lang = 'ru' | 'uz' | 'en';

/** Per-detector validation status reported by the server (API contract v1). */
export type FindingStatus = 'validated' | 'pending' | 'experimental';

export interface Study {
  id: string;
  orthancId?: string;
  patientId: string;
  modality: 'CR' | 'CT' | 'MR' | 'DX' | string;
  bodyPart: string;
  studyDate: string;
  receivedAt: string;
  dicomPath: string;
  aiStatus: 'pending' | 'processing' | 'complete' | 'error';
  aiAnalyzedAt?: string;
  // Real DICOM header fields (null when the server could not read them)
  studyInstanceUid?: string | null;
  accessionNumber?: string | null;
  patientName?: string | null;
  patientSex?: string | null;
  patientAge?: string | null;
  patientBirthDate?: string | null;
  studyDescription?: string | null;
  manufacturer?: string | null;
  scannerModel?: string | null;
  numFiles?: number | null;
  seriesDescriptions?: string[];
  /** true when restored from GET /studies (result must be lazily fetched) */
  restored?: boolean;
  /** GET /studies has_preview — the server stored a slice preview; fetch GET /study/{id} to draw it */
  hasPreview?: boolean;
}

export interface Finding {
  className: string;
  /** Human-readable label from the server (falls back to className) */
  finding: string;
  confidence: number;
  positive: boolean;
  status: FindingStatus;
  detector: string | null;
  sequenceUsed: string | null;
  heatmapBase64: string;
  location: string;
  /** The slice the finding lies on, as the detector saw it (PNG data-URI). Only a detector
   *  that localises sends one; heatmapBase64 is then the outline, a layer of the same size. */
  imageBase64?: string;
  /** Numbers of a measuring detector (today: the restricted-diffusion rule). */
  measurements?: FindingMeasurements | null;
  /** 'rule' = `confidence` is 1 / 0 (found / not found), not a probability: never show it as %. */
  scoreKind?: 'rule' | null;
}

export interface FindingMeasurements {
  volumeMl: number | null;        // the largest region
  totalVolumeMl: number | null;   // all regions together
  nRegions: number | null;
  maxDiameterMm: number | null;   // largest size of the largest region in its slice
  adcMean: number | null;         // 10^-6 mm2/s
  sliceIndex: number | null;      // 1-based, counted from the lowest slice
  sliceCount: number | null;
  imageNumber: number | null;     // the scanner's own number of that DWI image
}

export interface ModelIdentity {
  key: string;
  displayName: string;
  source: string | null;
  sha256_12: string | null;
  status: FindingStatus | string;
  validationNote: string | null;
}

export interface OverallAssessment {
  abnormalFlagged: boolean;
  flags: string[];
  text: string;
}

export interface AIResult {
  id: string;
  studyId: string;
  findings: Finding[];
  inferenceTimeMs: number;
  modelVersion: string;
  /** ALWAYS false for the brain panel — the product never certifies normal */
  isNormal: boolean;
  overallImpression: string;
  createdAt: string;
  previewBase64?: string;  // data-URI PNG of the actual analyzed slice (real scan)
  modality?: string;       // real DICOM modality from backend, e.g. 'MR'
  bodyPart?: string;       // resolved body part, e.g. 'BRAIN'
  overallAssessment: OverallAssessment | null;
  disclaimer: string;
  modelIdentity: ModelIdentity[];
  threshold: number | null;
  requiresReview: boolean;
  rejected: boolean;
  rejectionReason: string | null;
  appVersion: string | null;
  reportLanguage?: Lang;
  gemmaAvailable?: boolean;
  /** brain MR: sequence names the server found (T1/T1ce/T2/FLAIR/…); sent back on
   *  /report/regenerate so the technique line stays truthful (contract D4) */
  sequencesPresent?: string[];
}

export interface Report {
  id: string;
  studyId: string;
  doctorId: string;
  reportText: string;
  aiDraftText: string;
  pdfPath?: string;
  language: Lang;
  isSigned: boolean;
  signedAt?: string;
  createdAt: string;
  updatedAt: string;
}

/** Server-confirmed signature (POST /report/sign 200) */
export interface SignedReport {
  reportId: string;
  studyId: string;
  language: Lang;
  signedAt: string;
  signer: { id: string; username: string; fullName: string };
  sha256: string;
  modelIdentity: ModelIdentity[];
  reportText: string;
}

export interface User {
  id: string;
  username: string;
  fullName: string;
  role: 'admin' | 'radiologist' | 'technician' | string;
  lastLogin?: string;
}

export interface HealthStatus {
  /** false when /health could not be reached at all */
  reachable: boolean;
  status: 'ok' | 'degraded' | 'error';
  version: string | null;
  device: string | null;
  authRequired: boolean;
  /** identity: first 12 hex of the loaded weights' sha256 (brain_triage only; null when unknown). */
  models: Record<string, { loaded: boolean; reason: string | null; identity: string | null }>;
  llm: { backend: string | null; reachable: boolean };
  license: { mode: string | null };
  dataDir: string | null;
  /** /health "ai_settings" — null when the server predates v1.1.0 or omits it. */
  aiSettings: AiSettings | null;
}

/** Where the effective AI setting came from (GET/PUT /settings/ai "source"). */
export type AiSettingsSource = 'file' | 'env' | 'default';

/**
 * GET/PUT /settings/ai (admin) and /health "ai_settings".
 * showPendingDetectors=false hides detectors whose validation status is
 * "pending" (decision D1: off by default in hospital builds).
 */
export interface AiSettings {
  showPendingDetectors: boolean;
  source: AiSettingsSource;
}

/** 200 body of POST /models/import. */
export interface ModelImportResult {
  ok: boolean;
  /** 12-hex identity of the newly installed model. */
  identity: string;
  encryptedAtRest: boolean;
  status: string;
}

export interface AppSettings {
  orthancUrl: string;
  inferenceUrl: string;
  language: Lang;
  clinicName: string;
  clinicAddress: string;
  /** Printed on the PDF letterhead next to the address. */
  clinicPhone: string;
  supportContact: string;
  theme: 'dark' | 'light';
  /** true once the first-run wizard has been completed on this workstation. */
  setupComplete: boolean;
}

/** GET /license/status */
export interface LicenseStatus {
  reachable: boolean;
  valid: boolean;
  mode: string | null;
  customer: string | null;
  tier: string | null;
  expiresAt: string | null;
  features: string[];
  reason: string | null;
  demoCallsToday: number | null;
  demoLimit: number | null;
}

/** One entry of GET /models/available */
export interface AvailableModel {
  key: string;
  name: string;
  tier: string | null;
  validationStatus: string | null;
  license: string | null;
  is3d: boolean;
  depsOk: boolean;
  depsReason: string | null;
  downloadMb: number | null;
  classes: string[];
}

// ─── Pilot check (GET/PUT /study/{id}/pilot_check, GET /pilot/summary) ─────────

/** The radiologist's own conclusion about a study. */
export type PilotReading = 'normal' | 'abnormal' | 'na';
/** What the radiologist's report describes (abnormal readings only). */
export type PilotFindingClass =
  | 'tumor' | 'stroke' | 'hemorrhage' | 'demyelination' | 'atrophy' | 'vascular' | 'other';

export interface PilotCheck {
  studyId: string;
  reading: PilotReading;
  findingClass: PilotFindingClass | null;
  /** Should this study have been read first? null = not answered. */
  priorityFinding: boolean | null;
  /** Reading compared with the flag of the validated detector (derived by the server). */
  decision: 'agree' | 'disagree' | 'na';
  aiFlag: boolean | null;
  modelFingerprint: string | null;
  updatedAt: string | null;
}

/** k of n, with the share and (for the two headline figures) a 95% Wilson interval. */
export interface PilotRate {
  k: number;
  n: number;
  value: number | null;
  ci: [number, number] | null;
}

export interface PilotAgeBand {
  band: string;
  checked: number;
  sensitivity: PilotRate;
  specificity: PilotRate;
}

export interface PilotSummary {
  modelFingerprint: string | null;
  /** Every saved reading, whatever the model version. */
  checked: number;
  /** Readings counted in the figures below: normal or abnormal, with an AI result, current model. */
  scored: number;
  scoredNormal: number;
  scoredAbnormal: number;
  notScored: number;
  otherVersions: number;
  sensitivity: PilotRate;
  specificity: PilotRate;
  ppv: PilotRate;
  npv: PilotRate;
  flagRate: PilotRate;
  byAgeBand: PilotAgeBand[];
  ageRule: { sensitivity: PilotRate; specificity: PilotRate };
  priorityFlagged: PilotRate;
  otherFlagged: PilotRate;
  targets: {
    checked: number;
    normal: number;
    sensitivity: number;
    specificity: number;
    enoughStudies: boolean;
    sensitivityMet: boolean | null;
    specificityMet: boolean | null;
  };
}

// Modality icon mapping
export const MODALITY_ICONS: Record<string, string> = {
  CR: 'X-Ray',
  DX: 'X-Ray',
  CT: 'CT',
  MR: 'MRI',
  US: 'Ultra',
  PT: 'PET',
};

// Confidence level thresholds
export const CONFIDENCE = {
  HIGH: 0.8,
  MEDIUM: 0.5,
  LOW: 0.3,
} as const;
