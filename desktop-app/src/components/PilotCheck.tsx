import React, { useCallback, useEffect, useState } from 'react';
import { useAppStore } from '../store/appStore';
import type { PilotCheck, PilotFindingClass, PilotRate, PilotReading, PilotSummary } from '../types';
import {
  getPilotCheck, savePilotCheck, getPilotSummary, downloadPilotLog, describeApiError, InvalidPayloadError,
} from '../services/api';
import {
  PILOT_READINGS, PILOT_FINDING_CLASSES, PILOT_READING_KEYS, PILOT_CLASS_KEYS, PILOT_BAND_KEYS,
  canSavePilotCheck, formatRate, formatShare, progressPercent,
} from '../services/pilotCheck';
import { isAdminRole, ipcErrorKey } from '../services/adminTools';
import { DEMO_MODE } from '../services/demoData';
import { useT, formatDateTime } from '../i18n';

/**
 * The radiologist's own reading of the selected study (pilot protocol,
 * section 5): one click for a study without a relevant finding, two more for
 * one with a finding. Every click is saved at once (PUT
 * /study/{id}/pilot_check); the server keeps it beside the AI flag.
 *
 * Shown only to roles that may sign reports, and only for a study the server
 * knows and analysed. It asks for the doctor's conclusion, never repeats the
 * AI's, and stays out of the way when the server cannot be reached.
 */
export function PilotCheckCard({ studyId }: { studyId: string }) {
  const { currentUser, settings, addNotification } = useAppStore();
  const t = useT();
  const allowed = canSavePilotCheck(currentUser?.role) && !DEMO_MODE;
  const [check, setCheck] = useState<PilotCheck | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'saving' | 'unavailable'>('loading');

  useEffect(() => {
    if (!allowed || !studyId) return;
    let cancelled = false;
    setCheck(null);
    setState('loading');
    getPilotCheck(studyId)
      .then((c) => { if (!cancelled) { setCheck(c); setState('ready'); } })
      // Unknown to the server (not persisted) or an older server: no card, no noise.
      .catch(() => { if (!cancelled) setState('unavailable'); });
    return () => { cancelled = true; };
  }, [studyId, allowed]);

  if (!allowed || !studyId || state === 'unavailable') return null;

  const save = async (reading: PilotReading, cls: PilotFindingClass | null, priority: boolean | null) => {
    if (state !== 'ready') return;
    setState('saving');
    try {
      setCheck(await savePilotCheck(studyId, reading, cls, priority));
    } catch (e) {
      const message = e instanceof InvalidPayloadError ? undefined : t(describeApiError(e).messageKey);
      addNotification({ type: 'error', title: t('pilot.saveFailed'), message });
    } finally {
      setState('ready');
    }
  };

  const busy = state !== 'ready';
  const reading = check?.reading ?? null;
  const pick = 'bg-accent-600 text-white border-accent-500';
  const idle = 'bg-ink-850 text-ink-300 border-ink-700 hover:border-ink-500 hover:text-ink-100';

  return (
    <div className="p-3 rounded-lg border border-ink-700 bg-ink-850/60" data-testid="pilot-check">
      <div className="flex items-baseline justify-between gap-2">
        <div className="text-[10px] font-bold uppercase tracking-wider text-ink-300">{t('pilot.cardTitle')}</div>
        <div className="text-[10px] text-ink-500 flex-shrink-0">
          {state === 'saving' ? t('pilot.saving')
            : check ? `✓ ${t('pilot.saved')}${check.updatedAt ? ` · ${formatDateTime(check.updatedAt, settings.language)}` : ''}`
              : ''}
        </div>
      </div>
      <p className="text-[11px] text-ink-500 mt-0.5 mb-2 leading-snug">{t('pilot.cardHint')}</p>

      <div className="grid grid-cols-3 gap-1.5">
        {PILOT_READINGS.map((r) => (
          <button
            key={r}
            disabled={busy}
            aria-pressed={reading === r}
            onClick={() => save(r, r === 'abnormal' ? (check?.findingClass ?? null) : null,
              r === 'abnormal' ? (check?.priorityFinding ?? null) : null)}
            className={`px-2 py-1.5 text-[11px] font-medium rounded-md border transition-colors disabled:opacity-60 ${reading === r ? pick : idle}`}
          >
            {t(PILOT_READING_KEYS[r])}
          </button>
        ))}
      </div>

      {reading === 'abnormal' && (
        <div className="mt-3 space-y-2 animate-fade-in">
          <div>
            <div className="text-[11px] text-ink-300 mb-1">{t('pilot.classQuestion')}</div>
            <div className="flex flex-wrap gap-1">
              {PILOT_FINDING_CLASSES.map((c) => (
                <button
                  key={c}
                  disabled={busy}
                  aria-pressed={check?.findingClass === c}
                  onClick={() => save('abnormal', check?.findingClass === c ? null : c, check?.priorityFinding ?? null)}
                  className={`px-2 py-1 text-[10px] rounded-full border transition-colors disabled:opacity-60 ${check?.findingClass === c ? pick : idle}`}
                >
                  {t(PILOT_CLASS_KEYS[c])}
                </button>
              ))}
            </div>
          </div>
          <div className="flex items-center justify-between gap-2">
            <div className="text-[11px] text-ink-300">{t('pilot.priorityQuestion')}</div>
            <div className="flex gap-1 flex-shrink-0">
              {[true, false].map((v) => (
                <button
                  key={String(v)}
                  disabled={busy}
                  aria-pressed={check?.priorityFinding === v}
                  onClick={() => save('abnormal', check?.findingClass ?? null, v)}
                  className={`px-3 py-1 text-[10px] font-medium rounded-md border transition-colors disabled:opacity-60 ${check?.priorityFinding === v ? pick : idle}`}
                >
                  {t(v ? 'pilot.yes' : 'pilot.no')}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Preferences → Pilot ─────────────────────────────────────────────────────

function Progress({ label, n, target }: { label: string; n: number; target: number }) {
  const t = useT();
  const pct = progressPercent(n, target);
  return (
    <div>
      <div className="flex items-baseline justify-between text-xs">
        <span className="text-ink-200">{label}</span>
        <span className="font-mono text-ink-100">{t('pilot.ofTarget', { n, target })}</span>
      </div>
      <div className="mt-1 h-1.5 rounded-full bg-ink-950 overflow-hidden">
        <div className={`h-full ${pct >= 100 ? 'bg-normal' : 'bg-accent-500'}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function Headline({ label, rate, floor, met }: { label: string; rate: PilotRate; floor: number; met: boolean | null }) {
  const t = useT();
  return (
    <div className="p-3 bg-ink-850 rounded-lg border border-ink-800">
      <div className="text-[10px] text-ink-500 uppercase tracking-wider">{label}</div>
      <div className="text-xl font-bold font-mono text-ink-100 mt-0.5">{formatShare(rate.value)}</div>
      <div className="text-[11px] text-ink-400 font-mono">{rate.n > 0 ? `${rate.k} / ${rate.n}` : '—'}</div>
      {rate.ci && (
        <div className="text-[10px] text-ink-500 mt-0.5">
          {t('pilot.ci', { low: formatShare(rate.ci[0]), high: formatShare(rate.ci[1]) })}
        </div>
      )}
      <div className="mt-1.5 text-[10px] text-ink-500">
        {t('pilot.floor', { value: formatShare(floor) })}
        {met !== null && (
          <span className={`ml-1.5 severity-pill text-[9px] ${met ? 'severity-normal' : 'severity-critical'}`}>
            {t(met ? 'pilot.met' : 'pilot.notMet')}
          </span>
        )}
      </div>
    </div>
  );
}

function Line({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start justify-between gap-3 px-3 py-2 text-[11px] border-t border-ink-800 first:border-t-0">
      <span className="text-ink-400">{label}</span>
      <span className="text-ink-100 font-mono text-right flex-shrink-0">{value}</span>
    </div>
  );
}

/**
 * Pilot page: how many studies have a reading, the figures of protocol
 * section 7.1 for the model that is loaded now, and the export of the log
 * (administrator; GET /pilot/export.csv → native save dialog).
 */
export function PilotSection() {
  const { currentUser, health, addNotification } = useAppStore();
  const t = useT();
  const admin = isAdminRole(currentUser?.role);
  const reachable = !!health?.reachable;
  const [summary, setSummary] = useState<PilotSummary | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [exporting, setExporting] = useState(false);

  const load = useCallback(async () => {
    setState('loading');
    try {
      setSummary(await getPilotSummary());
      setState('ready');
    } catch (e) {
      console.warn('pilot summary failed:', e instanceof Error ? e.message : e);
      setState('error');
    }
  }, []);
  useEffect(() => { load(); }, [load]);

  const exportLog = async () => {
    if (!admin || exporting) return;
    setExporting(true);
    try {
      const dl = await downloadPilotLog();
      const bridge = window.electronAPI;
      if (bridge?.savePilotLog) {
        const res = await bridge.savePilotLog(dl.bytes, dl.filename);
        if (res.ok) {
          addNotification({ type: 'success', title: t('pilot.exported'), message: t('about.diagnosticsSavedBody', { path: res.path }) });
        } else if (!res.canceled) {
          console.warn('pilot-log:save failed:', res.error, res.detail);
          addNotification({ type: 'error', title: t('pilot.exportFailed'), message: t(ipcErrorKey(res.error)) });
        }
      } else {
        const url = URL.createObjectURL(new Blob([dl.bytes as BlobPart], { type: 'text/csv' }));
        const a = document.createElement('a');
        a.href = url;
        a.download = dl.filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
        addNotification({ type: 'success', title: t('pilot.exported'), message: t('about.diagnosticsDownloadedBody', { name: dl.filename }) });
      }
    } catch (e) {
      const message = e instanceof InvalidPayloadError ? t('settings.ipcErrPayload') : t(describeApiError(e).messageKey);
      addNotification({ type: 'error', title: t('pilot.exportFailed'), message });
    } finally {
      setExporting(false);
    }
  };

  const s = summary;
  return (
    <div>
      <div className="p-6 border-b border-ink-800 flex items-start justify-between gap-4">
        <div>
          <h3 className="text-lg font-bold text-ink-100">{t('pilot.title')}</h3>
          <p className="text-xs text-ink-400 mt-0.5 max-w-xl">{t('pilot.desc')}</p>
        </div>
        <button onClick={load} disabled={state === 'loading'} className="btn-ghost flex-shrink-0 disabled:opacity-50">
          {t('pilot.refresh')}
        </button>
      </div>

      <div className="p-6 space-y-5">
        {state === 'error' && (
          <div className="p-3 rounded-lg border severity-moderate text-xs">
            {reachable ? t('pilot.unavailable') : t('health.aiServerDown')}
          </div>
        )}

        {s && (
          <>
            <div className="space-y-3">
              <Progress label={t('pilot.progressChecked')} n={s.scored} target={s.targets.checked} />
              <Progress label={t('pilot.progressNormal')} n={s.scoredNormal} target={s.targets.normal} />
            </div>

            {s.checked === 0 ? (
              <div className="p-3 rounded-lg border border-ink-800 bg-ink-850/50 text-xs text-ink-400">{t('pilot.empty')}</div>
            ) : (
              <>
                {/* "met / not met" is a verdict on the pilot: shown only once the target numbers are reached */}
                <div className="grid grid-cols-2 gap-3">
                  <Headline label={t('pilot.sensitivity')} rate={s.sensitivity} floor={s.targets.sensitivity}
                    met={s.targets.enoughStudies ? s.targets.sensitivityMet : null} />
                  <Headline label={t('pilot.specificity')} rate={s.specificity} floor={s.targets.specificity}
                    met={s.targets.enoughStudies ? s.targets.specificityMet : null} />
                </div>
                {!s.targets.enoughStudies && (
                  <div className="text-[11px] text-ink-500 -mt-2">{t('pilot.judgedLater')}</div>
                )}

                <div className="bg-ink-850/50 rounded-lg border border-ink-800 overflow-hidden">
                  <Line label={t('pilot.flagRate')} value={formatRate(s.flagRate)} />
                  <Line label={t('pilot.ppv')} value={formatRate(s.ppv)} />
                  <Line label={t('pilot.npv')} value={formatRate(s.npv)} />
                  <Line label={t('pilot.priorityFlagged')} value={formatRate(s.priorityFlagged)} />
                  <Line label={t('pilot.otherFlagged')} value={formatRate(s.otherFlagged)} />
                </div>

                <div>
                  <div className="text-[10px] font-bold text-ink-500 uppercase tracking-wider mb-2">{t('pilot.byAge')}</div>
                  <div className="bg-ink-850/50 rounded-lg border border-ink-800 overflow-hidden">
                    <div className="grid grid-cols-[1fr_auto_auto] gap-x-4 px-3 py-1.5 text-[10px] text-ink-500 uppercase tracking-wider">
                      <span />
                      <span className="text-right w-28">{t('pilot.sensitivity')}</span>
                      <span className="text-right w-28">{t('pilot.specificity')}</span>
                    </div>
                    {s.byAgeBand.map((b) => (
                      <div key={b.band} className="grid grid-cols-[1fr_auto_auto] gap-x-4 px-3 py-2 text-[11px] border-t border-ink-800">
                        <span className="text-ink-300">{PILOT_BAND_KEYS[b.band] ? t(PILOT_BAND_KEYS[b.band]) : b.band}</span>
                        <span className="text-right w-28 font-mono text-ink-100">{formatRate(b.sensitivity)}</span>
                        <span className="text-right w-28 font-mono text-ink-100">{formatRate(b.specificity)}</span>
                      </div>
                    ))}
                    <div className="grid grid-cols-[1fr_auto_auto] gap-x-4 px-3 py-2 text-[11px] border-t border-ink-700 bg-ink-900/60">
                      <span className="text-ink-400">{t('pilot.ageRule')}</span>
                      <span className="text-right w-28 font-mono text-ink-300">{formatRate(s.ageRule.sensitivity)}</span>
                      <span className="text-right w-28 font-mono text-ink-300">{formatRate(s.ageRule.specificity)}</span>
                    </div>
                  </div>
                </div>

                <div className="bg-ink-850/50 rounded-lg border border-ink-800 overflow-hidden">
                  <Line label={t('pilot.model')} value={s.modelFingerprint || '—'} />
                  <Line label={t('pilot.notScored')} value={String(s.notScored - s.otherVersions)} />
                  <Line label={t('pilot.otherVersions')} value={String(s.otherVersions)} />
                </div>
              </>
            )}
          </>
        )}

        <div className="p-4 bg-ink-850 rounded-lg border border-ink-800">
          <div className="text-sm font-semibold text-ink-100 mb-1">{t('pilot.export')}</div>
          <div className="text-[11px] text-ink-500 mb-3 leading-relaxed">{t('pilot.exportDesc')}</div>
          <button
            onClick={exportLog}
            disabled={!admin || !reachable || exporting}
            title={admin ? undefined : t('settings.adminOnly')}
            className="btn-secondary disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {exporting ? t('about.exporting') : t('pilot.export')}
          </button>
          {!admin && <div className="text-[11px] text-ink-500 mt-2">🔒 {t('settings.adminOnlyHint')}</div>}
        </div>
      </div>
    </div>
  );
}
