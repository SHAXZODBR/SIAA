"""Pilot check: the radiologist's own one-click reading of a study, kept beside the AI flag.

The pilot protocol (docs/pilot_evaluation_protocol_en.md, sections 5 to 7) asks for one
decision per analysed study and a log without patient identifiers. Kept by hand in a
spreadsheet that log does not survive a busy department, so the application keeps it:

    reading            normal | abnormal | na      the radiologist's own conclusion
    finding_class      what the report describes   only for an abnormal reading
    priority_finding   should this study have been read first?

Everything else in a log row is taken from what the server already holds: the flag of the
validated detector and its score at the moment of the check, the model fingerprint, the age
band (never the birth date), whether a report was signed in the application and how long that
took. `agree / disagree` is derived (reading compared with the flag), so nobody has to think in
double negatives.

Nothing in this module reads or returns a patient name, patient ID, birth date, accession
number or study UID. The export identifies a study by the server's own study ID only.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime
from typing import Iterable, Optional

READINGS = ('normal', 'abnormal', 'na')
# What the signed report describes. 'vascular' = chronic small-vessel change; with 'atrophy' it
# is the age-typical group the shipped model follows, so it must be separable from the rest.
FINDING_CLASSES = ('tumor', 'stroke', 'hemorrhage', 'demyelination', 'atrophy', 'vascular', 'other')
AGE_BANDS = ('under 40', '40-59', '60+')

# Protocol section 6 and section 9 (criteria 1 and 2).
TARGET_CHECKED = 100
TARGET_NORMAL = 40
FLOOR_SENSITIVITY = 0.85
FLOOR_SPECIFICITY = 0.40

CSV_COLUMNS = (
    'study_id', 'date', 'radiologist', 'modality', 'ai_triage_flag', 'ai_score', 'reading',
    'triage_decision', 'report_finding_class', 'age_band', 'priority_finding', 'draft_used',
    'time_to_read_min', 'model_fingerprint', 'app_version',
)

_AGE_RE = re.compile(r'^\s*(\d{1,3})\s*([YMWD]?)\s*$', re.IGNORECASE)


# ---------------------------------------------------------------- age band

def _ymd(value) -> Optional[tuple[int, int, int]]:
    """(year, month, day) from a DICOM DA 'YYYYMMDD', an ISO date, or the integer SQLite makes of a DA."""
    if value is None:
        return None
    if isinstance(value, float):
        value = int(value)
    digits = re.sub(r'\D', '', str(value))
    if len(digits) < 8:
        return None
    y, m, d = int(digits[:4]), int(digits[4:6]), int(digits[6:8])
    if not (1850 <= y <= 2200 and 1 <= m <= 12 and 1 <= d <= 31):
        return None
    return y, m, d


def age_years(patient_age, birth_date=None, study_date=None) -> Optional[int]:
    """Age in whole years from DICOM PatientAge ('045Y', '018M', '003W', '010D') or, when that is
    missing, from birth date and study date. None when neither gives an answer."""
    if patient_age is not None:
        m = _AGE_RE.match(str(patient_age))
        if m:
            n, unit = int(m.group(1)), (m.group(2) or 'Y').upper()
            years = {'Y': n, 'M': n // 12, 'W': n // 52, 'D': n // 365}[unit]
            if 0 <= years <= 120:
                return years
    born, seen = _ymd(birth_date), _ymd(study_date)
    if born and seen:
        years = seen[0] - born[0] - (1 if (seen[1], seen[2]) < (born[1], born[2]) else 0)
        if 0 <= years <= 120:
            return years
    return None


def age_band(patient_age, birth_date=None, study_date=None) -> Optional[str]:
    """'under 40' | '40-59' | '60+' (the protocol's three bands); None when the age is unknown."""
    years = age_years(patient_age, birth_date, study_date)
    if years is None:
        return None
    if years < 40:
        return AGE_BANDS[0]
    if years < 60:
        return AGE_BANDS[1]
    return AGE_BANDS[2]


# ---------------------------------------------------------------- what the AI said

def ai_snapshot(study: Optional[dict], ai_row: Optional[dict]) -> dict:
    """{'ai_flag', 'ai_score', 'model_fingerprint'} of the VALIDATED detector for one study.

    ai_flag is None when no validated detector produced a result (study rejected, returned as
    'requires review', or only unvalidated detectors ran): such a check is kept but is not
    counted in sensitivity or specificity. ai_score is the abnormal probability of the triage
    detector when the stored finding allows it to be read back."""
    empty = {'ai_flag': None, 'ai_score': None, 'model_fingerprint': None}
    if not ai_row or not study or study.get('rejected') or study.get('requires_review'):
        return empty
    findings = [f for f in (ai_row.get('findings') or []) if isinstance(f, dict)]
    validated = [f for f in findings if f.get('status') == 'validated']
    if not validated:
        return empty
    score = None
    for f in validated:
        cls = str(f.get('class_name') or '').strip().lower()
        conf = f.get('confidence')
        if cls in ('abnormal', 'normal') and isinstance(conf, (int, float)) and not isinstance(conf, bool):
            score = float(conf) if cls == 'abnormal' else 1.0 - float(conf)
            score = round(min(1.0, max(0.0, score)), 4)
            break
    fingerprint = None
    for m in (ai_row.get('model_identity') or []):
        if isinstance(m, dict) and m.get('status') == 'validated' and m.get('sha256_12'):
            fingerprint = str(m['sha256_12'])
            break
    return {
        'ai_flag': any(bool(f.get('positive')) for f in validated),
        'ai_score': score,
        'model_fingerprint': fingerprint,
    }


def decision(reading: Optional[str], ai_flag) -> str:
    """agree | disagree | na: the reading compared with the AI flag (protocol section 5)."""
    if reading not in ('normal', 'abnormal') or ai_flag is None:
        return 'na'
    return 'agree' if (reading == 'abnormal') == bool(ai_flag) else 'disagree'


def clean_check(reading, finding_class=None, priority_finding=None) -> dict:
    """Validated, consistent fields for storage. Raises ValueError with a short reason code.

    A normal reading has no finding class and is never a priority finding; 'na' carries neither."""
    if reading not in READINGS:
        raise ValueError('bad_reading')
    if finding_class in ('', None):
        finding_class = None
    elif finding_class not in FINDING_CLASSES:
        raise ValueError('bad_finding_class')
    if priority_finding is not None and not isinstance(priority_finding, bool):
        raise ValueError('bad_priority_finding')
    if reading == 'normal':
        return {'reading': 'normal', 'finding_class': None, 'priority_finding': False}
    if reading == 'na':
        return {'reading': 'na', 'finding_class': None, 'priority_finding': None}
    return {'reading': 'abnormal', 'finding_class': finding_class, 'priority_finding': priority_finding}


# ---------------------------------------------------------------- numbers

def wilson(k: int, n: int, z: float = 1.959964) -> Optional[tuple[float, float]]:
    """95% Wilson score interval for k of n; None when n is 0."""
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # The ends are exact at 0 of n and n of n; do not let rounding print 0.9999999.
    low = 0.0 if k <= 0 else max(0.0, centre - half)
    high = 1.0 if k >= n else min(1.0, centre + half)
    return low, high


def _rate(k: int, n: int, with_ci: bool = False) -> dict:
    out = {'k': int(k), 'n': int(n), 'value': (round(k / n, 4) if n else None)}
    if with_ci:
        ci = wilson(k, n)
        out['ci'] = [round(ci[0], 4), round(ci[1], 4)] if ci else None
    return out


def _flag(row: dict) -> Optional[bool]:
    v = row.get('ai_flag')
    return None if v is None else bool(v)


def _sens_spec(rows: list[dict], with_ci: bool = False) -> dict:
    abnormal = [r for r in rows if r.get('reading') == 'abnormal']
    normal = [r for r in rows if r.get('reading') == 'normal']
    return {
        'sensitivity': _rate(sum(1 for r in abnormal if _flag(r)), len(abnormal), with_ci),
        'specificity': _rate(sum(1 for r in normal if not _flag(r)), len(normal), with_ci),
    }


def summarize(rows: Iterable[dict], current_fingerprint: Optional[str] = None) -> dict:
    """The numbers of protocol section 7.1 and of lines 1 and 2 of the report template.

    Only checks made against ONE model version are scored together (a model update restarts
    the count, protocol section 4): `current_fingerprint` when given, otherwise the version of
    the most recent check. Checks of other versions are counted in `other_versions`."""
    rows = [dict(r) for r in rows]
    by_reading = {k: sum(1 for r in rows if r.get('reading') == k) for k in READINGS}
    scorable = [r for r in rows if r.get('reading') in ('normal', 'abnormal') and _flag(r) is not None]

    fingerprint = current_fingerprint
    if not fingerprint:
        dated = sorted((r for r in scorable if r.get('model_fingerprint')),
                       key=lambda r: str(r.get('updated_at') or r.get('created_at') or ''))
        fingerprint = dated[-1]['model_fingerprint'] if dated else None
    scored = [r for r in scorable if not fingerprint or r.get('model_fingerprint') == fingerprint]

    n_abnormal = sum(1 for r in scored if r['reading'] == 'abnormal')
    n_normal = sum(1 for r in scored if r['reading'] == 'normal')
    flagged = [r for r in scored if _flag(r)]
    not_flagged = [r for r in scored if not _flag(r)]
    main = _sens_spec(scored, with_ci=True)
    sens, spec = main['sensitivity'], main['specificity']

    bands = []
    for band in AGE_BANDS:
        in_band = [r for r in scored if r.get('age_band') == band]
        bands.append({'band': band, 'checked': len(in_band), **_sens_spec(in_band)})
    with_age = [r for r in scored if r.get('age_band') in AGE_BANDS]
    older = lambda r: r.get('age_band') != AGE_BANDS[0]            # noqa: E731 - aged 40 or more
    age_rule = {
        'sensitivity': _rate(sum(1 for r in with_age if r['reading'] == 'abnormal' and older(r)),
                             sum(1 for r in with_age if r['reading'] == 'abnormal')),
        'specificity': _rate(sum(1 for r in with_age if r['reading'] == 'normal' and not older(r)),
                             sum(1 for r in with_age if r['reading'] == 'normal')),
    }

    priority = [r for r in scored if r['reading'] == 'abnormal' and r.get('priority_finding') in (1, True)]
    priority_ids = {id(r) for r in priority}
    others = [r for r in scored if id(r) not in priority_ids]

    sens_ok = sens['value'] is not None and sens['value'] >= FLOOR_SENSITIVITY
    spec_ok = spec['value'] is not None and spec['value'] >= FLOOR_SPECIFICITY
    return {
        'model_fingerprint': fingerprint,
        'checked': len(rows),
        'readings': by_reading,
        'scored': len(scored),
        'scored_abnormal': n_abnormal,
        'scored_normal': n_normal,
        'not_scored': len(rows) - len(scored),
        'other_versions': len(scorable) - len(scored),
        'sensitivity': sens,
        'specificity': spec,
        'ppv': _rate(sum(1 for r in flagged if r['reading'] == 'abnormal'), len(flagged)),
        'npv': _rate(sum(1 for r in not_flagged if r['reading'] == 'normal'), len(not_flagged)),
        'flag_rate': _rate(len(flagged), len(scored)),
        'by_age_band': bands,
        'age_rule_40_or_more': age_rule,
        'priority_flagged': _rate(sum(1 for r in priority if _flag(r)), len(priority)),
        'other_flagged': _rate(sum(1 for r in others if _flag(r)), len(others)),
        'targets': {
            'checked': TARGET_CHECKED, 'normal': TARGET_NORMAL,
            'sensitivity': FLOOR_SENSITIVITY, 'specificity': FLOOR_SPECIFICITY,
            'enough_studies': len(scored) >= TARGET_CHECKED and n_normal >= TARGET_NORMAL,
            'sensitivity_met': sens_ok if sens['n'] else None,
            'specificity_met': spec_ok if spec['n'] else None,
        },
    }


# ---------------------------------------------------------------- export

def _parse_time(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace('Z', '').strip())
    except ValueError:
        return None


def minutes_to_sign(analyzed_at, signed_at) -> Optional[int]:
    """Whole minutes from the end of the analysis to the first signature, when both are known
    and in that order. A study signed days later is not a reading time: capped at 8 hours."""
    start, end = _parse_time(analyzed_at), _parse_time(signed_at)
    if not start or not end:
        return None
    minutes = (end - start).total_seconds() / 60.0
    if minutes < 0 or minutes > 8 * 60:
        return None
    return int(round(minutes))


def _yes_no(value) -> str:
    if value is None:
        return ''
    return 'yes' if value else 'no'


def csv_row(row: dict) -> list[str]:
    """One log line in CSV_COLUMNS order. `row` is a DB row of list_pilot_checks()."""
    reading = row.get('reading') or ''
    flag = _flag(row)
    if reading == 'normal':
        finding = 'normal'
    elif reading == 'abnormal':
        finding = row.get('finding_class') or ''
    else:
        finding = ''
    score = row.get('ai_score')
    minutes = minutes_to_sign(row.get('ai_analyzed_at'), row.get('first_signed_at'))
    return [
        str(row.get('study_id') or ''),
        str(row.get('updated_at') or row.get('created_at') or '')[:10],
        str(row.get('user_id') or ''),
        str(row.get('modality') or ''),
        _yes_no(flag),
        '' if score is None else f'{float(score):.4f}',
        reading,
        decision(reading, flag),
        finding,
        str(row.get('age_band') or ''),
        _yes_no(None if row.get('priority_finding') is None else bool(row.get('priority_finding'))),
        _yes_no(bool(row.get('first_signed_at'))),
        '' if minutes is None else str(minutes),
        str(row.get('model_fingerprint') or ''),
        str(row.get('app_version') or ''),
    ]


def to_csv(rows: Iterable[dict]) -> str:
    """The whole log as CSV text (header + one line per checked study, oldest first)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\r\n')
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow(csv_row(row))
    return buf.getvalue()
