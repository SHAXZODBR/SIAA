"""
================================================================================
  SENTINEL — UNIFIED BRAIN MRI ANALYSIS (multi-finding detector panel)
================================================================================

  A brain MRI is not one question ("is there a glioma?"). A radiologist checks
  for MANY things: tumor, atrophy, stroke, white-matter disease, hemorrhage,
  hydrocephalus. So Sentinel runs a PANEL of detectors over one study and
  aggregates their findings — instead of a single 4-class tumor call.

  Honesty by design:
    Each detector declares a VALIDATION STATUS. We never present an
    unvalidated model's output as a confirmed diagnosis:

      • 'validated'     — checked against ground-truth labels on local data
      • 'pending'       — pretrained, calibrated-pending, plausible but UNVERIFIED
                          on this clinic's population (radiologist confirms)
      • 'experimental'  — pretrained on a different task/population; a screening
                          hint only, high false-positive risk

  Adding a new pathology = add one Detector entry. As the clinic collects
  labels (tumor/no-tumor, stroke y/n, …), detectors graduate pending→validated.

  This module deliberately ROUTES the right sequence to the right detector
  (T1ce/T1 axial for tumor, T1 for atrophy) and GATES non-brain studies out —
  reusing the fixes in brain_mri_preprocessor.py.

  One detector is not a trained model: 'restricted_diffusion' is a rule on the
  trace DWI and the ADC map (src/inference/dwi_lesion.py). It is the first one
  that names a finding, shows its place (slice + outline) and measures it
  (volume, diameter). It reads the study's original files itself
  (src/pipeline/diffusion_series.py), because it needs the b-value, the slice
  positions and the ADC in physical units, none of which the z-scored
  per-sequence volumes of BrainStudy keep.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable
import numpy as np
from loguru import logger

from src.pipeline.brain_mri_preprocessor import (
    process_brain_study, BrainStudy, central_band_best_slice, robust_normalize_slice,
    triage_sequence, central_slice_indices, TRIAGE_N_CENTRAL_SLICES,
)


# ----------------------------------------------------------------------------
# FINDING CATALOG — what the brain panel is DESIGNED to cover, with status.
# This is the single source of truth for "what can Sentinel detect in brain".
# ----------------------------------------------------------------------------
BRAIN_FINDING_CATALOG = [
    # key              human label                       status         model wired?
    ('tumor_class',    'Brain tumor (glioma/meningioma/pituitary)', 'pending',      True),
    ('tumor_seg_3d',   'Tumor segmentation + volume (3D BraTS)',    'pending',      True),
    ('restricted_diffusion', 'Restricted diffusion — recent infarct suspected (DWI + ADC rule)', 'pending', True),
    ('stroke',         'Ischemic stroke staging (DWI)',             'experimental', True),
    ('atrophy',        'Cerebral atrophy / dementia pattern',       'experimental', True),
    # --- roadmap: a loadable model exists but isn't wired yet (see
    #     scripts/download_brain_models.sh) or needs custom load / labels ---
    ('hemorrhage',     'Intracranial hemorrhage (CT via head_ct)',  'roadmap',      False),
    ('white_matter',   'White-matter disease / MS plaques (FLAIR)', 'roadmap',      False),
    ('hydrocephalus',  'Ventricular enlargement / hydrocephalus',   'roadmap',      False),
]


@dataclass
class Detector:
    key: str
    label: str
    status: str                 # validated | pending | experimental
    model_key: str              # registry key
    sequence_pref: tuple        # which sequences this detector wants (in order)
    # maps raw model class -> (is_positive, human finding text). None text = skip.
    interpret: Callable


def _slice_for(study: BrainStudy, prefs: tuple) -> Optional[dict]:
    """Pick a normalized 224-ready axial slice for the first available preferred
    sequence (axial only). Returns {sequence, slice} or None."""
    def is_axial(k):
        return (study.seq_meta.get(k, {}).get('orientation') or 'axial') == 'axial'
    for pref in prefs:
        if pref in study.sequences and is_axial(pref):
            vol = study.sequences[pref]
            slc = central_band_best_slice(vol) if vol.ndim == 3 else vol
            return {'sequence': pref, 'slice': robust_normalize_slice(slc)}
    # fall back to the study's own best choice
    sel = study.select_classifier_input()
    if sel and sel.get('slice') is not None:
        return {'sequence': sel['sequence'], 'slice': sel['slice']}
    return None


def _to_model_input(slc: np.ndarray) -> np.ndarray:
    from PIL import Image
    img = Image.fromarray((np.clip(slc, 0, 1) * 255).astype(np.uint8)).resize((224, 224))
    return np.array(img).astype(np.float32) / 255.0


def _triage_mean_probs(study: BrainStudy, sequence: str, predictor) -> dict:
    """Mean class-probs over up to 5 central slices of the given sequence —
    the SAME protocol the local triage model was trained and validated with
    (study-level sens / spec on the held-out local patients: see
    src/inference/validated_metrics.py, read from study_level_eval.json).
    Single-slice inference would be a different, unvalidated operating point.

    Preprocessing protocol (must stay identical to scripts/eval_study_level.py
    and scripts/build_training_set.py, guarded by
    tests/test_triage_protocol_parity.py):
        native-resolution slice → registry predictor (processor bilinear
        resize to 224).
    The normalized slice (float [0,1], 2-D, native resolution) goes STRAIGHT
    to the registry predictor, whose 2-D branch quantises to uint8 → RGB PIL →
    ViTImageProcessor (bilinear resize to 224×224) — exactly what the training
    PNGs (uint8 native-resolution, written by build_training_set.py) go through
    at train and gate time. Do NOT route this through _to_model_input(): its
    PIL bicubic pre-resize to 224 is a different operating point (measured on
    the 178-patient holdout: 8 study decisions flip, spec 0.47 → 0.40)."""
    vol = study.sequences[sequence]
    if vol.ndim != 3:
        slices = [robust_normalize_slice(vol)]
    else:
        # the slice rule shared with scripts/build_training_set.central_slices
        slices = [robust_normalize_slice(vol[i])
                  for i in central_slice_indices(vol.shape[0], TRIAGE_N_CENTRAL_SLICES)]
    acc: dict[str, float] = {}
    n = 0
    for slc in slices:
        # native resolution, float [0,1]: the registry predictor's 2-D branch
        # does uint8 → RGB → processor (bilinear 224) — same as training/eval
        probs = predictor(np.asarray(slc, dtype=np.float32))
        clean = {k: float(v) for k, v in probs.items() if not k.startswith('_')}
        if not clean:
            continue
        for k, v in clean.items():
            acc[k] = acc.get(k, 0.0) + v
        n += 1
    return {k: v / n for k, v in acc.items()} if n else {}


# ---- interpreters: turn a model's class probs into findings ----------------

def _interpret_triage(probs: dict) -> list[dict]:
    probs = {k: v for k, v in probs.items() if not k.startswith('_')}
    p_abn = probs.get('abnormal')
    if p_abn is None:
        return []
    if p_abn >= 0.5:
        return [{'positive': True, 'class': 'abnormal', 'confidence': float(p_abn),
                 'label': 'Abnormal study — prioritize for radiologist review (local triage)'}]
    from src.inference.validated_metrics import sensitivity_note   # 'sensitivity 90%' from the eval JSON
    return [{'positive': False, 'class': 'normal', 'confidence': float(1 - p_abn),
             'label': f'Not flagged by local triage ({sensitivity_note("en")} — not a normal certificate)'}]


def _interpret_tumor(probs: dict) -> list[dict]:
    probs = {k: v for k, v in probs.items() if not k.startswith('_')}
    if not probs:
        return []
    top, conf = max(probs.items(), key=lambda kv: kv[1])
    if top == 'no_tumor':
        return [{'positive': False, 'label': 'No tumor detected', 'class': top, 'confidence': float(conf)}]
    pretty = top.replace('_', ' ')
    return [{'positive': True, 'label': f'Suspected {pretty}', 'class': top, 'confidence': float(conf)}]


def _interpret_atrophy(probs: dict) -> list[dict]:
    probs = {k: v for k, v in probs.items() if not k.startswith('_')}
    if not probs:
        return []
    top, conf = max(probs.items(), key=lambda kv: kv[1])
    if top == 'Non_Demented':
        return [{'positive': False, 'label': 'No atrophy/dementia pattern', 'class': top, 'confidence': float(conf)}]
    pretty = top.replace('_', ' ')
    return [{'positive': True, 'label': f'Atrophy pattern: {pretty}', 'class': top, 'confidence': float(conf)}]


# Stroke model labels are Turkish / vary by repo. Map any of them to a clean
# acute/subacute/chronic-or-normal verdict so the interpreter is robust to the
# exact class strings the downloaded weights expose.
_STROKE_NEGATIVE = {'normalkronik', 'normal_or_chronic', 'normal', 'inme yok', 'inmeyok', 'no_stroke', 'kronik'}

def _interpret_stroke(probs: dict) -> list[dict]:
    probs = {k: v for k, v in probs.items() if not k.startswith('_')}
    if not probs:
        return []
    top, conf = max(probs.items(), key=lambda kv: kv[1])
    norm = str(top).lower().replace(' ', '').replace('-', '')
    if norm in _STROKE_NEGATIVE:
        return [{'positive': False, 'label': 'No acute/subacute infarct', 'class': top, 'confidence': float(conf)}]
    pretty = {
        'hiperakutakut': 'Acute / hyperacute infarct',
        'acute_infarct': 'Acute / hyperacute infarct',
        'subakut': 'Subacute infarct',
        'subacute_infarct': 'Subacute infarct',
        'inmevar': 'Stroke present',
    }.get(norm, f'Possible infarct: {str(top).replace("_", " ")}')
    return [{'positive': True, 'label': pretty, 'class': top, 'confidence': float(conf)}]


RESTRICTED_DIFFUSION_KEY = 'restricted_diffusion'
RESTRICTED_DIFFUSION_SEQUENCE = 'DWI+ADC'


def run_restricted_diffusion(file_paths: list, rule=None) -> dict:
    """The DWI + ADC rule over one study. Returns {'finding': dict | None, 'note': str}.

    finding is None when the rule could not run (no usable diffusion pair, or the
    input is outside what the rule was measured on): `note` then says why, and the
    detector does not count as run. A run without a region gives an explicitly
    NEGATIVE finding that never reads as "no infarct".

    The rule has no probability: 'confidence' is 1.0 (a region was found) or 0.0,
    and 'score_kind' = 'rule' tells every consumer not to print it as a percentage.
    """
    from src.pipeline.diffusion_series import load_diffusion_pair
    from src.inference import dwi_lesion

    detect = rule or dwi_lesion.detect_arrays
    pair = load_diffusion_pair([Path(p) for p in file_paths])
    if not pair.ok:
        return {'finding': None, 'note': f'Restricted-diffusion rule not run: {pair.reason}.'}
    res = detect(pair.dwi, pair.adc, pair.z_dwi, pair.z_adc)
    if not res.ok:
        return {'finding': None, 'note': f'Restricted-diffusion rule not run: {res.reason}.'}
    base = {
        'detector': RESTRICTED_DIFFUSION_KEY,
        'status': 'pending',
        'sequence_used': RESTRICTED_DIFFUSION_SEQUENCE,
        'score_kind': 'rule',
    }
    note = ''
    factor = pair.info.get('adc_unit_factor', 1.0)
    if factor != 1.0:
        note = (f'Restricted-diffusion rule: the ADC map was rescaled by {factor:g} to reach physical units; '
                f'this file format has not been validated.')
    if not res.positive:
        return {'note': note, 'finding': {
            **base, 'positive': False, 'confidence': 0.0, 'class_name': 'no_restricted_diffusion',
            'finding': (f'No region of restricted diffusion of {dwi_lesion.RULE["MIN_ML"]:.1f} ml or more '
                        f'(DWI + ADC rule; does not exclude a recent infarct)'),
        }}
    m = dwi_lesion.measurements(res, pair.image_numbers)
    image, outline = dwi_lesion.display_layers(pair.dwi, res)
    more = f', {m["n_regions"]} regions, {m["total_volume_ml"]:.1f} ml in all' if m['n_regions'] > 1 else ''
    return {'note': note, 'finding': {
        **base, 'positive': True, 'confidence': 1.0, 'class_name': 'restricted_diffusion',
        'finding': (f'Restricted diffusion — recent infarct suspected: {m["volume_ml"]:.1f} ml, '
                    f'{m["max_diameter_mm"]:.0f} mm across{more} (DWI + ADC rule)'),
        'measurements': m,
        'image_base64': image,       # the DWI slice of the largest region, as the rule saw it
        'heatmap_base64': outline,   # the outline as a separate transparent layer of the same size
    }}


DETECTORS = [
    # Local Uzbek-trained triage — the only detector validated on local data
    # (study-level sens / spec on held-out patients: src/inference/validated_metrics.py).
    # Runs the SAME 5-central-slice mean protocol it was validated with.
    Detector('triage', 'Study triage — normal vs abnormal (local)', 'validated', 'brain_triage',
             ('T1ce', 'T1', 'T2', 'FLAIR'), _interpret_triage),
    # A rule, not a model (dwi_lesion.py): names the finding, outlines it and measures it.
    # Evidence on local studies exists (14 of 16 recent infarcts, 9.5 % false alarms) but it is
    # not a locked, radiologist-confirmed set: 'pending', off by default.
    Detector(RESTRICTED_DIFFUSION_KEY, 'Restricted diffusion (DWI + ADC rule)', 'pending',
             'brain_restricted_diffusion', ('DWI', 'ADC'), lambda probs: []),
    Detector('tumor_class', 'Brain tumor', 'pending', 'brain_tumor_class',
             ('T1ce', 'T1', 'T2', 'FLAIR'), _interpret_tumor),
    # Stroke wants diffusion (DWI), then ADC/FLAIR. Skipped automatically until
    # the weights are downloaded (get_model returns unavailable -> detector off).
    Detector('stroke', 'Ischemic stroke', 'experimental', 'brain_stroke',
             ('DWI', 'ADC', 'FLAIR', 'T2'), _interpret_stroke),
    Detector('atrophy', 'Cerebral atrophy / dementia', 'experimental', 'brain_dementia',
             ('T1', 'T1ce', 'T2'), _interpret_atrophy),
]


def _triage_not_validated_reason() -> str:
    """'' when the loaded brain_triage weights are a validated release, else why not.

    Reads validated_metrics.METRICS at call time (POST /models/import reloads
    it). A gate-failed eval → its reason. No eval next to the model (METRICS
    came from the built-in fallback) is only trusted when the LOADED weights
    are the fallback release itself — an imported/hand-copied model without
    study_level_eval.json must never inherit another release's 'validated'."""
    from src.inference import validated_metrics as _vm
    m = _vm.METRICS
    if not m.validated:
        return m.not_validated_reason or 'release gate not passed'
    if m.source == 'json':
        return ''
    try:
        from src.inference.model_registry import get_model_identity
        loaded = (get_model_identity('brain_triage') or {}).get('sha256_12')
    except Exception as e:                      # identity unknown → do not claim validated
        logger.warning(f"triage identity unavailable ({e}); output labelled pending")
        return 'model identity unavailable'
    if loaded and loaded != m.identity:
        return f'no study_level_eval.json for the loaded weights {loaded}'
    return ''


def analyze_brain_study(file_paths: list, device: str = 'cpu',
                        include_experimental: bool = True, *,
                        detector_statuses: Optional[set[str]] = None,
                        skip_detectors: Optional[set[str]] = None) -> dict:
    """Run the brain detector panel over one study.

    skip_detectors: detector keys that are not part of this installation's panel
    (the server's SENTINEL_PENDING_DETECTORS allow-list): never run, never loaded.

    detector_statuses: when not None, only detectors whose STATIC status
    (Detector.status: validated / pending / experimental) is in the set are
    run — a hidden detector's model is never even loaded (contract D1: pending
    detectors are off by default in hospital builds). include_experimental is
    applied on top, unchanged. None = every detector (legacy behaviour).

    Returns a dict with: rejected/non_brain, sequences_present, findings (each
    tagged with status + the detector + sequence used), and a roadmap of
    not-yet-wired finding types so the UI can show honest coverage.
    """
    from src.inference.model_registry import get_model
    allowed = None if detector_statuses is None else {str(s) for s in detector_statuses}

    study = process_brain_study([Path(p) for p in file_paths])
    if study.num_sequences == 0:
        return {'error': 'No readable DICOM image series in study', 'findings': []}

    non_brain = study.non_brain_reason
    if non_brain is not None:
        return {
            'rejected': True, 'requires_review': True, 'non_brain_reason': non_brain,
            'sequences_present': list(study.sequences.keys()), 'findings': [],
            'note': f'Not analyzed by the brain panel: {non_brain}.',
        }

    findings = []
    detectors_run = []
    notes: list[str] = []
    preview_slice = None   # the routed classifier slice (full-res, [0,1]) for the viewer
    for det in DETECTORS:
        if det.status == 'experimental' and not include_experimental:
            continue
        if allowed is not None and det.status not in allowed:
            logger.debug(f"Detector {det.key} not run: status '{det.status}' is switched off")
            continue
        if skip_detectors and det.key in skip_detectors:
            logger.debug(f"Detector {det.key} not run: not part of this installation's panel")
            continue
        entry = get_model(det.model_key, device=device)
        if not entry or not entry.get('available'):
            why = (entry or {}).get('reason', '') or 'model not loaded'
            logger.debug(f"Detector {det.key} unavailable: {why}")
            if det.status != 'experimental':
                # the server returns a not-analysed result when nothing ran; say why
                notes.append(f'{det.label} detector not run: model unavailable ({why}).')
            continue
        if det.key == RESTRICTED_DIFFUSION_KEY:
            try:
                out = run_restricted_diffusion(file_paths, entry.get('predictor'))
            except Exception as e:
                logger.warning(f"Detector {det.key} failed: {e}")
                notes.append(f'{det.label} detector not run: analysis failed ({type(e).__name__}).')
                continue
            if out.get('note'):
                notes.append(out['note'])
            if out.get('finding'):
                detectors_run.append(det.key)
                findings.append(out['finding'])
            continue
        if det.key == 'triage':
            # the validated protocol only: an axial series with usable slices (the SAME rule
            # the training set and the gate were built with). No such series → the triage is
            # NOT run: a sagittal/coronal-only study is outside the validated population.
            seq = triage_sequence(study)
            if seq is None:
                notes.append('Local triage not run: no axial series with usable slices — the '
                             'triage model is validated on axial central slices only.')
                continue
            vol = study.sequences[seq]
            slc = central_band_best_slice(vol) if vol.ndim == 3 else vol
            picked = {'sequence': seq, 'slice': robust_normalize_slice(slc)}
        else:
            picked = _slice_for(study, det.sequence_pref)
        if picked is None:
            continue
        if preview_slice is None or det.key == 'tumor_class':
            preview_slice = picked['slice']
        try:
            if det.key == 'triage':
                # validated protocol: mean probs over 5 central slices
                probs = _triage_mean_probs(study, picked['sequence'], entry['predictor'])
            else:
                probs = entry['predictor'](_to_model_input(picked['slice']))
        except Exception as e:
            logger.warning(f"Detector {det.key} failed: {e}")
            notes.append(f'{det.label} detector not run: inference failed ({type(e).__name__}).')
            continue
        detectors_run.append(det.key)
        status = det.status
        if det.key == 'triage':
            why_not = _triage_not_validated_reason()
            if why_not:
                # the eval next to the model says it did NOT pass the release gate (e.g. an
                # --allow-unvalidated demo bundle), or there is no eval for THESE weights:
                # never label its output 'validated'
                status = 'pending'
                notes.append(f'Local triage model is NOT a validated release '
                             f'({why_not}); its output is unverified.')
        for f in det.interpret(probs):
            label = f['label']
            if det.key == 'triage' and status != 'validated' and f.get('class') == 'normal':
                # the interpreter quotes the release's sensitivity — not these weights'
                from src.inference.validated_metrics import sensitivity_note
                label = (f'Not flagged by local triage ({sensitivity_note("en", validated=False)} '
                         f'— not a normal certificate)')
            findings.append({
                'detector': det.key,
                'finding': label,
                'class_name': f.get('class'),
                'confidence': round(f['confidence'], 4),
                'positive': f['positive'],
                'status': status,             # pending / experimental / validated
                'sequence_used': picked['sequence'],
            })

    # Surface positives first, then by confidence
    findings.sort(key=lambda f: (not f['positive'], -f['confidence']))

    # OR-ensemble safety net: there is NO "normal" model, so we can NEVER clear a
    # scan as normal — only flag the specific findings the panel detects. If any
    # detector fires, mark abnormal; if none fire, say explicitly that this is
    # NOT a normal read (out-of-scope pathology would be invisible to the panel).
    positives = [f for f in findings if f.get('positive')]
    covered = [d.label for d in DETECTORS if d.key in detectors_run]
    overall_assessment = {
        'abnormal_flagged': bool(positives),
        'flags': [f['finding'] for f in positives],
        'text': (
            'ABNORMAL — flagged for review: ' + '; '.join(f['finding'] for f in positives)
            if positives else
            'No finding flagged by the panel. This is NOT a normal read — the panel only '
            f'detects [{", ".join(covered)}]. Any other pathology requires full radiologist review.'
        ),
    }

    return {
        'rejected': False,
        'sequences_present': list(study.sequences.keys()),
        'detectors_run': detectors_run,
        'findings': findings,
        'overall_assessment': overall_assessment,
        'has_brats_quartet': study.has_brats_quartet,
        'notes': notes,
        'patient_id': study.patient_id,
        'study_uid': study.study_uid,
        # numpy array — callers must pop this before JSON-serialising the result
        '_preview_slice': preview_slice,
        'coverage': [
            {'key': k, 'label': lbl, 'status': st, 'wired': wired}
            for (k, lbl, st, wired) in BRAIN_FINDING_CATALOG
        ],
        'disclaimer': (
            'Triage assistant: flags only the listed findings — it CANNOT certify a scan '
            'as normal. Findings marked "pending" are unvalidated on this clinic\'s population; '
            '"experimental" are screening hints. A radiologist reads and signs every study.'
        ),
    }
