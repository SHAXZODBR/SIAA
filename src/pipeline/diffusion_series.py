"""
================================================================================
  SENTINEL — DWI (b ~ 1000) + ADC OF A BRAIN MRI STUDY ON ONE FIXED GRID
================================================================================
  The restricted-diffusion rule (src/inference/dwi_lesion.py) was measured on
  arrays built by exactly the steps below (experiment cache 'new1_brain_v2',
  ~/SIAA_DATA/experiments/mil_2026-11/build_cache.py v2, independently reviewed
  on 2026-11-14). Production must feed the rule the SAME representation, so
  this module is a port of that builder, limited to the two diffusion series:

    1. Read every header. Keep MR series whose description says FLAIR, T2,
       DWI or ADC (brain_mri_preprocessor.detect_sequence). A DWI series is
       split by b-value: b0 and b1000 usually share one series.
    2. A candidate is axial, has at least 10 slices and an in-plane field of
       view of at most 280 mm (a body station scanned in the same visit is
       never a head).
    3. The reference is the axial FLAIR, else the axial T2. DWI (b 700..1600)
       and ADC must overlap it in z by at least half and share its frame of
       reference when both carry one. Without a reference the DWI with the
       most slices is taken and the ADC must overlap the DWI.
    4. Slices are ordered feet -> head by their position along the slice normal.
    5. Every slice is put on the same physical field of view (240 x 240 mm,
       centred, pad / crop: never squashed) and resized to 448 px.
    6. Intensity: DWI 0 .. the 99.5th percentile of the volume's positive
       voxels; ADC a FIXED window 0 .. 3000, so ADC = level * 3000 / 255 in
       10^-6 mm2/s. Both are stored as uint8.

  ADC units. Siemens writes the ADC map in 10^-6 mm2/s with no rescale. Where a
  file carries a rescale slope / intercept (other vendors, enhanced objects) it
  is applied; if the brain's median ADC is then off by a power of ten it is
  brought back, and the factor is reported in `info`. Formats other than the
  Siemens one above have NOT been validated: the rule itself declines to run
  when the tissue values are not plausible.

  Nothing here logs or returns a patient identifier.
================================================================================
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from src.pipeline.brain_mri_preprocessor import detect_sequence, orientation_from_iop
from src.pipeline.dicom_objects import is_image_object

GRID_PX = 448
FOV_MM = 240.0
MAX_FOV_MM = 280.0
ADC_WINDOW = 3000.0
B_RANGE = (700.0, 1600.0)
MIN_FRAMES = 10
# T2-weighted series that are not the routine axial T2 of the brain protocol
BAD_T2 = ('stir', 'haste', 'dixon', 'flair', 'blade_fs', 'spc', 'space', 'ciss', 'medic', 'swi', 'star', 'tirm')
# brain median ADC in 10^-6 mm2/s: used only to recognise a power-of-ten unit difference
_ADC_TARGET = 800.0
_ADC_OK = (450.0, 1400.0)


@dataclass
class DiffusionPair:
    ok: bool
    reason: str = ''
    dwi: Optional[np.ndarray] = None        # (n, 448, 448) uint8, feet -> head
    adc: Optional[np.ndarray] = None        # (n, 448, 448) uint8, level * 3000 / 255 = 10^-6 mm2/s
    z_dwi: Optional[np.ndarray] = None      # mm along the slice normal
    z_adc: Optional[np.ndarray] = None
    b_value: Optional[float] = None
    image_numbers: list = field(default_factory=list)   # the scanner's own image / frame number of each DWI slice
    info: dict = field(default_factory=dict)            # counts and choices; no identifiers


def _frame_table(ds) -> list[dict]:
    """One dict per frame: idx (None for a classic single-frame file), ipp, iop, b, ps, slope, intercept, number."""
    pf = getattr(ds, 'PerFrameFunctionalGroupsSequence', None)
    sh = getattr(ds, 'SharedFunctionalGroupsSequence', None)

    def parse(item, d):
        po = getattr(item, 'PlaneOrientationSequence', None)
        if po and getattr(po[0], 'ImageOrientationPatient', None) is not None:
            d['iop'] = [float(x) for x in po[0].ImageOrientationPatient]
        pp = getattr(item, 'PlanePositionSequence', None)
        if pp and getattr(pp[0], 'ImagePositionPatient', None) is not None:
            d['ipp'] = [float(x) for x in pp[0].ImagePositionPatient]
        md = getattr(item, 'MRDiffusionSequence', None)
        if md and getattr(md[0], 'DiffusionBValue', None) is not None:
            d['b'] = float(md[0].DiffusionBValue)
        pm = getattr(item, 'PixelMeasuresSequence', None)
        if pm and getattr(pm[0], 'PixelSpacing', None) is not None:
            d['ps'] = (float(pm[0].PixelSpacing[0]), float(pm[0].PixelSpacing[1]))
        pv = getattr(item, 'PixelValueTransformationSequence', None)
        if pv:
            try:
                d['slope'] = float(getattr(pv[0], 'RescaleSlope', 1.0) or 1.0)
                d['intercept'] = float(getattr(pv[0], 'RescaleIntercept', 0.0) or 0.0)
            except (TypeError, ValueError):
                pass
        return d

    if pf:
        shared = parse(sh[0], {}) if sh else {}
        return [parse(it, dict(shared, idx=i, number=i + 1)) for i, it in enumerate(pf)]
    d: dict = {'idx': None}
    try:
        d['number'] = int(getattr(ds, 'InstanceNumber', 0) or 0)
    except (TypeError, ValueError):
        d['number'] = 0
    if getattr(ds, 'ImageOrientationPatient', None) is not None:
        d['iop'] = [float(x) for x in ds.ImageOrientationPatient]
    if getattr(ds, 'ImagePositionPatient', None) is not None:
        d['ipp'] = [float(x) for x in ds.ImagePositionPatient]
    for tag in ((0x0018, 0x9087), (0x0019, 0x100C)):
        v = ds.get(tag)
        if v is not None and v.value not in (None, ''):
            try:
                d['b'] = float(v.value if not isinstance(v.value, bytes) else v.value.decode(errors='ignore').strip('\x00 '))
                break
            except Exception:
                pass
    if 'b' not in d:
        # older software keeps the b-value only in the sequence name ('ep_b1000t')
        m = re.search(r'(?:^|[^a-z])b(\d{2,4})(?:t|[^0-9]|$)', str(getattr(ds, 'SequenceName', '') or '').lower())
        if m:
            d['b'] = float(m.group(1))
    if getattr(ds, 'PixelSpacing', None) is not None:
        d['ps'] = (float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1]))
    try:
        d['slope'] = float(getattr(ds, 'RescaleSlope', 1.0) or 1.0)
        d['intercept'] = float(getattr(ds, 'RescaleIntercept', 0.0) or 0.0)
    except (TypeError, ValueError):
        pass
    return [d]


def _to_grid(sl: np.ndarray, ps: tuple) -> np.ndarray:
    """Centre pad / crop a native slice (already scaled to 0..1) to 240 x 240 mm, then 448 x 448 px."""
    from PIL import Image
    th, tw = int(round(FOV_MM / ps[0])), int(round(FOV_MM / ps[1]))
    h, w = sl.shape
    canvas = np.zeros((th, tw), np.float32)
    sy, sx = max(0, (h - th) // 2), max(0, (w - tw) // 2)
    dy, dx = max(0, (th - h) // 2), max(0, (tw - w) // 2)
    hh, ww = min(h, th), min(w, tw)
    canvas[dy:dy + hh, dx:dx + ww] = sl[sy:sy + hh, sx:sx + ww]
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8)).resize((GRID_PX, GRID_PX), Image.BILINEAR)
    return np.asarray(im)


def _otsu(a: np.ndarray) -> float:
    h, edges = np.histogram(a, bins=256)
    h = h.astype(np.float64)
    c = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(h)
    m = np.cumsum(h * c)
    wb, wf = w[:-1], w[-1] - w[:-1]
    ok = (wb > 0) & (wf > 0)
    between = np.zeros(255)
    between[ok] = wb[ok] * wf[ok] * ((m[:-1][ok] / wb[ok]) - ((m[-1] - m[:-1][ok]) / wf[ok])) ** 2
    return float(c[int(np.argmax(between))])


def _adc_unit_factor(adc_vol: np.ndarray, dwi_vol: Optional[np.ndarray]) -> tuple[float, float]:
    """(factor, brain median after the factor). The factor is a power of ten that brings the brain's
    median ADC to about 800 (10^-6 mm2/s); 1.0 for the validated Siemens format."""
    vals = adc_vol
    if dwi_vol is not None and dwi_vol.shape == adc_vol.shape:
        brain = dwi_vol > _otsu(dwi_vol)
        vals = adc_vol[brain]
    vals = vals[vals > 0]
    if vals.size < 1000:
        return 1.0, 0.0
    med = float(np.median(vals))
    if med <= 0:
        return 1.0, 0.0
    if _ADC_OK[0] <= med <= _ADC_OK[1]:
        return 1.0, med
    factor = 10.0 ** round(float(np.log10(_ADC_TARGET / med)))
    return factor, med * factor


def load_diffusion_pair(dicom_paths: list) -> DiffusionPair:
    """Pick, order, scale and resample the brain DWI (b ~ 1000) and its ADC map. See the module header."""
    try:
        import pydicom
    except ImportError:                       # pragma: no cover - pydicom is a hard dependency
        return DiffusionPair(False, 'pydicom not available')

    units: dict = defaultdict(lambda: {'frames': []})
    for f in dicom_paths:
        f = Path(f)
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if str(getattr(ds, 'Modality', '')).upper() != 'MR' or not hasattr(ds, 'Rows'):
            continue
        desc = str(getattr(ds, 'SeriesDescription', '') or getattr(ds, 'ProtocolName', '') or '')
        seq = detect_sequence(desc) or 'unknown'
        if seq not in ('FLAIR', 'T2', 'DWI', 'ADC'):
            continue
        suid = str(getattr(ds, 'SeriesInstanceUID', f.parent.name))
        try:
            table = _frame_table(ds)
        except Exception:
            continue
        for fr in table:
            if 'iop' not in fr or 'ipp' not in fr or 'ps' not in fr:
                continue
            b = fr.get('b') if seq == 'DWI' else None
            u = units[(suid, b)]
            u.setdefault('seq', seq)
            u.setdefault('desc', desc)
            u.setdefault('series_number', int(getattr(ds, 'SeriesNumber', 0) or 0))
            u.setdefault('shape', (int(ds.Rows), int(ds.Columns)))
            u.setdefault('for', str(getattr(ds, 'FrameOfReferenceUID', '') or ''))
            u['frames'].append((f, fr['idx'], fr['iop'], fr['ipp'], fr['ps'],
                                fr.get('slope', 1.0), fr.get('intercept', 0.0), fr.get('number', 0)))

    cand = []
    for (suid, b), u in units.items():
        fr = u['frames']
        if len(fr) < MIN_FRAMES:
            continue
        iop = fr[0][2]
        if orientation_from_iop(iop) != 'axial':
            continue
        n = np.cross(np.array(iop[:3]), np.array(iop[3:6]))
        z = np.array([float(np.dot(np.array(p[3]), n)) for p in fr])
        if n[2] < 0:
            z = -z                                   # feet -> head whatever the stacking direction
        ps = fr[0][4]
        fov = (u['shape'][0] * ps[0], u['shape'][1] * ps[1])
        if max(fov) > MAX_FOV_MM:
            continue                                 # a body station, never a head
        cand.append(dict(u, suid=suid, b=b, z=z, zmin=float(z.min()), zmax=float(z.max()), n=len(fr), ps=ps, fov=fov))

    def overlap(c, ref):
        lo, hi = max(c['zmin'], ref['zmin']), min(c['zmax'], ref['zmax'])
        return max(0.0, hi - lo) / max(1e-6, ref['zmax'] - ref['zmin'])

    def pick(pool, ref=None):
        if ref is not None:
            pool = [c for c in pool if overlap(c, ref) >= 0.5 and (not c['for'] or not ref['for'] or c['for'] == ref['for'])]
        if not pool:
            return None
        return max(pool, key=lambda c: ((overlap(c, ref) if ref is not None else 0) > 0.8, c['n'], c['series_number']))

    flair = pick([c for c in cand if c['seq'] == 'FLAIR'])
    t2_pool = [c for c in cand if c['seq'] == 'T2' and not any(t in c['desc'].lower() for t in BAD_T2)]
    t2 = pick(t2_pool, flair) if flair is not None else pick([c for c in t2_pool if 15 <= c['n'] <= 60])
    ref = flair if flair is not None else t2
    dwi_pool = [c for c in cand if c['seq'] == 'DWI' and c['b'] is not None and B_RANGE[0] <= c['b'] <= B_RANGE[1]]
    adc_pool = [c for c in cand if c['seq'] == 'ADC']
    info: dict = {'reference': 'FLAIR' if flair is not None else ('T2' if t2 is not None else 'none'),
                  'dwi_candidates': len(dwi_pool), 'adc_candidates': len(adc_pool)}
    if ref is not None:
        dwi_c, adc_c = pick(dwi_pool, ref), pick(adc_pool, ref)
    else:
        dwi_c = pick(dwi_pool)
        adc_c = pick(adc_pool, dwi_c) if dwi_c is not None else None
    if dwi_c is None:
        return DiffusionPair(False, 'no axial diffusion series with b about 1000 in this study', info=info)
    if adc_c is None:
        return DiffusionPair(False, 'no ADC map that matches the diffusion series', info=info)

    cache: dict = {}

    def load(c):
        frames = sorted(zip(c['z'], range(len(c['frames']))), key=lambda t: t[0])
        outs, numbers = [], []
        for _z, i in frames:
            f, idx, _iop, _ipp, _ps, slope, intercept, number = c['frames'][i]
            if f not in cache:
                dsx = pydicom.dcmread(str(f), force=True)
                if not is_image_object(dsx):
                    return None, None, None
                cache[f] = dsx.pixel_array
            arr = cache[f]
            sl = arr[idx] if idx is not None and arr.ndim == 3 else arr
            if sl.ndim != 2:
                return None, None, None
            sl = sl.astype(np.float32)
            if slope != 1.0 or intercept != 0.0:
                sl = sl * slope + intercept
            outs.append(sl)
            numbers.append(number)
        main = Counter(o.shape for o in outs).most_common(1)[0][0]
        keep = [k for k, o in enumerate(outs) if o.shape == main]
        return (np.stack([outs[k] for k in keep]),
                np.array([frames[k][0] for k in keep], dtype=np.float32),
                [numbers[k] for k in keep])

    try:
        dwi_vol, z_dwi, numbers = load(dwi_c)
        adc_vol, z_adc, _ = load(adc_c)
    except Exception as e:
        logger.warning(f"diffusion pair: pixel data not readable ({type(e).__name__})")
        return DiffusionPair(False, f'diffusion images not readable ({type(e).__name__})', info=info)
    if dwi_vol is None or adc_vol is None or dwi_vol.shape[0] < MIN_FRAMES or adc_vol.shape[0] < MIN_FRAMES:
        return DiffusionPair(False, 'diffusion series incomplete', info=info)

    factor, brain_median = _adc_unit_factor(adc_vol, dwi_vol if dwi_vol.shape == adc_vol.shape else None)
    if factor != 1.0:
        adc_vol = adc_vol * factor
    fg = dwi_vol[dwi_vol > 0]
    hi = float(np.percentile(fg, 99.5)) if fg.size > 100 else float(dwi_vol.max() or 1)
    dwi8 = np.stack([_to_grid(s / max(hi, 1e-6), dwi_c['ps']) for s in dwi_vol])
    adc8 = np.stack([_to_grid(s / ADC_WINDOW, adc_c['ps']) for s in adc_vol])
    info.update({
        'b_value': dwi_c['b'], 'n_dwi': int(dwi_vol.shape[0]), 'n_adc': int(adc_vol.shape[0]),
        'native_shape': [int(dwi_vol.shape[1]), int(dwi_vol.shape[2])],
        'pixel_mm': [round(float(dwi_c['ps'][0]), 4), round(float(dwi_c['ps'][1]), 4)],
        'fov_mm': [round(float(dwi_c['fov'][0])), round(float(dwi_c['fov'][1]))],
        'adc_unit_factor': factor, 'adc_brain_median': round(brain_median),
        'coverage_mm': round(float(z_dwi.max() - z_dwi.min()), 1),
    })
    return DiffusionPair(True, '', dwi=dwi8, adc=adc8, z_dwi=z_dwi, z_adc=z_adc, b_value=dwi_c['b'],
                         image_numbers=[int(x or 0) for x in numbers], info=info)
