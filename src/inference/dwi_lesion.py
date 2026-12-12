"""
================================================================================
  SENTINEL — RESTRICTED DIFFUSION ON DWI + ADC (rule, no trained model)
================================================================================
  WHAT
    Finds regions that are bright on the trace DWI (b ~ 1000) AND low on the ADC
    map: restricted diffusion, the MR signature of a recent infarct. For each
    region it gives the place (slice + outline) and the size (volume, largest
    in-plane diameter). This is the first panel detector that names a finding,
    shows where it is and measures it.

  WHY A RULE AND NOT A MODEL
    ADC is a physical quantity (10^-6 mm2/s): normal brain tissue is about
    700-900, tissue with restricted diffusion is below about 620 (the threshold
    stroke software uses for the infarct core). So a fixed threshold means the
    same thing in every patient, and nothing has to be learned from the 16
    recent infarcts the clinic's data holds.

  EVIDENCE (2026-12-01, experiment ~/SIAA_DATA/experiments/dwi_infarct_2026-12)
    541 brain MRI studies (534 patients) of one clinic, one scanner family
    (Siemens, 'ep2d_diff_3scan_trace'), reference = the wording of the
    radiologist's report conclusion (scripts/report_priority.py, rules-v2):
      * recent infarct named in the report:      14 of 16 flagged (95 % CI 0.64-0.97)
      * no priority finding in the report:       46 of 486 flagged (9.5 %, CI 7.2-12.4 %)
      * old infarct (report class stroke):       1 of 18 flagged
      * flag rate by age (no priority finding):  15/229 under 40, 18/160 at 40-59, 12/92 at 60+
      * other priority findings flagged:         5 of 39 (2 haemorrhages, 2 masses, 1 vascular)
    The rule was changed twice WITHOUT reading the labels (overall flag rate and
    contact sheets only); the labels were joined once, after it was frozen.

  WHAT THIS DOES NOT SHOW
    * 16 positives: the true sensitivity is somewhere between 64 % and 97 %.
    * The reference is a sentence in a report, not an outline: the LOCATION and the
      VOLUME have not been checked by a radiologist. The region is the ADC <= 620
      core and is often smaller than the bright area on DWI.
    * Restricted diffusion is not only infarct (abscess, some tumours, fresh blood).
    * False alarms are small (median about 0.2 ml): crossing tracts at the brainstem
      midline, susceptibility at the frontal skull base, the cortical edge.
    * Slices at the skull base are skipped: an infarct of the medulla is out of reach.
    * One scanner family. Other vendors' ADC units are checked (tissue median must be
      plausible) and the rule declines to run when they are not.
    Therefore the detector's status is 'pending': off by default, and never a
    validated result until radiologists have confirmed it on a locked set.

  INPUT
    The arrays built by src/pipeline/diffusion_series.py: DWI and ADC as uint8 on a
    240 mm field of view at 448 px, slices feet -> head, aligned one to one;
    DWI scaled so that the volume's 99.5th percentile is 255, ADC with the fixed
    window 0..3000 (ADC = level * 3000 / 255). The rule's numbers are tied to this
    representation: do not feed it anything else.
================================================================================
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

RULE_VERSION = 'dwi-rule-v3'

# Frozen on 2026-12-01 BEFORE the report labels were joined. Changing any number makes the
# evidence above void: re-measure on studies the rule has never seen, and bump RULE_VERSION.
RULE: dict = dict(
    ERODE_MM=3.0,            # the brain mask is eroded in plane (edge partial volume, scalp)
    ADC_MIN=200.0,           # below this an ADC value is background / a failed fit, not tissue
    ADC_MAX=620.0,           # restricted diffusion (10^-6 mm2/s)
    K_SIGMA=3.0,             # DWI >= slice median + K robust sigma ...
    RATIO=1.25,              # ... and >= RATIO * slice median
    CEIL=250.0,              # a threshold above the uint8 ceiling can never be met
    MIN_ML=0.10,             # smallest region reported
    REF_ADC=(500.0, 1100.0),  # voxels taken as normal tissue for the DWI reference
    LOCAL_SIGMA_MM=12.0,     # a region needs SEED voxels that are also brighter than
    LOCAL_RATIO=1.20,        # LOCAL_RATIO * the Gaussian local mean of their surroundings
    SEED_MIN_VOX=20,
    SLICE_REF_MIN_VOX=1500,  # fewer reference voxels in a slice -> the volume's reference
    LOW_AREA_FRAC=0.40,      # lower-half slices with a smaller mask (skull base, neck) are skipped
)

GRID_PX = 448
FOV_MM = 240.0
PX_MM = FOV_MM / GRID_PX
ADC_PER_LEVEL = 3000.0 / 255.0

# Outside these the input is not what the rule was measured on: it declines to run.
# Measured range over the 541 studies: tissue ADC median 718-918, slice spacing 4.6-6.5 mm,
# 21-31 slices, brain mask 700-1420 ml (1st-99th percentile).
PLAUSIBLE_TISSUE_ADC = (600.0, 1000.0)
TESTED_DZ_MM = (3.0, 8.0)
MIN_SLICES = 8
MIN_REF_VOXELS = 5000


def rule_fingerprint() -> str:
    """sha256 of the rule's version and numbers: its identity on every result and PDF,
    the way a model's weights hash is. It changes whenever the rule changes."""
    canon = json.dumps({'version': RULE_VERSION, 'rule': RULE, 'grid_px': GRID_PX, 'fov_mm': FOV_MM,
                        'adc_per_level': ADC_PER_LEVEL}, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canon.encode()).hexdigest()


@dataclass
class Region:
    volume_ml: float
    slice_index: int          # slice (0 = lowest) where the region is largest
    n_slices: int
    max_diameter_mm: float    # largest in-plane extent on that slice
    adc_mean: float
    dwi_ratio: float          # mean DWI of the region / tissue median
    centre_yx: tuple          # on the 448 px grid, on slice_index
    label: int = 0            # id in RuleResult.labels

    def as_dict(self) -> dict:
        return {'volume_ml': round(self.volume_ml, 2), 'slice_index': int(self.slice_index),
                'n_slices': int(self.n_slices), 'max_diameter_mm': round(self.max_diameter_mm, 1),
                'adc_mean': round(self.adc_mean), 'dwi_ratio': round(self.dwi_ratio, 2)}


@dataclass
class RuleResult:
    ok: bool
    reason: str = ''                       # why the rule did not run (ok=False)
    regions: list = field(default_factory=list)      # largest first
    n_slices: int = 0
    dz_mm: float = 0.0
    tissue_adc_median: float = 0.0
    mask_ml: float = 0.0
    labels: Optional[np.ndarray] = None    # (n, 448, 448) int16, 0 = nothing, else Region.label

    @property
    def positive(self) -> bool:
        return self.ok and bool(self.regions)

    @property
    def total_ml(self) -> float:
        return float(sum(r.volume_ml for r in self.regions))


def _otsu(a: np.ndarray) -> int:
    h = np.bincount(a.ravel().astype(np.int64), minlength=256).astype(np.float64)
    w = np.cumsum(h)
    m = np.cumsum(h * np.arange(256))
    tot, mt = w[-1], m[-1]
    wb, wf = w[:-1], tot - w[:-1]
    ok = (wb > 0) & (wf > 0)
    between = np.zeros(255)
    between[ok] = wb[ok] * wf[ok] * ((m[:-1][ok] / wb[ok]) - ((mt - m[:-1][ok]) / wf[ok])) ** 2
    return int(np.argmax(between))


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def brain_mask(dwi8: np.ndarray, rule: dict = RULE) -> np.ndarray:
    """Brain mask from the DWI itself: above the volume's Otsu threshold, holes filled per
    slice, largest 3-D component, eroded in plane."""
    from scipy import ndimage as ndi
    m = dwi8 > _otsu(dwi8)
    m = np.stack([ndi.binary_fill_holes(s) for s in m])
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    r = max(1, int(round(rule['ERODE_MM'] / PX_MM)))
    return np.stack([ndi.binary_erosion(s, structure=_disk(r)) for s in m])


def detect_arrays(dwi8: np.ndarray, adc8: np.ndarray, z_dwi: np.ndarray, z_adc: np.ndarray,
                  rule: dict = RULE, *, guards: bool = True) -> RuleResult:
    """Run the rule on the canonical arrays. guards=False reproduces the experiment exactly
    (it had only the alignment and reference checks); production keeps guards on."""
    from scipy import ndimage as ndi

    if dwi8 is None or adc8 is None:
        return RuleResult(False, 'no DWI / ADC pair')
    if dwi8.ndim != 3 or dwi8.shape[0] < MIN_SLICES or dwi8.shape != adc8.shape:
        return RuleResult(False, 'DWI and ADC are not the same stack')
    z_dwi = np.asarray(z_dwi, dtype=np.float64)
    z_adc = np.asarray(z_adc, dtype=np.float64)
    if z_dwi.shape != z_adc.shape or float(np.max(np.abs(z_dwi - z_adc))) > 1.5:
        return RuleResult(False, 'DWI and ADC slices are not at the same positions')
    if dwi8.shape[1:] != (GRID_PX, GRID_PX):
        return RuleResult(False, f'not on the {GRID_PX} px grid')
    n_sl = int(dwi8.shape[0])
    dz = float(np.median(np.abs(np.diff(z_dwi))))
    if guards and not (TESTED_DZ_MM[0] <= dz <= TESTED_DZ_MM[1]):
        return RuleResult(False, f'slice spacing {dz:.1f} mm is outside the tested range '
                                 f'({TESTED_DZ_MM[0]:.0f}-{TESTED_DZ_MM[1]:.0f} mm)', n_slices=n_sl, dz_mm=dz)

    dwi = dwi8.astype(np.float32)
    adc = adc8.astype(np.float32) * ADC_PER_LEVEL
    mask = brain_mask(dwi8, rule)
    vox_ml = PX_MM * PX_MM * dz / 1000.0
    mask_ml = float(mask.sum()) * vox_ml
    ref = mask & (adc >= rule['REF_ADC'][0]) & (adc <= rule['REF_ADC'][1])
    if int(ref.sum()) < MIN_REF_VOXELS:
        return RuleResult(False, 'no normal-tissue reference (ADC map empty or not in the expected units)',
                          n_slices=n_sl, dz_mm=dz, mask_ml=mask_ml)
    tissue_adc = float(np.median(adc[ref]))
    if guards:
        # the reference band 500..1100 always yields a median inside itself, so the units are
        # judged on ALL mask voxels with a non-zero ADC: tissue + CSF sit near 800-900
        nz = mask & (adc > 0)
        whole = float(np.median(adc[nz])) if nz.any() else 0.0
        if not (PLAUSIBLE_TISSUE_ADC[0] <= whole <= PLAUSIBLE_TISSUE_ADC[1] + 200.0):
            return RuleResult(False, f'ADC values are not in the expected units (brain median {whole:.0f}; '
                                     f'expected about 700-900 x 10^-6 mm2/s)',
                              n_slices=n_sl, dz_mm=dz, mask_ml=mask_ml, tissue_adc_median=tissue_adc)
        if float(ref.sum()) < 0.35 * float(mask.sum()):
            return RuleResult(False, 'less than a third of the brain has a normal ADC value: the map is not usable',
                              n_slices=n_sl, dz_mm=dz, mask_ml=mask_ml, tissue_adc_median=tissue_adc)
    med = float(np.median(dwi[ref]))
    sig = float(1.4826 * np.median(np.abs(dwi[ref] - med)))
    thr = max(med + rule['K_SIGMA'] * sig, rule['RATIO'] * med)

    low_adc = mask & (adc >= rule['ADC_MIN']) & (adc <= rule['ADC_MAX'])
    cand = np.zeros_like(mask)
    seed = np.zeros_like(mask)
    s_px = rule['LOCAL_SIGMA_MM'] / PX_MM
    area = mask.reshape(n_sl, -1).sum(1).astype(np.float64)
    for k in range(n_sl):
        r_k = ref[k]
        if int(r_k.sum()) >= rule['SLICE_REF_MIN_VOX']:
            m_k = float(np.median(dwi[k][r_k]))
            s_k = float(1.4826 * np.median(np.abs(dwi[k][r_k] - m_k)))
            t_k = max(m_k + rule['K_SIGMA'] * s_k, rule['RATIO'] * m_k)
        else:
            t_k = thr
        t_k = min(t_k, rule['CEIL'])
        if k < n_sl // 2 and area[k] < rule['LOW_AREA_FRAC'] * area.max():
            continue
        cand[k] = low_adc[k] & (dwi[k] >= t_k)
        if not cand[k].any():
            continue
        mk = mask[k].astype(np.float32)
        den = ndi.gaussian_filter(mk, s_px)
        loc = ndi.gaussian_filter(dwi[k] * mk, s_px) / np.maximum(den, 1e-3)
        seed[k] = cand[k] & (dwi[k] >= rule['LOCAL_RATIO'] * loc)
    cand = np.stack([ndi.binary_opening(s, structure=np.ones((3, 3), bool)) for s in cand])
    st = np.zeros((3, 3, 3), bool)
    st[1] = True
    st[0, 1, 1] = st[2, 1, 1] = True
    lab, n = ndi.label(cand, structure=st)

    regions: list[Region] = []
    labels = np.zeros(cand.shape, dtype=np.int16)
    if n:
        idx = np.arange(1, n + 1)
        sizes = ndi.sum(cand, lab, index=idx)
        seeds = ndi.sum(seed, lab, index=idx)
        for i, sz, sd in zip(idx, sizes, seeds):
            ml = float(sz) * vox_ml
            if ml < rule['MIN_ML'] or sd < rule['SEED_MIN_VOX']:
                continue
            w = lab == i
            per_slice = w.reshape(n_sl, -1).sum(1)
            k = int(np.argmax(per_slice))
            ys, xs = np.nonzero(w[k])
            diam = float(max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * PX_MM)
            regions.append(Region(volume_ml=ml, slice_index=k, n_slices=int((per_slice > 0).sum()),
                                  max_diameter_mm=diam, adc_mean=float(adc[w].mean()),
                                  dwi_ratio=float(dwi[w].mean()) / max(med, 1e-6),
                                  centre_yx=(float(ys.mean()), float(xs.mean())), label=int(i)))
    regions.sort(key=lambda r: -r.volume_ml)
    for new_id, r in enumerate(regions, start=1):
        labels[lab == r.label] = new_id
        r.label = new_id
    return RuleResult(True, '', regions=regions, n_slices=n_sl, dz_mm=dz, tissue_adc_median=tissue_adc,
                      mask_ml=mask_ml, labels=labels)


# ----------------------------------------------------------------------------
# What the viewer shows: the DWI slice itself, and the outline as a separate
# transparent layer of the same size (so it can be switched off).
# ----------------------------------------------------------------------------
_PNG_URI = 'data:image/png;base64,'
OUTLINE_RGBA = (255, 70, 70, 255)


def _png_uri(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return _PNG_URI + base64.b64encode(buf.getvalue()).decode()


def slice_image_uri(slice8: np.ndarray) -> str:
    """The DWI slice exactly as the rule saw it (uint8, 448 px), as a PNG data-URI."""
    from PIL import Image
    return _png_uri(Image.fromarray(np.asarray(slice8, dtype=np.uint8), mode='L'))


def outline_mask(region_mask: np.ndarray) -> np.ndarray:
    """2 px line around a region (bool, same shape)."""
    from scipy import ndimage as ndi
    m = np.asarray(region_mask, dtype=bool)
    if not m.any():
        return m
    return ndi.binary_dilation(m & ~ndi.binary_erosion(m, iterations=2))


def outline_image_uri(region_mask: np.ndarray) -> str:
    """Transparent RGBA PNG holding only the outline, same size as the slice."""
    from PIL import Image
    edge = outline_mask(region_mask)
    rgba = np.zeros(edge.shape + (4,), dtype=np.uint8)
    rgba[edge] = OUTLINE_RGBA
    return _png_uri(Image.fromarray(rgba, mode='RGBA'))


def display_layers(dwi8: np.ndarray, result: RuleResult) -> tuple[str, str]:
    """(slice image, outline layer) for the largest region: its slice, with the outline of
    every region present on that slice. ('', '') when there is nothing to show."""
    if not result.positive or result.labels is None:
        return '', ''
    k = result.regions[0].slice_index
    return slice_image_uri(dwi8[k]), outline_image_uri(result.labels[k] > 0)


def measurements(result: RuleResult, image_numbers: Optional[list] = None) -> dict:
    """JSON-safe numbers for the finding card, the report and the export."""
    if not result.positive:
        return {}
    top = result.regions[0]
    out = {
        'volume_ml': round(top.volume_ml, 2),
        'total_volume_ml': round(result.total_ml, 2),
        'n_regions': len(result.regions),
        'max_diameter_mm': round(top.max_diameter_mm, 1),
        'adc_mean': int(round(top.adc_mean)),
        'slice_index': int(top.slice_index) + 1,         # 1-based, counted from the lowest slice
        'slice_count': int(result.n_slices),
        'rule_version': RULE_VERSION,
    }
    if image_numbers and 0 <= top.slice_index < len(image_numbers) and image_numbers[top.slice_index]:
        out['image_number'] = int(image_numbers[top.slice_index])   # the scanner's own number of that DWI image
    return out
