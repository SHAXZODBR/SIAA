"""Synthetic diffusion data for the restricted-diffusion tests. Nothing here comes from a patient.

Two levels:
  * canonical arrays (what src/inference/dwi_lesion.py takes): `phantom()` builds an elliptical
    "brain" on the 448 px grid with chosen DWI / ADC levels, `disk()` plants a region;
  * a synthetic STUDY on disk (what src/pipeline/diffusion_series.py reads): `write_study()` writes
    classic single-frame MR files: FLAIR, a trace DWI series holding b0 and b1000, and the ADC map.

Identifiers are synthetic (patient id 9000xxx, dates in 2031).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

GRID = 448
N_SLICES = 24
DZ_MM = 6.0
TISSUE_DWI = 120
TISSUE_ADC_LEVEL = 68          # * 3000 / 255 = 800 x 10^-6 mm2/s
LESION_DWI = 230
LESION_ADC_LEVEL = 40          # 470: restricted


def slice_scale(k: int, n: int = N_SLICES) -> float:
    """In-plane size of the brain on slice k: small at both ends (skull base, vertex), full in the middle."""
    return 0.55 + 0.45 * float(np.sin(np.pi * (k + 0.5) / n))


def brain_ellipse(k: int, n: int = N_SLICES, grid: int = GRID, ry: float = 150.0, rx: float = 120.0) -> np.ndarray:
    yy, xx = np.mgrid[0:grid, 0:grid]
    s = slice_scale(k, n)
    c = grid / 2.0
    return ((yy - c) / (ry * s * grid / GRID)) ** 2 + ((xx - c) / (rx * s * grid / GRID)) ** 2 <= 1.0


def disk(cy: float, cx: float, r: float, grid: int = GRID) -> np.ndarray:
    yy, xx = np.mgrid[0:grid, 0:grid]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def phantom(n: int = N_SLICES, *, tissue_dwi: int = TISSUE_DWI, tissue_adc: int = TISSUE_ADC_LEVEL,
            dz: float = DZ_MM, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dwi8, adc8, z): a brain with a little noise, background 0."""
    rng = np.random.default_rng(seed)
    dwi = np.zeros((n, GRID, GRID), np.float32)
    adc = np.zeros((n, GRID, GRID), np.float32)
    for k in range(n):
        m = brain_ellipse(k, n)
        dwi[k][m] = tissue_dwi + rng.normal(0, 5, int(m.sum()))
        adc[k][m] = tissue_adc + rng.normal(0, 2, int(m.sum()))
    z = (np.arange(n) * dz).astype(np.float32)
    return np.clip(dwi, 0, 255).astype(np.uint8), np.clip(adc, 0, 255).astype(np.uint8), z


def plant(dwi: np.ndarray, adc: np.ndarray, slices, cy: float, cx: float, r: float, *,
          dwi_level: int = LESION_DWI, adc_level: Optional[int] = LESION_ADC_LEVEL) -> None:
    """A round region on the given slices (in place). adc_level=None leaves the ADC as it is."""
    m = disk(cy, cx, r)
    for k in slices:
        dwi[k][m] = dwi_level
        if adc_level is not None:
            adc[k][m] = adc_level


# ----------------------------------------------------------------------------
# A synthetic study on disk
# ----------------------------------------------------------------------------
AXIAL = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
NATIVE = 160
NATIVE_PS = 1.5                 # 160 px * 1.5 mm = 240 mm field of view


def _write(path: Path, *, study_uid: str, series_uid: str, series_number: int, desc: str, instance: int,
           z_mm: float, pixels: np.ndarray, b_value: Optional[float] = None, iop=AXIAL, ps: float = NATIVE_PS,
           frame_uid: str = '1.2.826.0.1.3680043.8.498.9000', slope: Optional[float] = None,
           modality: str = 'MR') -> Path:
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = MRImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = fm
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.BodyPartExamined = 'BRAIN'
    ds.PatientID = '9000881'
    ds.PatientName = 'Synthetic^Diffusion'
    ds.StudyDate = '20310105'
    ds.StudyInstanceUID = study_uid
    ds.StudyDescription = 'MR brain synthetic 2031'
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = series_number
    ds.SeriesDescription = desc
    ds.FrameOfReferenceUID = frame_uid
    ds.ImageType = ['ORIGINAL', 'PRIMARY', 'M', 'ND']
    ds.ImageOrientationPatient = [float(v) for v in iop]
    ds.ImagePositionPatient = [-120.0, -120.0, float(z_mm)]
    ds.PixelSpacing = [ps, ps]
    ds.SliceThickness = 5.0
    ds.InstanceNumber = instance
    if b_value is not None:
        ds.add_new((0x0018, 0x9087), 'FD', float(b_value))
    ds.Rows, ds.Columns = int(pixels.shape[0]), int(pixels.shape[1])
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = 'MONOCHROME2'
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    if slope is not None:
        ds.RescaleSlope = slope
        ds.RescaleIntercept = 0
    ds.PixelData = np.asarray(pixels, dtype=np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)
    return path


def write_study(root: Path, *, n: int = 20, lesion: bool = False, with_flair: bool = True, with_dwi: bool = True,
                with_b1000: bool = True, with_adc: bool = True, adc_unit: float = 1.0, adc_slope: Optional[float] = None,
                reverse_files: bool = False, seed: int = 0) -> list[Path]:
    """Classic single-frame files of one synthetic brain study. Returns every file written.

    DWI tissue is 400 with a brighter outer rim (so the volume's 99.5th percentile sits well above the
    tissue, as in a real DWI); the optional lesion is 2x tissue on DWI and 450 x 10^-6 on ADC, a disk of
    13 native px (about 20 mm) on slices 12 and 13. adc_unit multiplies the stored ADC values (0.001 →
    a map stored in 10^-3 mm2/s). reverse_files writes the stack head → feet with rising instance numbers.
    """
    root.mkdir(parents=True, exist_ok=True)
    study_uid = generate_uid()
    uids = {name: generate_uid() for name in ('flair', 'dwi', 'adc')}
    out: list[Path] = []
    order = list(range(n))
    if reverse_files:
        order = order[::-1]
    instance = {'flair': 0, 'dwi': 0, 'adc': 0}
    for k in order:
        rng = np.random.default_rng((seed, k))      # the noise of a slice does not depend on the writing order
        z = k * DZ_MM
        m = brain_ellipse(k, n, grid=NATIVE, ry=58.0 * GRID / NATIVE, rx=48.0 * GRID / NATIVE)
        inner = brain_ellipse(k, n, grid=NATIVE, ry=52.0 * GRID / NATIVE, rx=42.0 * GRID / NATIVE)
        if with_flair:
            img = np.zeros((NATIVE, NATIVE), np.float32)
            img[m] = 300 + rng.normal(0, 10, int(m.sum()))
            instance['flair'] += 1
            out.append(_write(root / f'flair_{k:03d}.dcm', study_uid=study_uid, series_uid=uids['flair'],
                              series_number=3, desc='t2_tirm_tra_dark-fluid FLAIR', instance=instance['flair'],
                              z_mm=z, pixels=np.clip(img, 0, 4000)))
        les = disk(70, 95, 6.5, grid=NATIVE) if (lesion and k in (12, 13)) else None
        if with_dwi:
            b0 = np.zeros((NATIVE, NATIVE), np.float32)
            b0[m] = 900 + rng.normal(0, 20, int(m.sum()))
            b1000 = np.zeros((NATIVE, NATIVE), np.float32)
            b1000[m] = 640 + rng.normal(0, 12, int(m.sum()))            # brighter rim
            b1000[inner] = 400 + rng.normal(0, 12, int(inner.sum()))
            if les is not None:
                b1000[les] = 800
            for b, img in ((0.0, b0), (1000.0, b1000)):
                if b == 1000.0 and not with_b1000:
                    continue
                instance['dwi'] += 1
                out.append(_write(root / f'dwi_b{int(b)}_{k:03d}.dcm', study_uid=study_uid, series_uid=uids['dwi'],
                                  series_number=5, desc='ep2d_diff_3scan_trace_p2_TRACEW', instance=instance['dwi'],
                                  z_mm=z, pixels=np.clip(img, 0, 4000), b_value=b))
        if with_adc:
            adc = np.zeros((NATIVE, NATIVE), np.float32)
            adc[m] = 800 + rng.normal(0, 20, int(m.sum()))
            if les is not None:
                adc[les] = 450
            stored = adc * adc_unit / (adc_slope or 1.0)
            instance['adc'] += 1
            out.append(_write(root / f'adc_{k:03d}.dcm', study_uid=study_uid, series_uid=uids['adc'],
                              series_number=6, desc='ep2d_diff_3scan_trace_p2_ADC', instance=instance['adc'],
                              z_mm=z, pixels=np.clip(np.round(stored), 0, 65535), slope=adc_slope))
    return out
