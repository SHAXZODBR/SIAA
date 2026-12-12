"""src/pipeline/diffusion_series.py: picking, ordering, scaling and resampling the DWI + ADC pair of a
synthetic study (classic single-frame files written by tests/_diffusion_fixtures.py).

That the loader reproduces the experiment's arrays on REAL studies is checked with
`scripts/eval_dwi_rule.py raw --raw <clinic drive> --cache <experiment cache>`, not here.
"""
import numpy as np
import pytest

from src.inference import dwi_lesion as R
from src.pipeline import diffusion_series as D
from tests._diffusion_fixtures import DZ_MM, write_study


def test_pair_of_a_plain_study(tmp_path):
    files = write_study(tmp_path, n=20)
    pair = D.load_diffusion_pair(files)
    assert pair.ok, pair.reason
    assert pair.dwi.shape == pair.adc.shape == (20, D.GRID_PX, D.GRID_PX)
    assert pair.dwi.dtype == pair.adc.dtype == np.uint8
    assert pair.b_value == 1000.0 and pair.info['reference'] == 'FLAIR'
    # feet -> head, one slice every 6 mm, ADC on the same positions
    assert np.allclose(np.diff(pair.z_dwi), DZ_MM) and np.allclose(pair.z_dwi, pair.z_adc)
    # the b1000 image of each slice, by the scanner's own numbering (b0 is the odd one, b1000 the even one)
    assert pair.image_numbers == [2 * (k + 1) for k in range(20)]
    # ADC keeps physical units: level * 3000 / 255
    centre = pair.adc[10, 200:248, 200:248].astype(float) * R.ADC_PER_LEVEL
    assert centre.mean() == pytest.approx(800, abs=25)
    assert pair.info['adc_unit_factor'] == 1.0
    # DWI: the volume's 99.5th percentile is the ceiling, the tissue sits well below it
    assert pair.dwi.max() == 255 and 120 < np.median(pair.dwi[10, 200:248, 200:248]) < 200
    # outside the head: nothing
    assert pair.dwi[10, :20, :20].max() == 0 and pair.adc[10, :20, :20].max() == 0


def test_b0_images_are_never_taken_for_the_diffusion_stack(tmp_path):
    files = write_study(tmp_path, n=20, with_b1000=False)       # the series holds b0 only
    pair = D.load_diffusion_pair(files)
    assert not pair.ok and 'b about 1000' in pair.reason
    assert pair.dwi is None and pair.info['dwi_candidates'] == 0


def test_missing_series_give_a_reason_not_a_guess(tmp_path):
    a = D.load_diffusion_pair(write_study(tmp_path / 'a', with_dwi=False))
    assert not a.ok and 'diffusion series' in a.reason
    b = D.load_diffusion_pair(write_study(tmp_path / 'b', with_adc=False))
    assert not b.ok and 'ADC' in b.reason
    c = D.load_diffusion_pair([])
    assert not c.ok
    junk = tmp_path / 'junk.dcm'
    junk.write_bytes(b'not a dicom file')
    assert not D.load_diffusion_pair([junk]).ok


def test_slices_are_ordered_by_position_not_by_file_or_instance_number(tmp_path):
    up = D.load_diffusion_pair(write_study(tmp_path / 'up', lesion=True, seed=3))
    down = D.load_diffusion_pair(write_study(tmp_path / 'down', lesion=True, seed=3, reverse_files=True))
    assert up.ok and down.ok
    assert np.array_equal(up.dwi, down.dwi) and np.array_equal(up.adc, down.adc)
    assert np.allclose(up.z_dwi, down.z_dwi)
    assert up.image_numbers != down.image_numbers            # the scanner numbered them the other way round


def test_without_a_reference_series_the_pair_is_still_found(tmp_path):
    pair = D.load_diffusion_pair(write_study(tmp_path, with_flair=False))
    assert pair.ok and pair.info['reference'] == 'none'


def test_adc_stored_in_other_units_is_brought_to_physical_units(tmp_path):
    """10^-3 mm2/s through a rescale slope (stored 800, slope 0.001), and a map ten times too large."""
    a = D.load_diffusion_pair(write_study(tmp_path / 'a', adc_unit=0.001, adc_slope=0.001))
    assert a.ok and a.info['adc_unit_factor'] == 1000.0
    assert a.adc[10, 200:248, 200:248].mean() * R.ADC_PER_LEVEL == pytest.approx(800, abs=25)
    b = D.load_diffusion_pair(write_study(tmp_path / 'b', adc_unit=10.0))
    assert b.ok and b.info['adc_unit_factor'] == pytest.approx(0.1)
    assert b.adc[10, 200:248, 200:248].mean() * R.ADC_PER_LEVEL == pytest.approx(800, abs=25)


def test_a_body_station_or_a_sagittal_series_is_never_the_head_diffusion(tmp_path):
    from pydicom.uid import generate_uid
    from tests._diffusion_fixtures import _write
    files = write_study(tmp_path, with_dwi=False, with_adc=False)        # FLAIR only
    study, wide, sag = generate_uid(), generate_uid(), generate_uid()
    px = np.full((160, 160), 400, np.uint16)
    for k in range(20):
        # an abdominal DWI of the same visit: 400 mm field of view
        files.append(_write(tmp_path / f'body_{k}.dcm', study_uid=study, series_uid=wide, series_number=9,
                            desc='ep2d_diff_b50_800_tra', instance=k + 1, z_mm=k * 6.0, pixels=px,
                            b_value=1000.0, ps=2.5))
        # a sagittal diffusion series
        files.append(_write(tmp_path / f'sag_{k}.dcm', study_uid=study, series_uid=sag, series_number=10,
                            desc='ep2d_diff_sag', instance=k + 1, z_mm=k * 6.0, pixels=px, b_value=1000.0,
                            iop=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0]))
    pair = D.load_diffusion_pair(files)
    assert not pair.ok and pair.info['dwi_candidates'] == 0


def test_the_loader_and_the_rule_together_find_a_planted_region(tmp_path):
    pair = D.load_diffusion_pair(write_study(tmp_path, lesion=True))
    res = R.detect_arrays(pair.dwi, pair.adc, pair.z_dwi, pair.z_adc)
    assert res.ok and res.positive, res.reason
    top = res.regions[0]
    assert top.slice_index in (12, 13)
    # a disk of 6.5 native px (1.5 mm) on two 6 mm slices: about 3.6 ml, about 20 mm across
    assert top.volume_ml == pytest.approx(2 * np.pi * (6.5 * 1.5) ** 2 * DZ_MM / 1000.0, rel=0.25)
    assert top.max_diameter_mm == pytest.approx(13 * 1.5, abs=4.0)
    clean = D.load_diffusion_pair(write_study(tmp_path / 'clean', lesion=False))
    assert not R.detect_arrays(clean.dwi, clean.adc, clean.z_dwi, clean.z_adc).positive


def test_no_identifier_leaves_the_loader(tmp_path):
    pair = D.load_diffusion_pair(write_study(tmp_path, lesion=True))
    text = repr(pair.info) + pair.reason
    for secret in ('9000881', 'Synthetic', '20310105', str(tmp_path)):
        assert secret not in text
