"""The restricted-diffusion rule (src/inference/dwi_lesion.py) on synthetic arrays.

The rule's real-world numbers (14 of 16 recent infarcts, 9.5 % false alarms on 541 studies) come
from the experiment and are re-measured with scripts/eval_dwi_rule.py, never here: these tests
only pin the BEHAVIOUR on phantoms, and the frozen numbers of the rule itself.
"""
import base64
import io

import numpy as np
import pytest
from PIL import Image

from src.inference import dwi_lesion as R
from tests._diffusion_fixtures import (
    DZ_MM, GRID, LESION_ADC_LEVEL, N_SLICES, TISSUE_ADC_LEVEL, phantom, plant,
)

VOX_ML = R.PX_MM * R.PX_MM * DZ_MM / 1000.0


def run(dwi, adc, z, **kw):
    return R.detect_arrays(dwi, adc, z, z, **kw)


# ---------------------------------------------------------------- the frozen rule

def test_the_rule_is_the_one_the_evidence_was_measured_with():
    """Any change of a number changes this fingerprint. Do not edit the expected value to make the
    test pass: a changed rule needs a new RULE_VERSION and a new measurement on studies it has
    never seen (scripts/eval_dwi_rule.py), and the figures in the module header, the registry
    card and the documents must then change with it."""
    assert R.RULE_VERSION == 'dwi-rule-v3'
    assert R.rule_fingerprint()[:12] == '35bbe34a3ed4'
    assert R.RULE['ADC_MAX'] == 620.0 and R.RULE['MIN_ML'] == 0.10
    assert len(R.rule_fingerprint()) == 64


def test_fingerprint_follows_the_numbers(monkeypatch):
    before = R.rule_fingerprint()
    monkeypatch.setitem(R.RULE, 'ADC_MAX', 650.0)
    assert R.rule_fingerprint() != before


# ---------------------------------------------------------------- what it finds

def test_a_healthy_phantom_has_no_region():
    res = run(*phantom())
    assert res.ok and not res.positive and res.regions == [] and res.total_ml == 0
    assert 700 < res.tissue_adc_median < 900 and res.n_slices == N_SLICES and res.dz_mm == DZ_MM


def test_a_bright_region_with_low_adc_is_found_placed_and_measured():
    dwi, adc, z = phantom()
    plant(dwi, adc, (13, 14), cy=200, cx=260, r=18)
    res = run(dwi, adc, z)
    assert res.positive and len(res.regions) == 1
    top = res.regions[0]
    expected_ml = 2 * np.pi * 18 ** 2 * VOX_ML
    assert top.volume_ml == pytest.approx(expected_ml, rel=0.10)
    assert top.slice_index in (13, 14) and top.n_slices == 2
    assert top.max_diameter_mm == pytest.approx(2 * 18 * R.PX_MM, abs=1.5)
    assert abs(top.centre_yx[0] - 200) < 2 and abs(top.centre_yx[1] - 260) < 2
    assert top.adc_mean == pytest.approx(LESION_ADC_LEVEL * R.ADC_PER_LEVEL, abs=15)
    # the label volume marks exactly this region
    assert res.labels is not None and set(np.unique(res.labels)) == {0, 1}
    assert int((res.labels == 1).sum()) * VOX_ML == pytest.approx(top.volume_ml, rel=1e-6)


def test_regions_are_listed_largest_first():
    dwi, adc, z = phantom()
    plant(dwi, adc, (12,), cy=180, cx=200, r=10)
    plant(dwi, adc, (15, 16), cy=250, cx=270, r=16)
    res = run(dwi, adc, z)
    assert [r.label for r in res.regions] == [1, 2]
    assert res.regions[0].volume_ml > res.regions[1].volume_ml
    assert res.total_ml == pytest.approx(sum(r.volume_ml for r in res.regions))


# ---------------------------------------------------------------- what it must leave alone

def test_bright_on_dwi_with_normal_adc_is_not_restricted_diffusion():
    """T2 shine-through, and every old infarct: bright or not, the ADC is not low."""
    dwi, adc, z = phantom()
    plant(dwi, adc, (13, 14), cy=200, cx=260, r=18, adc_level=None)
    assert not run(dwi, adc, z).positive


def test_low_adc_without_a_bright_dwi_is_not_flagged():
    dwi, adc, z = phantom()
    plant(dwi, adc, (13, 14), cy=200, cx=260, r=18, dwi_level=125)
    assert not run(dwi, adc, z).positive


def test_a_uniformly_bright_slice_is_not_a_lesion():
    """The cerebellum on the lowest slices: bright all over (coil), ADC near the threshold.
    The first version of the rule flagged one study in five because of it."""
    dwi, adc, z = phantom()
    from tests._diffusion_fixtures import brain_ellipse
    for k in (3, 4, 5):
        m = brain_ellipse(k)
        dwi[k][m] = 200
        adc[k][m] = 50                 # 588: below 620
    assert not run(dwi, adc, z).positive


def test_a_region_under_the_size_limit_is_not_reported():
    dwi, adc, z = phantom()
    plant(dwi, adc, (13,), cy=200, cx=260, r=3)          # about 0.05 ml
    assert not run(dwi, adc, z).positive


def test_slices_at_the_skull_base_are_skipped():
    dwi, adc, z = phantom()
    plant(dwi, adc, (0, 1), cy=224, cx=224, r=12)         # lowest slices: the mask is under 40 % of the largest
    assert not run(dwi, adc, z).positive
    dwi, adc, z = phantom()
    plant(dwi, adc, (13, 14), cy=224, cx=224, r=12)       # the same region higher up is found
    assert run(dwi, adc, z).positive


def test_a_lesion_at_the_storage_ceiling_is_still_found():
    """Tissue spread wide and near the uint8 ceiling: median + 3 sigma would exceed 255, which no
    voxel can reach. A 2 ml brainstem lesion was cut to 0.45 ml before the threshold was capped."""
    dwi, adc, z = phantom(tissue_dwi=200)
    rng = np.random.default_rng(1)
    brain = dwi > 0
    dwi[brain] = np.clip(rng.uniform(150, 250, int(brain.sum())), 0, 255).astype(np.uint8)
    plant(dwi, adc, (13, 14), cy=200, cx=260, r=10, dwi_level=255)
    res = run(dwi, adc, z)
    assert res.positive
    assert res.regions[0].volume_ml == pytest.approx(2 * np.pi * 10 ** 2 * VOX_ML, rel=0.25)


# ---------------------------------------------------------------- when it declines to run

def test_an_adc_map_in_other_units_is_refused():
    dwi, adc, z = phantom(tissue_adc=7)                   # 82: not 10^-6 mm2/s
    res = run(dwi, adc, z)
    assert not res.ok and 'expected units' in res.reason and not res.positive


def test_slice_spacing_outside_the_tested_range_is_refused_in_production_only():
    dwi, adc, _ = phantom()
    z = (np.arange(N_SLICES) * 1.0).astype(np.float32)
    res = R.detect_arrays(dwi, adc, z, z)
    assert not res.ok and 'slice spacing' in res.reason
    assert R.detect_arrays(dwi, adc, z, z, guards=False).ok          # the experiment had no such guard


def test_dwi_and_adc_must_be_the_same_stack():
    dwi, adc, z = phantom()
    assert 'same positions' in R.detect_arrays(dwi, adc, z, z + 3.0).reason
    assert 'same stack' in R.detect_arrays(dwi, adc[:-1], z, z[:-1]).reason
    assert 'same stack' in R.detect_arrays(dwi[:5], adc[:5], z[:5], z[:5]).reason
    assert 'no DWI' in R.detect_arrays(None, None, z, z).reason
    small = np.zeros((N_SLICES, 64, 64), np.uint8)
    assert 'grid' in R.detect_arrays(small, small, z, z).reason


def test_an_empty_adc_map_is_refused():
    dwi, adc, z = phantom()
    res = run(dwi, np.zeros_like(adc), z)
    assert not res.ok and 'reference' in res.reason


# ---------------------------------------------------------------- what the viewer and the report get

def _png(uri):
    assert uri.startswith('data:image/png;base64,')
    return Image.open(io.BytesIO(base64.b64decode(uri.split(',', 1)[1])))


def test_display_layers_are_the_slice_and_an_outline_of_the_same_size():
    dwi, adc, z = phantom()
    plant(dwi, adc, (13, 14), cy=200, cx=260, r=18)
    res = run(dwi, adc, z)
    image_uri, outline_uri = R.display_layers(dwi, res)
    image, outline = _png(image_uri), _png(outline_uri)
    assert image.mode == 'L' and outline.mode == 'RGBA' and image.size == outline.size == (GRID, GRID)
    assert np.array_equal(np.asarray(image), dwi[res.regions[0].slice_index])      # the slice as the rule saw it
    a = np.asarray(outline)
    drawn = a[..., 3] > 0
    assert 50 < int(drawn.sum()) < 1000                                          # a line, not a filled blob
    ys, xs = np.nonzero(drawn)
    assert abs(ys.mean() - 200) < 3 and abs(xs.mean() - 260) < 3                 # around the region
    assert not drawn[200, 260]                                                   # its inside stays visible
    assert tuple(a[drawn][0]) == R.OUTLINE_RGBA


def test_nothing_to_show_without_a_region():
    dwi, adc, z = phantom()
    assert R.display_layers(dwi, run(dwi, adc, z)) == ('', '')
    assert R.measurements(run(dwi, adc, z)) == {}


def test_measurements_are_json_safe_numbers():
    import json
    dwi, adc, z = phantom()
    plant(dwi, adc, (12,), cy=180, cx=200, r=10)
    plant(dwi, adc, (15, 16), cy=250, cx=270, r=16)
    res = run(dwi, adc, z)
    numbers = list(range(101, 101 + N_SLICES))
    m = R.measurements(res, numbers)
    json.dumps(m)
    assert m['n_regions'] == 2 and m['total_volume_ml'] > m['volume_ml'] > 0
    assert m['slice_count'] == N_SLICES and m['slice_index'] == res.regions[0].slice_index + 1
    assert m['image_number'] == numbers[res.regions[0].slice_index]
    assert m['rule_version'] == R.RULE_VERSION and 300 < m['adc_mean'] < 620
    assert 'image_number' not in R.measurements(res)          # unknown → absent, never a guess
    assert 'image_number' not in R.measurements(res, [0] * N_SLICES)


def test_tissue_adc_constant_matches_the_storage_window():
    assert TISSUE_ADC_LEVEL * R.ADC_PER_LEVEL == pytest.approx(800)
