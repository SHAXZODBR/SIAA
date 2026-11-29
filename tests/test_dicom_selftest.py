"""The compressed-pixel-data self-test (src/utils/dicom_selftest.py) and where it is reported.

A hospital archive often sends compressed images. This guards three things: every embedded
sample really decodes to the known pixels here, a missing decoder is reported instead of
raised, and both installer smoke tests refuse a build whose /health says a family failed.
"""
import base64
import io
from pathlib import Path

import numpy as np
import pydicom
import pytest

from src.utils import dicom_selftest as st

REPO = Path(__file__).resolve().parents[1]

FAMILIES = {
    "RLE Lossless": "1.2.840.10008.1.2.5",
    "JPEG Lossless SV1": "1.2.840.10008.1.2.4.70",
    "JPEG-LS Lossless": "1.2.840.10008.1.2.4.80",
    "JPEG 2000 Lossless": "1.2.840.10008.1.2.4.90",
}


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(st, "_cached", None)


def test_the_four_common_families_are_covered():
    assert {name: uid for name, (uid, _) in st.SAMPLES.items()} == FAMILIES


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_each_sample_is_stored_compressed_and_decodes_to_the_known_pixels(name):
    uid, blob = st.SAMPLES[name]
    ds = pydicom.dcmread(io.BytesIO(base64.b64decode(blob)))
    assert str(ds.file_meta.TransferSyntaxUID) == uid
    assert ds.file_meta.TransferSyntaxUID.is_compressed
    pixels = st.decode_sample(name)
    assert pixels.shape == (st.ROWS, st.COLS)
    assert np.array_equal(pixels, st.expected_pixels())


def test_the_expected_pixels_are_not_a_flat_image():
    # a decoder that returns zeros, or a constant, must not pass
    px = st.expected_pixels()
    assert px.min() == 7 and px.max() > 4000 and len(np.unique(px)) == 256


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_samples_are_synthetic_and_carry_no_patient_data(name):
    ds = pydicom.dcmread(io.BytesIO(base64.b64decode(st.SAMPLES[name][1])), stop_before_pixels=True)
    assert str(ds.PatientName) == "SELFTEST" and ds.PatientID == "SELFTEST"
    for keyword in ("PatientBirthDate", "PatientSex", "PatientAge", "InstitutionName", "ReferringPhysicianName",
                    "StudyDate", "AccessionNumber", "StationName", "DeviceSerialNumber", "OperatorsName"):
        assert keyword not in ds, keyword
    for keyword in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"):
        assert str(ds[keyword].value).startswith("2.25."), keyword


def test_run_reports_every_family_ok_here():
    result = st.run()
    assert result == {"ok": True, "syntaxes": {name: "ok" for name in FAMILIES}}


def test_a_missing_decoder_is_reported_not_raised(monkeypatch):
    real = st.decode_sample

    def broken(name):
        if name == "JPEG 2000 Lossless":
            raise RuntimeError("no decoder plug-in is available")
        return real(name)

    monkeypatch.setattr(st, "decode_sample", broken)
    result = st.run()
    assert result["ok"] is False
    assert result["syntaxes"]["JPEG 2000 Lossless"] == "failed: RuntimeError"
    assert [n for n, v in result["syntaxes"].items() if v == "ok"] == [n for n in FAMILIES if n != "JPEG 2000 Lossless"]


def test_wrong_pixels_count_as_a_failure(monkeypatch):
    monkeypatch.setattr(st, "decode_sample", lambda name: np.zeros((st.ROWS, st.COLS), dtype=np.uint16))
    result = st.run()
    assert result["ok"] is False
    assert set(result["syntaxes"].values()) == {"failed: wrong pixels"}


def test_the_result_is_cached_until_forced(monkeypatch):
    calls = []
    real = st.decode_sample

    def counting(name):
        calls.append(name)
        return real(name)

    monkeypatch.setattr(st, "decode_sample", counting)
    st.run()
    st.run()
    assert len(calls) == len(FAMILIES)
    st.run(force=True)
    assert len(calls) == 2 * len(FAMILIES)


def test_the_caller_cannot_change_the_cached_result():
    first = st.run()
    first["syntaxes"]["RLE Lossless"] = "tampered"
    first["ok"] = False
    assert st.run() == {"ok": True, "syntaxes": {name: "ok" for name in FAMILIES}}


def test_health_reports_the_decoders(monkeypatch):
    from src.inference import server

    monkeypatch.setattr(server, "_probe_llm", lambda: {"backend": "template", "reachable": False})
    health = server.health_check()
    assert health["dicom_decoders"] == {"ok": True, "syntaxes": {name: "ok" for name in FAMILIES}}


def test_health_still_answers_when_the_selftest_itself_breaks(monkeypatch):
    from src.inference import server

    def boom(force=False):
        raise ImportError("module missing from the frozen build")

    monkeypatch.setattr(st, "run", boom)
    assert server._dicom_decoders() == {"ok": False, "syntaxes": {}, "error": "ImportError"}


@pytest.mark.parametrize("script", ["packaging/smoke_backend.sh", "packaging/smoke_backend.ps1"])
def test_both_installer_smoke_tests_refuse_a_build_that_cannot_decode(script):
    text = (REPO / script).read_text(encoding="utf-8")
    assert "dicom_decoders" in text
    assert "cannot decode compressed DICOM pixel data" in text


def test_the_frozen_build_collects_every_decoder_package():
    spec = (REPO / "packaging/sentinel_backend.spec").read_text(encoding="utf-8")
    for pkg in ("pydicom", "pylibjpeg", "pylibjpeg_libjpeg", "pylibjpeg_openjpeg", "pylibjpeg_rle", "gdcm"):
        assert f"'{pkg}'" in spec, pkg
    assert "collect_submodules('src')" in spec       # brings src.utils.dicom_selftest into the bundle
