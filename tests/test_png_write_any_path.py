"""Images the server writes must land on disk whatever the folder is called.

On Windows the data folder lives under C:\\Users\\<name>, and a Windows user
name in Cyrillic is to be expected in the clinics this product is installed in.
cv2.imwrite / cv2.imread take the path in the system code page there and fail
silently on such a folder, so server-side code writes through write_png.
"""
import re
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.preprocessor import save_preprocessed, write_png

REPO = Path(__file__).resolve().parent.parent


def test_png_is_written_in_a_folder_with_cyrillic_letters(tmp_path):
    folder = tmp_path / "Рентген қабулхона" / "данные"      # қ: outside even the Russian code page 1251
    folder.mkdir(parents=True)
    img = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)

    target = folder / "снимок.png"
    assert write_png(target, img) is True
    back = cv2.imdecode(np.frombuffer(target.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert back.shape == (64, 64) and (back == img).all()

    out = save_preprocessed(img.astype(np.float32) / 255.0, folder / "new" / "study.png")
    assert out.is_file() and out.stat().st_size > 0


def test_server_code_does_not_use_the_opencv_file_calls():
    """src/inference, src/utils and the preprocessing the server imports: no cv2.imwrite / cv2.imread.
    (src/pipeline/dataset.py and src/training are training code, never run on a clinic PC.)"""
    pattern = re.compile(r"^[^#\n]*\bcv2\.(imwrite|imread)\(", re.M)
    checked = [*(REPO / "src" / "inference").rglob("*.py"), *(REPO / "src" / "utils").rglob("*.py"),
               REPO / "src" / "pipeline" / "preprocessor.py", REPO / "run_server.py"]
    assert len(checked) > 20
    offenders = [str(p.relative_to(REPO)) for p in checked if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def _write_chest_film(path: Path) -> Path:
    """One synthetic single-frame radiograph (no person, random pixels)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    sop = "1.2.840.10008.5.1.4.1.1.1"                      # Computed Radiography Image Storage
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = sop
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = fm
    ds.SOPClassUID = sop
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "CR"
    ds.BodyPartExamined = "CHEST"
    ds.PatientID = "SYNTHETIC-0001"
    ds.StudyDate = "20310105"
    ds.Rows = ds.Columns = 96
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.random.default_rng(7).integers(50, 3000, (96, 96)).astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)
    return path


def test_the_collector_writes_its_thumbnail_in_a_folder_with_cyrillic_letters(tmp_path):
    """The single-film analysis keeps a de-identified thumbnail on the clinic PC. The line that names
    the picture and the picture itself must both exist: before, a failed write went unnoticed and
    left a line that pointed at nothing."""
    import json

    from src.inference.data_collector import TrainingDataCollector

    base = tmp_path / "Рентген қабулхона" / "training_corpus"
    film = _write_chest_film(tmp_path / "film.dcm")
    collector = TrainingDataCollector(base_dir=str(base))
    anon_id = collector.record_analysis(
        study_id="study-1", dicom_path=str(film),
        findings=[{"class_name": "No Finding", "confidence": 0.9, "location": None}],
        modality="CR", body_part="CHEST")
    assert anon_id, "the analysis was not recorded"
    entry = json.loads((base / "labels.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    picture = base / entry["image_path"]
    assert picture.is_file() and picture.stat().st_size > 100, picture
    assert "SYNTHETIC-0001" not in (base / "labels.jsonl").read_text(encoding="utf-8")
    back = cv2.imdecode(np.frombuffer(picture.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert back is not None and back.shape == (512, 512)
