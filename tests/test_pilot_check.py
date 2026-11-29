"""Pilot check: the radiologist's one-click reading, its numbers and its export.

Runs without real data: studies and AI results are written straight into the scratch
database (synthetic ids 9000000+, dates in 2031), then the endpoints are exercised through
the shared TestClient. The export is checked field by field for patient identifiers.
"""

import csv
import io
import json
import os
import uuid

import pytest

from src.inference import pilot_log

PATIENT_NAME = "SYNTHETIC^PILOT"
PATIENT_ID = "9000123"
BIRTH_DATE = "19800215"
ACCESSION = "ACC9000123"
STUDY_UID = "2.25.900000000000000000000000000000000123"
FINGERPRINT = "aaaabbbbcccc"


def _make_study(db, *, flagged=True, age="045Y", analysed=True, validated=True,
                fingerprint=FINGERPRINT, requires_review=False) -> str:
    """A persisted brain MR study with one triage finding, the way /analyze/study stores it."""
    study_id = str(uuid.uuid4())
    db.create_study(
        patient_id=PATIENT_ID, modality="MR", body_part="BRAIN", study_date="20310105",
        study_id=study_id, study_instance_uid=STUDY_UID, accession_number=ACCESSION,
        patient_name=PATIENT_NAME, patient_age=age, patient_birth_date=BIRTH_DATE,
        requires_review=requires_review,
    )
    if analysed:
        status = "validated" if validated else "pending"
        finding = ({"class_name": "abnormal", "confidence": 0.81, "positive": True}
                   if flagged else {"class_name": "normal", "confidence": 0.70, "positive": False})
        finding.update(status=status, detector="brain_triage")
        db.save_ai_result(
            study_id=study_id, findings_json=json.dumps([finding]), inference_time_ms=500,
            model_version="test", is_normal=False, overall_impression="",
            model_identity_json=json.dumps([{"key": "brain_triage", "status": status,
                                             "sha256_12": fingerprint}]),
            overall_json=json.dumps({"abnormal_flagged": flagged, "flags": []}),
            threshold=0.5,
        )
    return study_id


@pytest.fixture()
def db(client):
    from src.inference.auth_routes import db as _db
    return _db


@pytest.fixture(scope="module")
def admin(client) -> dict:
    """Bearer header of the suite's own administrator (password pinned in conftest.py)."""
    r = client.post("/auth/login", json={"username": "admin",
                                         "password": os.environ["SENTINEL_ADMIN_PASSWORD"]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


# ───────────────────────────── pure helpers ─────────────────────────────

@pytest.mark.parametrize("age,band", [
    ("039Y", "under 40"), ("040Y", "40-59"), ("059Y", "40-59"), ("060Y", "60+"),
    ("018M", "under 40"), ("003W", "under 40"), ("45", "40-59"), (" 71y ", "60+"),
])
def test_age_band_from_dicom_age(age, band):
    assert pilot_log.age_band(age) == band


def test_age_band_from_birth_and_study_date():
    assert pilot_log.age_band(None, "19910106", "20310105") == "under 40"     # 39, birthday tomorrow
    assert pilot_log.age_band(None, "19910105", "20310105") == "40-59"        # 40 today
    assert pilot_log.age_band("", "1970-03-01", 20310105) == "60+"            # ISO date + SQLite integer
    assert pilot_log.age_band(None, None, None) is None
    assert pilot_log.age_band("unknown", "garbage", "20310105") is None
    assert pilot_log.age_band("999Y") is None


def test_decision_is_reading_compared_with_flag():
    assert pilot_log.decision("abnormal", True) == "agree"
    assert pilot_log.decision("normal", False) == "agree"
    assert pilot_log.decision("abnormal", False) == "disagree"      # missed
    assert pilot_log.decision("normal", True) == "disagree"         # false flag
    assert pilot_log.decision("na", True) == "na"
    assert pilot_log.decision("normal", None) == "na"               # nothing validated ran


def test_clean_check_keeps_fields_consistent():
    assert pilot_log.clean_check("normal", "tumor", True) == {
        "reading": "normal", "finding_class": None, "priority_finding": False}
    assert pilot_log.clean_check("na", "stroke", True) == {
        "reading": "na", "finding_class": None, "priority_finding": None}
    assert pilot_log.clean_check("abnormal", "stroke", True) == {
        "reading": "abnormal", "finding_class": "stroke", "priority_finding": True}
    assert pilot_log.clean_check("abnormal") == {
        "reading": "abnormal", "finding_class": None, "priority_finding": None}
    for bad in (("maybe", None, None), ("abnormal", "cancer", None), ("abnormal", "tumor", 1)):
        with pytest.raises(ValueError):
            pilot_log.clean_check(*bad)


def test_wilson_interval_matches_reference_values():
    lo, hi = pilot_log.wilson(47, 140)          # the 518-patient check: specificity 0.34 (0.26 to 0.42)
    assert (round(lo, 2), round(hi, 2)) == (0.26, 0.42)
    lo, hi = pilot_log.wilson(345, 378)         # sensitivity 0.91 (0.88 to 0.94)
    assert (round(lo, 2), round(hi, 2)) == (0.88, 0.94)
    assert pilot_log.wilson(0, 0) is None
    assert pilot_log.wilson(0, 10)[0] == 0.0
    assert pilot_log.wilson(10, 10)[1] == 1.0


def test_ai_snapshot_reads_only_the_validated_detector():
    study = {"rejected": False, "requires_review": False}
    flagged = {"findings": [{"class_name": "abnormal", "confidence": 0.81, "positive": True,
                             "status": "validated"}],
               "model_identity": [{"status": "validated", "sha256_12": FINGERPRINT}]}
    assert pilot_log.ai_snapshot(study, flagged) == {
        "ai_flag": True, "ai_score": 0.81, "model_fingerprint": FINGERPRINT}
    quiet = {"findings": [{"class_name": "normal", "confidence": 0.7, "positive": False,
                           "status": "validated"}], "model_identity": []}
    snap = pilot_log.ai_snapshot(study, quiet)
    assert snap["ai_flag"] is False and snap["ai_score"] == pytest.approx(0.3)
    pending_only = {"findings": [{"class_name": "glioma", "confidence": 0.9, "positive": True,
                                  "status": "pending"}], "model_identity": []}
    assert pilot_log.ai_snapshot(study, pending_only)["ai_flag"] is None
    assert pilot_log.ai_snapshot({"requires_review": True}, flagged)["ai_flag"] is None
    assert pilot_log.ai_snapshot(study, None)["ai_flag"] is None


def _row(reading, flag, band="under 40", priority=None, fp=FINGERPRINT, at="2031-01-05T10:00:00"):
    return {"reading": reading, "ai_flag": flag, "age_band": band, "priority_finding": priority,
            "model_fingerprint": fp, "updated_at": at}


def test_summary_numbers():
    rows = (
        [_row("abnormal", 1, "60+", priority=1)] * 6 + [_row("abnormal", 1, "40-59", priority=0)] * 2
        + [_row("abnormal", 0, "under 40", priority=1)] * 2          # two missed
        + [_row("normal", 0, "under 40", priority=0)] * 3
        + [_row("normal", 1, "40-59", priority=0)] * 5 + [_row("normal", 1, "under 40", priority=0)] * 2
        + [_row("na", 1)] + [_row("normal", None)]                   # kept, not scored
        + [_row("abnormal", 1, fp="oldoldoldold", at="2030-12-01T10:00:00")]   # another model version
    )
    s = pilot_log.summarize(rows)
    assert s["model_fingerprint"] == FINGERPRINT
    assert s["checked"] == 23 and s["scored"] == 20 and s["other_versions"] == 1
    assert s["readings"] == {"normal": 11, "abnormal": 11, "na": 1}
    assert (s["scored_abnormal"], s["scored_normal"]) == (10, 10)
    assert s["sensitivity"]["k"] == 8 and s["sensitivity"]["value"] == 0.8
    assert s["specificity"]["k"] == 3 and s["specificity"]["value"] == 0.3
    assert s["sensitivity"]["ci"][0] < 0.8 < s["sensitivity"]["ci"][1]
    assert s["flag_rate"] == {"k": 15, "n": 20, "value": 0.75}
    assert s["ppv"] == {"k": 8, "n": 15, "value": round(8 / 15, 4)}
    assert s["npv"] == {"k": 3, "n": 5, "value": 0.6}
    bands = {b["band"]: b for b in s["by_age_band"]}
    assert bands["under 40"]["sensitivity"] == {"k": 0, "n": 2, "value": 0.0}
    assert bands["under 40"]["specificity"] == {"k": 3, "n": 5, "value": 0.6}
    assert bands["40-59"]["specificity"] == {"k": 0, "n": 5, "value": 0.0}
    assert bands["60+"]["sensitivity"] == {"k": 6, "n": 6, "value": 1.0}
    # the plain rule "flag everyone aged 40 or more" on the same studies
    assert s["age_rule_40_or_more"]["sensitivity"] == {"k": 8, "n": 10, "value": 0.8}
    assert s["age_rule_40_or_more"]["specificity"] == {"k": 5, "n": 10, "value": 0.5}
    assert s["priority_flagged"] == {"k": 6, "n": 8, "value": 0.75}
    assert s["other_flagged"] == {"k": 9, "n": 12, "value": 0.75}
    t = s["targets"]
    assert t["enough_studies"] is False and t["sensitivity_met"] is False and t["specificity_met"] is False


def test_summary_of_an_empty_log_has_no_rates():
    s = pilot_log.summarize([])
    assert s["checked"] == 0 and s["model_fingerprint"] is None
    assert s["sensitivity"] == {"k": 0, "n": 0, "value": None, "ci": None}
    assert s["targets"]["sensitivity_met"] is None and s["targets"]["enough_studies"] is False


def test_summary_can_be_pinned_to_the_loaded_model():
    rows = [_row("abnormal", 1, fp="oldoldoldold"), _row("normal", 0)]
    assert pilot_log.summarize(rows, "oldoldoldold")["scored"] == 1
    assert pilot_log.summarize(rows, "oldoldoldold")["sensitivity"]["n"] == 1


def test_minutes_to_sign_rejects_impossible_spans():
    assert pilot_log.minutes_to_sign("2031-01-05T10:00:00", "2031-01-05T10:12:20") == 12
    assert pilot_log.minutes_to_sign("2031-01-05T10:00:00", "2031-01-05T09:00:00") is None
    assert pilot_log.minutes_to_sign("2031-01-05T10:00:00", "2031-01-07T10:00:00") is None
    assert pilot_log.minutes_to_sign(None, "2031-01-05T10:00:00") is None


# ───────────────────────────── endpoints ─────────────────────────────

def test_put_then_get_roundtrip(client, db):
    sid = _make_study(db, flagged=True, age="052Y")
    assert client.get(f"/study/{sid}/pilot_check").json() == {"pilot_check": None}
    r = client.put(f"/study/{sid}/pilot_check",
                   json={"reading": "abnormal", "finding_class": "stroke", "priority_finding": True})
    assert r.status_code == 200, r.text
    pc = r.json()["pilot_check"]
    assert pc["reading"] == "abnormal" and pc["finding_class"] == "stroke"
    assert pc["priority_finding"] is True and pc["decision"] == "agree"
    assert pc["ai_flag"] is True and pc["ai_score"] == 0.81
    assert pc["model_fingerprint"] == FINGERPRINT and pc["age_band"] == "40-59"
    assert client.get(f"/study/{sid}/pilot_check").json()["pilot_check"] == pc
    assert client.get(f"/study/{sid}").json()["pilot_check"] == pc


def test_second_save_replaces_the_first_and_keeps_created_at(client, db):
    sid = _make_study(db, flagged=True)
    first = client.put(f"/study/{sid}/pilot_check", json={"reading": "abnormal"}).json()["pilot_check"]
    second = client.put(f"/study/{sid}/pilot_check", json={"reading": "normal"}).json()["pilot_check"]
    assert second["reading"] == "normal" and second["decision"] == "disagree"
    assert second["finding_class"] is None and second["priority_finding"] is False
    assert second["created_at"] == first["created_at"]
    assert sum(1 for r in db.list_pilot_checks() if r["study_id"] == sid) == 1


def test_bad_input_and_unknown_study(client, db):
    sid = _make_study(db)
    assert client.put(f"/study/{sid}/pilot_check", json={"reading": "maybe"}).status_code == 400
    assert client.put(f"/study/{sid}/pilot_check",
                      json={"reading": "abnormal", "finding_class": "cancer"}).status_code == 400
    assert client.put(f"/study/{sid}/pilot_check",
                      json={"reading": "abnormal", "priority_finding": "yes"}).status_code == 422
    assert client.put("/study/no-such-study/pilot_check", json={"reading": "normal"}).status_code == 404
    assert client.get("/study/no-such-study/pilot_check").status_code == 404


def test_study_without_a_validated_result_is_kept_but_not_scored(client, db):
    review = _make_study(db, analysed=False, requires_review=True)
    pending = _make_study(db, validated=False)
    for sid in (review, pending):
        pc = client.put(f"/study/{sid}/pilot_check", json={"reading": "abnormal"}).json()["pilot_check"]
        assert pc["ai_flag"] is None and pc["decision"] == "na"


def test_every_save_is_audit_logged_without_patient_fields(client, db):
    sid = _make_study(db, flagged=False)
    client.put(f"/study/{sid}/pilot_check", json={"reading": "abnormal", "finding_class": "tumor",
                                                  "priority_finding": True})
    rows = [r for r in db.get_audit_log(limit=50) if r["action"] == "pilot_check" and r["entity_id"] == sid]
    assert len(rows) == 1
    details = rows[0]["details"]
    assert "reading=abnormal" in details and "decision=disagree" in details
    for secret in (PATIENT_NAME, PATIENT_ID, BIRTH_DATE, ACCESSION, STUDY_UID):
        assert secret not in details


def test_summary_endpoint_counts_what_was_saved(client, db):
    fp = "ffff" + uuid.uuid4().hex[:8]                     # a model version of this test's own
    for flagged, reading in ((True, "abnormal"), (True, "normal"), (False, "normal")):
        sid = _make_study(db, flagged=flagged, fingerprint=fp)
        assert client.put(f"/study/{sid}/pilot_check", json={"reading": reading}).status_code == 200
    mine = [r for r in db.list_pilot_checks() if r["model_fingerprint"] == fp]
    s = pilot_log.summarize(mine, fp)
    assert s["scored"] == 3 and s["sensitivity"]["k"] == 1 and s["specificity"] == {
        "k": 1, "n": 2, "value": 0.5, "ci": s["specificity"]["ci"]}
    body = client.get("/pilot/summary").json()
    assert body["checked"] >= 3 and set(body) >= {"sensitivity", "specificity", "by_age_band", "targets"}


def test_export_is_for_administrators_only(client):
    assert client.get("/pilot/export.csv").status_code in (401, 403)


def test_export_has_the_documented_columns_and_no_patient_identifier(client, db, admin):
    sid = _make_study(db, flagged=True, age="067Y")
    client.put(f"/study/{sid}/pilot_check",
               json={"reading": "abnormal", "finding_class": "atrophy", "priority_finding": False})
    db.create_signed_report(study_id=sid, signer_id="tester", report_text="synthetic report text",
                            language="en", ai_draft_text="synthetic draft")
    r = client.get("/pilot/export.csv", headers=admin)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert "sentinel-pilot-log-" in r.headers["content-disposition"]
    text = r.content.decode("utf-8-sig")
    table = list(csv.reader(io.StringIO(text)))
    assert tuple(table[0]) == pilot_log.CSV_COLUMNS
    line = dict(zip(table[0], next(row for row in table[1:] if row[0] == sid)))
    assert line["ai_triage_flag"] == "yes" and line["reading"] == "abnormal"
    assert line["triage_decision"] == "agree" and line["report_finding_class"] == "atrophy"
    assert line["age_band"] == "60+" and line["priority_finding"] == "no"
    assert line["draft_used"] == "yes" and line["modality"] == "MR"
    assert line["model_fingerprint"] == FINGERPRINT and line["ai_score"] == "0.8100"
    assert len(line["date"]) == 10
    # nothing that identifies a patient, in any column of any row
    for secret in (PATIENT_NAME, "SYNTHETIC", PATIENT_ID, BIRTH_DATE, ACCESSION, STUDY_UID,
                   "synthetic report text"):
        assert secret not in text
    for forbidden in ("patient", "name", "birth", "accession", "uid"):
        assert not any(forbidden in col for col in table[0])


def test_export_is_audit_logged(client, db, admin):
    assert client.get("/pilot/export.csv", headers=admin).status_code == 200
    assert any(r["action"] == "export_pilot_log" for r in db.get_audit_log(limit=20))


def test_normal_reading_exports_as_normal_class(client, db):
    sid = _make_study(db, flagged=True, age="030Y")
    client.put(f"/study/{sid}/pilot_check", json={"reading": "normal"})
    row = next(r for r in db.list_pilot_checks() if r["study_id"] == sid)
    line = dict(zip(pilot_log.CSV_COLUMNS, pilot_log.csv_row(row)))
    assert line["report_finding_class"] == "normal" and line["triage_decision"] == "disagree"
    assert line["priority_finding"] == "no" and line["draft_used"] == "no" and line["time_to_read_min"] == ""


def test_pilot_table_is_created_on_an_old_database(tmp_path):
    """A database made before this release gains the table when it is opened."""
    import sqlite3
    from src.utils.database import SentinelDB

    path = tmp_path / "old.db"
    old = SentinelDB(str(path))
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE pilot_checks")
    assert SentinelDB(str(path)).list_pilot_checks() == []
    with pytest.raises(sqlite3.IntegrityError):
        old.save_pilot_check("no-such-study", reading="normal")
