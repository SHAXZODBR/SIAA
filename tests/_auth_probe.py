"""Auth-ON probe — run in a SUBPROCESS by tests/test_auth.py.

Auth flags (SENTINEL_DEV_INSECURE / SENTINEL_REQUIRE_AUTH) are read when
src.utils.auth is imported, so the strict default posture cannot be tested
in the same interpreter as the dev-insecure suite. This script boots the app
under TestClient with whatever env the caller prepared and prints one JSON
line prefixed with __RESULT__.
"""

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> None:
    from fastapi.testclient import TestClient
    from src.inference.server import app

    # Unset must mean "no study": Path("") is the current folder, and a virtual environment
    # inside it carries pydicom's own sample files.
    raw_dir = os.environ.get("SENTINEL_TEST_STUDY_DIR", "").strip()
    study_dir = Path(raw_dir) if raw_dir else None
    parts = [("files", (p.name, p.read_bytes(), "application/dicom"))
             for p in (sorted(study_dir.rglob("*.dcm")) if study_dir and study_dir.is_dir() else [])]
    dummy = [("files", ("a.dcm", b"\x00" * 16, "application/dicom"))]
    out: dict = {}
    with TestClient(app) as c:
        h = c.get("/health")
        out["health"] = {"status": h.status_code, "auth_required": h.json().get("auth_required")}
        out["docs"] = c.get("/docs").status_code
        out["openapi"] = c.get("/openapi.json").status_code

        r = c.post("/analyze/study", files=dummy)
        out["analyze_no_token"] = {"status": r.status_code, "detail": r.json().get("detail")}
        out["studies_no_token"] = c.get("/studies").status_code
        out["study_no_token"] = c.get("/study/x").status_code
        out["sign_no_token"] = c.post("/report/sign", json={"study_id": "x", "report_text": "t"}).status_code
        out["correction_no_token"] = c.post("/report/save_correction", json={
            "study_id": "x", "original_report": "a", "corrected_report": "b"}).status_code
        out["pacs_status_no_token"] = c.get("/pacs/status").status_code
        out["pilot_no_token"] = [
            c.get("/study/x/pilot_check").status_code,
            c.put("/study/x/pilot_check", json={"reading": "normal"}).status_code,
            c.get("/pilot/summary").status_code,
            c.get("/pilot/export.csv").status_code,
        ]
        out["report_pdf_no_token"] = c.post(
            "/report/x/pdf", files=[("pdf", ("r.pdf", b"%PDF-1.4\n", "application/pdf"))]).status_code

        out["login_wrong"] = c.post("/auth/login", json={"username": "admin", "password": "wrong-pw"}).status_code
        out["login_unknown_user"] = c.post("/auth/login", json={"username": "nobody", "password": "x"}).status_code
        r = c.post("/auth/login", json={"username": "admin",
                                        "password": os.environ["SENTINEL_ADMIN_PASSWORD"]})
        body = r.json() if r.status_code == 200 else {}
        out["login"] = {
            "status": r.status_code,
            "keys": sorted(body.keys()),
            "token_type": body.get("token_type"),
            "user_keys": sorted((body.get("user") or {}).keys()),
            "role": (body.get("user") or {}).get("role"),
            "must_change_password": body.get("must_change_password"),
        }
        token = body.get("access_token", "")
        # A session opened with a temporary password may do one thing: replace that password.
        # The server enforces it for every client, not only the desktop app's change form.
        temporary = {"Authorization": f"Bearer {token}"}
        env_pw = os.environ["SENTINEL_ADMIN_PASSWORD"]
        refused = c.get("/studies", headers=temporary)
        again = c.post("/auth/change_password", headers=temporary,
                       json={"old_password": env_pw, "new_password": env_pw})
        out["temporary_session"] = {
            "me": c.get("/auth/me", headers=temporary).status_code,
            "studies": [refused.status_code, refused.json().get("detail")],
            "users": c.get("/auth/users", headers=temporary).status_code,
            "same_password_again": [again.status_code, again.json().get("detail")],
        }
        r = c.post("/auth/change_password", headers=temporary,
                   json={"old_password": env_pw, "new_password": "Probe-Admin-Pass-12"})
        changed = r.json() if r.status_code == 200 else {}
        out["own_password"] = {
            "status": r.status_code,
            "new_token": bool(changed.get("access_token")),
            "old_token_after": c.get("/auth/me", headers=temporary).status_code,
        }
        bearer = {"Authorization": f"Bearer {changed.get('access_token', '')}"}
        out["me_bearer"] = c.get("/auth/me", headers=bearer).status_code
        out["studies_bearer"] = c.get("/studies", headers=bearer).status_code
        out["bogus_token"] = c.get("/studies", headers={"Authorization": "Bearer not.a.jwt"}).status_code
        out["pilot_bearer"] = [c.get("/pilot/summary", headers=bearer).status_code,
                               c.get("/pilot/export.csv", headers=bearer).status_code]
        out["basic_scheme"] = c.get("/studies", headers={"Authorization": "Basic abc"}).status_code

        # Accounts (v1.2.0): a switched-off account's token is refused on clinical routes as well,
        # and a changed role takes effect at the next sign-in. Invented name and password.
        doctor_login = {"username": "probe.doctor", "password": "Probe-Pass-11"}
        reg = c.post("/auth/register", headers=bearer, json={
            **doctor_login, "fullName": "Probe Doctor", "role": "radiologist", "mustChangePassword": True})
        uid = reg.json().get("userId", "") if reg.status_code == 200 else ""
        r = c.post("/auth/login", json=doctor_login)
        first = r.json() if r.status_code == 200 else {}
        handed_over = {"Authorization": f"Bearer {first.get('access_token', '')}"}
        studies_handed_over = c.get("/studies", headers=handed_over).status_code
        own = c.post("/auth/change_password", headers=handed_over,
                     json={"old_password": doctor_login["password"], "new_password": "Probe-Pass-33"})
        doctor_login["password"] = "Probe-Pass-33"
        doctor = {"Authorization": f"Bearer {(own.json() if own.status_code == 200 else {}).get('access_token', '')}"}
        ua = {
            "register": reg.status_code,
            "login": r.status_code,
            "must_change_password": first.get("must_change_password"),
            "studies_with_the_handed_over_password": studies_handed_over,
            "own_password": own.status_code,
            # whoever saw the hand-over slip and signed in first is out once the owner has chosen
            "handed_over_session_after": c.get("/auth/me", headers=handed_over).status_code,
            "studies_before": c.get("/studies", headers=doctor).status_code,
            "users_as_doctor": c.get("/auth/users", headers=doctor).status_code,
        }
        ua["switch_off"] = c.put(f"/auth/users/{uid}", headers=bearer, json={"active": False}).status_code
        ua["after_switch_off"] = [c.get("/studies", headers=doctor).status_code,
                                  c.get("/auth/me", headers=doctor).status_code]
        r = c.post("/auth/login", json=doctor_login)
        ua["login_switched_off"] = [r.status_code, r.json().get("detail")]
        ua["back_on_as_technician"] = c.put(
            f"/auth/users/{uid}", headers=bearer, json={"active": True, "role": "technician"}).status_code
        r = c.post("/auth/login", json=doctor_login)
        technician = {"Authorization": f"Bearer {(r.json() if r.status_code == 200 else {}).get('access_token', '')}"}
        ua["as_technician"] = [c.get("/auth/me", headers=technician).status_code,
                               c.get("/studies", headers=technician).status_code]
        ua["no_token"] = [
            c.get("/auth/users").status_code,
            c.post("/auth/register", json={**doctor_login, "username": "probe.other", "fullName": "X"}).status_code,
            c.put(f"/auth/users/{uid}", json={"active": False}).status_code,
            c.post(f"/auth/users/{uid}/reset_password", json={"new_password": "Probe-Pass-22"}).status_code,
        ]
        out["user_admin"] = ua
        if parts:
            r = c.post("/analyze/study", files=parts, headers=bearer)
            out["analyze_bearer"] = {"status": r.status_code,
                                     "findings": len(r.json().get("findings", [])) if r.status_code == 200 else None,
                                     "persisted": r.json().get("persisted") if r.status_code == 200 else None}
        else:
            out["analyze_bearer"] = None
    print("__RESULT__" + json.dumps(out))


if __name__ == "__main__":
    main()
