#!/usr/bin/env python
"""Delivery rehearsal: what a clinic goes through, run against a packaged backend.

Do this after any change to accounts, licence, model encryption or packaging, with the backend
taken out of the installer GitHub built (a local build is not the same program):

    hdiutil attach -nobrowse -readonly -mountpoint /tmp/siaa_mnt "Sentinel Medical AI-<ver>-arm64.dmg"
    cp -R "/tmp/siaa_mnt/Sentinel Medical AI.app/Contents/Resources/backend" /tmp/siaa_backend
    hdiutil detach /tmp/siaa_mnt
    python packaging/rehearse_delivery.py --backend-dir /tmp/siaa_backend \
        --work /tmp/siaa_rehearsal --study <folder with one de-identified brain MR study>

The backend is started the way the desktop shell starts it (sign-in required, hospital build,
encryption at rest), on a fresh data folder and with a scratch HOME, so the developer licence of
this machine is not seen and nothing of the user's is touched. The delivery (licence + model for
this machine, and one for another machine that must be refused) is made with
packaging/provision_clinic.py and the real vendor key; its ledger rows go to a scratch file.

What is checked: the fingerprint is one value; the clinic flavour starts without a model and
unlicensed; the first-run administrator; accounts (add, letter case, forced password change,
roles, switch off and on, reset, wrong-password pause); recovery with --reset-admin-password while
the program is closed; the audit log and its chain; licence; model import, identity and
encryption on disk; one study analysed; restart; licence removed and put back; a model made for
another machine.

One PASS or FAIL line per check, exit code 1 on any FAIL. Never prints a password, a full
fingerprint, a licence or anything from the study. Delete the work folder afterwards: it holds a
licence and an encrypted model for this machine.

--exe may point at a wrapper that runs the server from source (same command line); then give an
EMPTY folder as --backend-dir/models, because the import writes into the models folder and
encryption at rest works on it: it must never be the repository's own models folder.
"""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO = str(Path(__file__).resolve().parent.parent)
PY = sys.executable

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--backend-dir", required=True, help="the installer's resources/backend folder, copied to a writable place")
_ap.add_argument("--exe", help="backend executable (default: <backend-dir>/sentinel-backend/sentinel-backend[.exe])")
_ap.add_argument("--work", required=True, help="new, empty scratch folder for data, deliveries and the log")
_ap.add_argument("--study", required=True, help="folder with one de-identified brain MR study")
_ap.add_argument("--port", type=int, default=8791)
_ap.add_argument("--version", help="expected version (default: desktop-app/package.json)")
_args = _ap.parse_args()

BACKEND_DIR = os.path.abspath(_args.backend_dir)
EXE = os.path.abspath(_args.exe) if _args.exe else os.path.join(
    BACKEND_DIR, "sentinel-backend", "sentinel-backend" + (".exe" if os.name == "nt" else ""))
WORK = os.path.abspath(_args.work)
STUDY_DIR = os.path.abspath(_args.study)
PORT = _args.port
VERSION = _args.version or json.loads(Path(REPO, "desktop-app", "package.json").read_text(encoding="utf-8"))["version"]
BASE = f"http://127.0.0.1:{PORT}"
DATA = os.path.join(WORK, "data")
HOME = os.path.join(WORK, "home")
DELIV = os.path.join(WORK, "deliveries")
LOG = os.path.join(WORK, "backend.log")
sys.path.insert(0, REPO)
from src.inference import validated_metrics as _vm          # noqa: E402 - light module, no torch
IDENTITY12 = str(_vm.IDENTITY)[:12]                         # the validated model this repository pins
RESULTS = []
PROC = None
banners_first = 0


def check(name, ok, note=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{note}]" if note else ""), flush=True)
    return bool(ok)


def backend_env():
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": HOME,
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "SENTINEL_REQUIRE_AUTH": "1",
        "SENTINEL_DATA_DIR": DATA,
        "SENTINEL_HOSPITAL_BUILD": "1",
        "SENTINEL_ENCRYPT_MODELS_AT_REST": "1",
    }
    # Always name the models folder: without it a source run would fall back to the repository's
    # own models folder, and at-rest encryption must never touch that.
    models = os.path.join(BACKEND_DIR, "models")
    if not os.path.isdir(models):
        models = os.path.join(WORK, "empty_models")
        os.makedirs(models, exist_ok=True)
    env["SENTINEL_MODELS_DIR"] = models
    return env


def port_open():
    s = socket.socket()
    s.settimeout(0.5)
    try:
        return s.connect_ex(("127.0.0.1", PORT)) == 0
    finally:
        s.close()


def leftovers():
    # Processes whose program IS the backend (the server itself or a helper it started), not the
    # ones that merely carry its path as an argument, such as this script.
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return [l for l in out.split("\n") if l.strip().partition(" ")[2].lstrip().startswith(EXE)]


def start(timeout=420):
    global PROC
    assert not port_open(), "port busy before start"
    logf = open(LOG, "ab")
    logf.write(f"\n===== start {datetime.datetime.now().isoformat()} =====\n".encode())
    logf.flush()
    PROC = subprocess.Popen([EXE, "--host", "127.0.0.1", "--port", str(PORT)], cwd=BACKEND_DIR,
                            env=backend_env(), stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if PROC.poll() is not None:
            raise RuntimeError(f"backend exited with code {PROC.returncode} during start")
        try:
            r = requests.get(BASE + "/health", timeout=3)
            if r.status_code == 200:
                return r.json(), round(time.time() - t0, 1)
        except requests.RequestException:
            pass
        time.sleep(1.5)
    raise RuntimeError("backend did not answer /health in time")


def stop():
    global PROC
    if PROC is None:
        return True
    PROC.send_signal(signal.SIGTERM)
    try:
        PROC.wait(timeout=40)
    except subprocess.TimeoutExpired:
        PROC.kill()
        PROC.wait(timeout=10)
    PROC = None
    t0 = time.time()
    while time.time() - t0 < 30 and (port_open() or leftovers()):
        time.sleep(1)
    return not port_open() and not leftovers()


def log_text():
    with open(LOG, "rb") as f:
        return f.read().decode("utf-8", "replace")


def login(username, password):
    return requests.post(BASE + "/auth/login", json={"username": username, "password": password}, timeout=30)


def auth(tok):
    return {"Authorization": f"Bearer {tok}"}


def fingerprint(home=None):
    env = dict(backend_env())
    if home:
        env["HOME"] = home
    out = subprocess.run([EXE, "--print-fingerprint"], capture_output=True, text=True, env=env, timeout=600).stdout
    return (out.strip().split("\n") or [""])[-1].strip()


def main():
    global banners_first
    for d in (DATA, HOME, DELIV):
        os.makedirs(d, exist_ok=True)

    # ── A. fingerprint ───────────────────────────────────────────────────────────────────
    fps = {fingerprint() for _ in range(5)}
    fp = next(iter(fps))
    check("fingerprint: one value over five starts, 64 hex", len(fps) == 1 and re.fullmatch(r"[0-9a-f]{64}", fp or "") is not None)
    check("fingerprint: same under the real home folder", fingerprint(os.environ["HOME"]) == fp)

    # ── B. clinic install without a licence: accounts ───────────────────────────────────
    health, secs = start()
    check("first start answers", True, f"{secs} s, status {health.get('status')}, version {health.get('version')}")
    check(f"version is {VERSION}", health.get("version") == VERSION)
    check("sign-in is required", health.get("auth_required") is True)
    check("no validated model inside (clinic flavour)", health.get("status") == "degraded"
          and not health["models"]["brain_triage"]["loaded"], str(health["models"]["brain_triage"].get("reason", ""))[:80])
    lic = requests.get(BASE + "/license/status", timeout=30).json()
    check("unlicensed (this Mac's own licence is not seen)", lic.get("valid") is False, str((lic.get("info") or {}).get("mode")))

    m = re.search(r"FIRST-RUN ADMIN ACCOUNT CREATED.*?password:\s*(\S+)", log_text(), re.S)
    # The banner goes to the console and to the log stream; both are captured here.
    banners_first = log_text().count("FIRST-RUN ADMIN ACCOUNT CREATED")
    check("first-run administrator banner printed", m is not None and banners_first >= 1, f"{banners_first} line(s)")
    first_pw = m.group(1)
    r = login("admin", first_pw)
    check("administrator signs in with the one-time password", r.status_code == 200 and r.json().get("must_change_password") is True,
          f"HTTP {r.status_code}")
    tok = r.json()["access_token"]
    refused = [requests.get(BASE + path, headers=auth(tok), timeout=30) for path in ("/studies", "/auth/users")]
    check("the one-time password opens nothing but its own replacement",
          [x.status_code for x in refused] == [403, 403]
          and refused[0].json().get("detail") == "password_change_required"
          and requests.get(BASE + "/auth/me", headers=auth(tok), timeout=30).status_code == 200,
          str([x.status_code for x in refused]))
    admin_pw = "Rehearsal-Admin-" + os.urandom(4).hex()
    r = requests.post(BASE + "/auth/change_password", headers=auth(tok),
                      json={"old_password": first_pw, "new_password": "short"}, timeout=30)
    check("a 5-character password is refused", r.status_code == 400, f"HTTP {r.status_code}")
    r = requests.post(BASE + "/auth/change_password", headers=auth(tok),
                      json={"old_password": first_pw, "new_password": first_pw}, timeout=30)
    check("the one-time password again as the new one is refused",
          r.status_code == 400 and r.json().get("detail") == "password_unchanged", f"HTTP {r.status_code}")
    r = requests.post(BASE + "/auth/change_password", headers=auth(tok),
                      json={"old_password": first_pw, "new_password": admin_pw}, timeout=30)
    one_time_tok, tok = tok, (r.json().get("access_token") if r.status_code == 200 else "")
    check("administrator chooses a new password and goes on with a new session",
          r.status_code == 200 and bool(tok)
          and requests.get(BASE + "/auth/me", headers=auth(tok), timeout=30).status_code == 200,
          f"HTTP {r.status_code}")
    check("the session opened with the one-time password has ended",
          requests.get(BASE + "/auth/me", headers=auth(one_time_tok), timeout=30).status_code == 401)

    doc_pw = "Temp-" + os.urandom(5).hex()
    r = requests.post(BASE + "/auth/register", headers=auth(tok), timeout=30,
                      json={"username": "rehearsal.doctor", "password": doc_pw, "fullName": "Rehearsal Doctor",
                            "role": "radiologist", "mustChangePassword": True})
    check("administrator adds a doctor account", r.status_code == 200, f"HTTP {r.status_code}")
    r = requests.post(BASE + "/auth/register", headers=auth(tok), timeout=30,
                      json={"username": "Rehearsal.Doctor", "password": doc_pw, "fullName": "Twin", "role": "radiologist"})
    check("same name in another letter case is refused", r.status_code == 409 and r.json().get("detail") == "username_taken",
          f"HTTP {r.status_code}")
    users = requests.get(BASE + "/auth/users", headers=auth(tok), timeout=30).json()
    users = users.get("users", users) if isinstance(users, dict) else users
    doc = next(u for u in users if u["username"] == "rehearsal.doctor")
    me = next(u for u in users if u["username"] == "admin")
    check("list shows both accounts and no password field",
          len(users) == 2 and not any("password_hash" in u or "password" in u for u in users))

    r = login("Rehearsal.Doctor", doc_pw)
    check("doctor signs in (capital letters accepted) and must change the password",
          r.status_code == 200 and r.json().get("must_change_password") is True, f"HTTP {r.status_code}")
    dtok = r.json()["access_token"]
    doc_pw2 = "Doctor-Own-" + os.urandom(4).hex()
    r = requests.post(BASE + "/auth/change_password", headers=auth(dtok),
                      json={"old_password": "not-the-password", "new_password": doc_pw2}, timeout=30)
    check("a wrong current password is refused with its reason",
          r.status_code == 400 and r.json().get("detail") == "wrong_password", f"HTTP {r.status_code}")
    r = requests.post(BASE + "/auth/change_password", headers=auth(dtok),
                      json={"old_password": doc_pw, "new_password": doc_pw2}, timeout=30)
    handed_over_tok, dtok = dtok, (r.json().get("access_token") if r.status_code == 200 else "")
    check("doctor chooses an own password", r.status_code == 200 and bool(dtok), f"HTTP {r.status_code}")
    check("a sign-in made with the handed-over password ends at that moment",
          requests.get(BASE + "/auth/me", headers=auth(handed_over_tok), timeout=30).status_code == 401
          and requests.get(BASE + "/auth/me", headers=auth(dtok), timeout=30).status_code == 200)
    check("doctor cannot open the account list",
          requests.get(BASE + "/auth/users", headers=auth(dtok), timeout=30).status_code == 403)

    r = requests.put(BASE + f"/auth/users/{me['id']}", headers=auth(tok), json={"active": False}, timeout=30)
    check("administrator cannot switch off the own account", r.status_code == 400 and r.json().get("detail") == "cannot_change_self")
    r = requests.put(BASE + f"/auth/users/{doc['id']}", headers=auth(tok), json={"active": False}, timeout=30)
    check("administrator switches the doctor off", r.status_code == 200, f"HTTP {r.status_code}")
    check("the doctor's open session ends at once",
          requests.get(BASE + "/auth/me", headers=auth(dtok), timeout=30).status_code == 401)
    r = login("rehearsal.doctor", doc_pw2)
    check("switched-off doctor is refused with the right reason", r.status_code == 403 and r.json().get("detail") == "account_disabled")
    r = requests.put(BASE + f"/auth/users/{doc['id']}", headers=auth(tok), json={"active": True}, timeout=30)
    check("administrator switches the doctor on again", r.status_code == 200 and login("rehearsal.doctor", doc_pw2).status_code == 200)

    dtok = login("rehearsal.doctor", doc_pw2).json()["access_token"]
    doc_pw3 = "Reset-" + os.urandom(5).hex()
    r = requests.post(BASE + f"/auth/users/{doc['id']}/reset_password", headers=auth(tok),
                      json={"new_password": doc_pw3}, timeout=30)
    check("administrator resets the doctor's password", r.status_code == 200, f"HTTP {r.status_code}")
    check("reset ends the doctor's session and the old password stops working",
          requests.get(BASE + "/auth/me", headers=auth(dtok), timeout=30).status_code == 401
          and login("rehearsal.doctor", doc_pw2).status_code == 401)
    r = login("rehearsal.doctor", doc_pw3)
    check("doctor signs in with the reset password and must change it",
          r.status_code == 200 and r.json().get("must_change_password") is True)

    codes = [login("nobody.here", "wrong-password-%d" % i).status_code for i in range(6)]
    check("five wrong passwords, then a pause", codes[:5] == [401] * 5 and codes[5] == 429, str(codes))

    check("server stops cleanly, nothing left behind", stop())

    # ── C. administrator recovery with the program closed ──────────────────────────────
    elsewhere = os.path.join(WORK, "another_account")
    out = subprocess.run([EXE, "--reset-admin-password"], capture_output=True, text=True, timeout=600,
                         env={**backend_env(), "SENTINEL_DATA_DIR": elsewhere})
    check("recovery in a folder without a database refuses and creates nothing",
          out.returncode == 2 and "NOTHING RECOVERED" in out.stdout and not os.path.exists(elsewhere),
          f"exit {out.returncode}")
    out = subprocess.run([EXE, "--reset-admin-password"], capture_output=True, text=True, env=backend_env(), timeout=600)
    mu = re.search(r"username:\s*(\S+)", out.stdout)
    mp = re.search(r"password:\s*(\S+)", out.stdout)
    check("recovery command works in the packaged program",
          out.returncode == 0 and "ADMINISTRATOR ACCESS RECOVERED" in out.stdout and mu and mp and mu.group(1) == "admin",
          f"exit {out.returncode}")
    check("recovery did not start a server", not port_open() and not leftovers())
    health, secs = start()
    check("old administrator password no longer works", login("admin", admin_pw).status_code == 401)
    r = login("admin", mp.group(1))
    check("one-time recovery password works and must be changed",
          r.status_code == 200 and r.json().get("must_change_password") is True, f"HTTP {r.status_code}")
    tok = r.json()["access_token"]
    admin_pw = "Rehearsal-Admin2-" + os.urandom(4).hex()
    r = requests.post(BASE + "/auth/change_password", headers=auth(tok),
                      json={"old_password": mp.group(1), "new_password": admin_pw}, timeout=30)
    tok = r.json().get("access_token") if r.status_code == 200 else ""
    check("administrator chooses a new password after recovery", r.status_code == 200 and bool(tok))
    audit = requests.get(BASE + "/audit/log", headers=auth(tok), params={"limit": 200}, timeout=30).json()
    rows = audit.get("entries") or audit.get("log") or audit.get("items") or (audit if isinstance(audit, list) else [])
    actions = {row.get("action") for row in rows}
    wanted = {"register", "user_update", "user_reset_password", "login_refused", "admin_recovery",
              "change_password_refused"}
    check("audit log holds every account action", wanted <= actions, ", ".join(sorted(wanted - actions)) or "all present")
    ver = requests.get(BASE + "/audit/verify", headers=auth(tok), timeout=60).json()
    check("audit chain verifies", ver.get("ok") is True, json.dumps(ver)[:90])

    # ── D. licence and model for this machine ──────────────────────────────────────────
    expires = (datetime.date.today() + datetime.timedelta(days=30)).isoformat()
    pr = subprocess.run([PY, "packaging/provision_clinic.py", "--fingerprint", fp, "--customer", "Rehearsal Clinic",
                         "--expires", expires, "--out", DELIV, "--ledger", os.path.join(WORK, "ledger.csv")], cwd=REPO, capture_output=True, text=True,
                        env={k: v for k, v in os.environ.items() if k != "GOOGLE_AI_KEY"})
    folders = [d for d in glob.glob(os.path.join(DELIV, "*")) if os.path.isdir(d)]
    check("delivery made for this machine", pr.returncode == 0 and len(folders) == 1, f"exit {pr.returncode}")
    if pr.returncode != 0:
        print(pr.stdout[-600:], pr.stderr[-600:])
    deliv = folders[0]
    lic_file = os.path.join(deliv, "license.dat")
    zips = glob.glob(os.path.join(deliv, "*.zip"))
    check("delivery holds one licence and one model file", os.path.isfile(lic_file) and len(zips) == 1,
          f"model file {os.path.getsize(zips[0]) // (1024 * 1024)} MB" if zips else "")

    check("server stops before the licence is put in", stop())
    shutil.copy(lic_file, os.path.join(DATA, "license.dat"))
    health, secs = start()
    lic = requests.get(BASE + "/license/status", timeout=30).json()
    check("licence accepted", lic.get("valid") is True, str((lic.get("info") or {}).get("customer", ""))[:40])
    check("still no model before the import", health.get("status") == "degraded")
    tok = login("admin", admin_pw).json()["access_token"]

    inbox = os.path.join(DATA, "model_inbox")
    os.makedirs(inbox, exist_ok=True)
    staged = os.path.join(inbox, os.path.basename(zips[0]))
    shutil.copy(zips[0], staged)
    t0 = time.time()
    r = requests.post(BASE + "/models/import", headers=auth(tok), json={"path": staged}, timeout=900)
    body = r.json()
    check("model imported", r.status_code == 200 and body.get("ok") is True,
          f"HTTP {r.status_code}, {round(time.time() - t0, 1)} s, identity {str(body.get('identity'))[:12]}, reason {body.get('reason')}")
    check("identity is the validated model", str(body.get("identity", ""))[:12] == IDENTITY12)
    health = requests.get(BASE + "/health", timeout=30).json()
    check("status ok after the import", health.get("status") == "ok" and health["models"]["brain_triage"].get("loaded") is True)
    triage = os.path.join(backend_env()["SENTINEL_MODELS_DIR"], "brain_triage_finetuned")
    on_disk = glob.glob(os.path.join(triage, "**", "*"), recursive=True)
    enc = [p for p in on_disk if p.endswith(".safetensors.enc")]
    plain = [p for p in on_disk if p.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt"))]
    check("model lies encrypted on disk, no plain copy", len(enc) >= 1 and not plain, f"{len(enc)} encrypted, {len(plain)} plain")

    files = sorted(glob.glob(os.path.join(STUDY_DIR, "**", "*"), recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    handles = [("files", (os.path.basename(f), open(f, "rb"), "application/dicom")) for f in files]
    t0 = time.time()
    r = requests.post(BASE + "/analyze/study", headers=auth(tok), params={"language": "en"}, files=handles, timeout=900)
    for _, (_, h, _) in handles:
        h.close()
    res = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    findings = res.get("findings") or []
    statuses = sorted({str(f.get("validation_status") or f.get("status")) for f in findings})
    check("de-identified demo study analysed", r.status_code == 200 and len(findings) >= 1,
          f"HTTP {r.status_code}, {len(files)} files, {round(time.time() - t0, 1)} s, {len(findings)} finding(s), statuses {statuses}")
    check("result carries the validated model's identity",
          IDENTITY12 in json.dumps(res.get("model_identity", "")))
    check("the study is never called normal", res.get("normal") is False)
    studies = requests.get(BASE + "/studies", headers=auth(tok), timeout=60)
    check("study is in the worklist", studies.status_code == 200 and len(studies.json()) >= 1)

    study_id = str(res.get("study_id") or (studies.json()[0].get("id") if studies.status_code == 200 and studies.json() else ""))
    me = requests.get(BASE + "/auth/me", headers=auth(tok), timeout=30).json()
    r = requests.post(BASE + "/report/sign", headers=auth(tok), timeout=60,
                      json={"study_id": study_id, "report_text": "Rehearsal report. Synthetic text.", "language": "en"})
    check("administrator signs a report", r.status_code == 200, f"HTTP {r.status_code}")
    r = requests.put(BASE + f"/auth/users/{me.get('id')}", headers=auth(tok), json={"fullName": "Renamed Later"}, timeout=30)
    detail = requests.get(BASE + f"/study/{study_id}", headers=auth(tok), timeout=60)
    signer = ((detail.json().get("reports") or [{}])[0].get("signer") or {}) if detail.status_code == 200 else {}
    check("the signed report keeps the name it was signed with after the account is renamed",
          r.status_code == 200 and signer.get("full_name") == me.get("full_name") and bool(me.get("full_name")),
          f"rename HTTP {r.status_code}, detail HTTP {detail.status_code}")

    check("server stops", stop())
    health, secs = start()
    check("after a restart the model is still loaded", health.get("status") == "ok", f"{secs} s")

    check("server stops", stop())
    os.replace(os.path.join(DATA, "license.dat"), os.path.join(WORK, "license.parked"))
    health, secs = start()
    reason = str(health["models"]["brain_triage"].get("reason", ""))
    check("licence removed: the model stays locked", health.get("status") == "degraded" and not health["models"]["brain_triage"]["loaded"], reason[:90])
    check("the reason names the licence", "licen" in reason.lower())
    check("encrypted model file untouched", all(os.path.isfile(p) for p in enc))
    check("server stops", stop())
    os.replace(os.path.join(WORK, "license.parked"), os.path.join(DATA, "license.dat"))
    health, secs = start()
    check("licence back: the model works again", health.get("status") == "ok")
    tok = login("admin", admin_pw).json()["access_token"]

    # a delivery made for another machine must be refused
    other_fp = ("0f" * 32)
    other = os.path.join(WORK, "deliveries_other")
    pr = subprocess.run([PY, "packaging/provision_clinic.py", "--fingerprint", other_fp, "--customer", "Rehearsal Other PC",
                         "--expires", expires, "--out", other, "--ledger", os.path.join(WORK, "ledger.csv")], cwd=REPO, capture_output=True, text=True,
                        env={k: v for k, v in os.environ.items() if k != "GOOGLE_AI_KEY"})
    oz = glob.glob(os.path.join(other, "*", "*.zip"))
    if pr.returncode == 0 and oz:
        staged2 = os.path.join(inbox, "other_" + os.path.basename(oz[0]))
        shutil.copy(oz[0], staged2)
        r = requests.post(BASE + "/models/import", headers=auth(tok), json={"path": staged2}, timeout=900)
        check("model made for another machine is refused", r.status_code == 400 and r.json().get("reason") == "bundle_not_for_this_machine",
              f"HTTP {r.status_code}, {r.json().get('reason')}")
        health = requests.get(BASE + "/health", timeout=30).json()
        check("the installed model is unharmed by the refused import", health.get("status") == "ok")
    else:
        check("second delivery (other machine) made", False, f"exit {pr.returncode}")

    check("final stop, nothing left behind", stop())
    banners_all = log_text().count("FIRST-RUN ADMIN ACCOUNT CREATED")
    n_starts = log_text().count("===== start ")
    check("no second first-run banner over all starts", banners_all == banners_first, f"{n_starts} starts")


try:
    main()
except Exception as e:                                  # noqa: BLE001
    check("rehearsal ran to the end", False, f"{type(e).__name__}: {str(e)[:300]}")
finally:
    try:
        stop()
    except Exception:
        pass
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + (": FAILED " + "; ".join(bad) if bad else ""))
    sys.exit(1 if bad else 0)
