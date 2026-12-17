"""Accounts (v1.2.0): an administrator adds an account, changes a role,
switches an account off or on and replaces a forgotten password — and none of
it can leave the installation without an administrator.

Two layers:
  * AuthManager on its own throw-away database (rules, sessions, audit, the
    migration of a v1.1.0 database, local recovery);
  * the /auth routes under the shared TestClient (reason codes, role checks,
    the pause after repeated wrong passwords).

The strict (auth-required) posture is checked in tests/test_auth.py through
tests/_auth_probe.py; this suite runs dev-insecure like the rest.
All names and passwords here are invented for the tests.
"""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from src.utils import auth as auth_mod
from src.utils.auth import AuthManager, UserAdminError, verify_token
from src.utils.database import SentinelDB

REPO = Path(__file__).resolve().parents[1]
PW = "Clinic-Pass-11"
PW2 = "Other-Pass-22"


# ─── AuthManager on its own database ─────────────────────────────────────────

@pytest.fixture()
def mgr(tmp_path) -> AuthManager:
    return AuthManager(SentinelDB(str(tmp_path / "accounts.db")))


def _add(mgr: AuthManager, username: str, role: str = "radiologist", **kw) -> str:
    uid = mgr.register_user(username, PW, f"Dr. {username.title()}", role, **kw)
    assert uid, f"could not create {username}"
    return uid


def _payload(mgr: AuthManager, username: str, password: str = PW) -> dict:
    res = mgr.login(username, password)
    assert res and "access_token" in res, res
    payload = verify_token(res["access_token"])
    assert payload is not None
    return payload


def _actions(mgr: AuthManager) -> list[str]:
    return [r["action"] for r in mgr.db.get_audit_log(limit=500)]


def test_password_floor_is_eight_and_role_must_be_known(mgr):
    assert mgr.register_user("short", "1234567", "Short", "radiologist") is None
    assert mgr.register_user("ghost", PW, "Ghost", "superuser") is None
    assert mgr.register_user("ok.name", "12345678", "Fine", "technician")
    uid = _add(mgr, "doctor")
    assert mgr.change_password(uid, PW, "1234567") is False
    assert mgr.change_password(uid, PW, PW2) is True


def test_changing_your_own_password_ends_the_sessions_opened_before(mgr):
    """A sign-in made with a handed-over password must not outlive the owner's own choice: the
    change ends every open session of the account, and the caller goes on with a new token. The
    same password again is no change (whoever handed it over still knows it), and a wrong
    current password is refused with a reason and written to the audit log."""
    uid = _add(mgr, "doctor", must_change_password=True)
    payload = _payload(mgr, "doctor")
    with pytest.raises(UserAdminError) as refused:
        mgr.change_own_password(uid, PW, PW)
    assert refused.value.code == "password_unchanged"
    assert mgr.login("doctor", PW)["must_change_password"] is True      # still the temporary one
    assert mgr.session_is_current(payload) is True

    token_version = mgr.change_own_password(uid, PW, PW2)
    assert mgr.session_is_current(payload) is False
    assert mgr.session_is_current({**payload, "tv": token_version}) is True
    assert mgr.login("doctor", PW) is None
    assert mgr.login("doctor", PW2)["must_change_password"] is False

    with pytest.raises(UserAdminError) as refused:
        mgr.change_own_password(uid, "not-the-password", "Another-Pass-77")
    assert (refused.value.code, refused.value.status) == ("wrong_password", 400)
    assert "change_password_refused" in _actions(mgr)
    with pytest.raises(UserAdminError) as refused:
        mgr.change_own_password(uid, "not-the-password", "short")           # no guess is spent on it
    assert refused.value.code == "password_too_short"


def test_switching_off_blocks_sign_in_and_ends_the_session(mgr):
    boss = _add(mgr, "boss", "admin")
    uid = _add(mgr, "doctor")
    payload = _payload(mgr, "doctor")
    assert mgr.session_is_current(payload) is True

    out = mgr.admin_update_user(uid, boss, active=False)
    assert out == {"id": uid, "changed": ["switched off"]}
    assert mgr.session_is_current(payload) is False
    assert mgr.login("doctor", PW) == {"disabled": True}      # right password: told why
    assert mgr.login("doctor", "wrong-password") is None        # wrong password: told nothing
    assert "login_refused" in _actions(mgr)

    mgr.admin_update_user(uid, boss, active=True)
    fresh = _payload(mgr, "doctor")
    assert mgr.session_is_current(fresh) is True
    assert mgr.session_is_current(payload) is False             # the old token stays dead


def test_role_change_ends_the_session_and_a_new_name_does_not(mgr):
    boss = _add(mgr, "boss", "admin")
    uid = _add(mgr, "doctor")
    payload = _payload(mgr, "doctor")

    old_name = {u["id"]: u["full_name"] for u in mgr.list_users()}[uid]
    assert mgr.admin_update_user(uid, boss, full_name="  Dr. New Name ")["changed"] == [
        f"name '{old_name}' -> 'Dr. New Name'"]                  # both names go to the audit log
    assert mgr.session_is_current(payload) is True

    out = mgr.admin_update_user(uid, boss, role="technician")
    assert out["changed"] == ["role radiologist -> technician"]
    assert mgr.session_is_current(payload) is False
    assert _payload(mgr, "doctor")["role"] == "technician"

    assert mgr.admin_update_user(uid, boss, role="technician")["changed"] == []   # nothing to do


def test_an_installation_always_keeps_an_active_administrator(mgr):
    boss = _add(mgr, "boss", "admin")
    second = _add(mgr, "second", "admin")

    for kw in ({"role": "radiologist"}, {"active": False}):
        with pytest.raises(UserAdminError) as e:
            mgr.admin_update_user(boss, boss, **kw)
        assert (e.value.code, e.value.status) == ("cannot_change_self", 400)
    assert len(mgr.admin_update_user(boss, boss, full_name="Chief")["changed"]) == 1   # own name: allowed

    mgr.admin_update_user(second, boss, active=False)           # boss is now the only active admin
    for kw in ({"role": "radiologist"}, {"active": False}):
        with pytest.raises(UserAdminError) as e:
            mgr.admin_update_user(boss, second, **kw)
        assert (e.value.code, e.value.status) == ("last_admin", 409)

    mgr.admin_update_user(second, boss, active=True)
    assert mgr.admin_update_user(boss, second, role="radiologist")["changed"] == ["role admin -> radiologist"]


def test_update_refuses_unknown_account_role_and_name(mgr):
    boss = _add(mgr, "boss", "admin")
    uid = _add(mgr, "doctor")
    cases = [
        (dict(target_id="nobody", role="admin"), ("user_not_found", 404)),
        (dict(target_id=uid, role="superuser"), ("invalid_role", 400)),
        (dict(target_id=uid, full_name="   "), ("invalid_full_name", 400)),
        (dict(target_id=uid, full_name="x" * 81), ("invalid_full_name", 400)),
    ]
    for kw, expected in cases:
        with pytest.raises(UserAdminError) as e:
            mgr.admin_update_user(by_id=boss, **kw)
        assert (e.value.code, e.value.status) == expected
    assert "user_update" not in _actions(mgr)                    # a refusal changes and logs nothing


def test_reset_gives_a_temporary_password_and_ends_the_session(mgr):
    boss = _add(mgr, "boss", "admin")
    uid = _add(mgr, "doctor")
    payload = _payload(mgr, "doctor")

    mgr.admin_reset_password(uid, boss, PW2)
    assert mgr.session_is_current(payload) is False
    assert mgr.login("doctor", PW) is None
    assert mgr.login("doctor", PW2)["must_change_password"] is True

    mgr.admin_reset_password(uid, boss, PW, must_change=False)   # a service account
    assert mgr.login("doctor", PW)["must_change_password"] is False

    for args, expected in [
        ((boss, boss, PW2), ("use_change_password", 400)),
        ((uid, boss, "1234567"), ("password_too_short", 400)),
        (("nobody", boss, PW2), ("user_not_found", 404)),
    ]:
        with pytest.raises(UserAdminError) as e:
            mgr.admin_reset_password(*args)
        assert (e.value.code, e.value.status) == expected


def test_account_changes_are_audit_logged_and_the_chain_holds(mgr):
    boss = _add(mgr, "boss", "admin")
    uid = _add(mgr, "doctor")
    mgr.admin_update_user(uid, boss, role="technician", active=False)
    mgr.admin_reset_password(uid, boss, PW2)

    rows = {r["action"]: r for r in mgr.db.get_audit_log(limit=500)}
    assert rows["user_update"]["user_id"] == boss
    assert rows["user_update"]["entity_id"] == uid
    assert rows["user_update"]["details"] == "role radiologist -> technician; switched off"
    assert rows["user_reset_password"]["user_id"] == boss
    assert PW2 not in str(rows)                                  # never a password in the log
    assert mgr.db.verify_audit_chain()["ok"] is True


def test_sign_in_name_may_be_typed_in_another_letter_case(mgr):
    _add(mgr, "ivanova")
    assert mgr.login("Ivanova", PW)["user"]["username"] == "ivanova"
    assert mgr.login("IVANOVA", "wrong-password") is None
    # an old database may hold two names that differ only in case: then only the exact one signs in
    with mgr.db._connect() as conn:
        conn.execute(
            "INSERT INTO users (id, username, password_hash, full_name, role) "
            "SELECT 'twin0001', 'Ivanova', password_hash, 'Twin', 'radiologist' FROM users WHERE username='ivanova'")
    assert mgr.login("Ivanova", PW)["user"]["id"] == "twin0001"
    assert mgr.login("IVANOVA", PW) is None


def test_list_users_never_returns_a_password(mgr):
    _add(mgr, "boss", "admin")
    uid = _add(mgr, "doctor", must_change_password=True)
    users = {u["username"]: u for u in mgr.list_users()}
    assert set(users["doctor"]) == {
        "id", "username", "full_name", "role", "created_at", "last_login", "must_change_password", "is_active"}
    assert users["doctor"]["must_change_password"] is True and users["doctor"]["is_active"] is True
    assert users["boss"]["must_change_password"] is False
    assert users["doctor"]["id"] == uid


def test_a_v1_1_0_database_is_migrated_and_its_accounts_still_sign_in(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE users (id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, "
        "full_name TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin', 'radiologist', 'technician')), "
        "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, last_login TIMESTAMP, must_change_password INTEGER DEFAULT 0)")
    conn.execute(
        "INSERT INTO users (id, username, password_hash, full_name, role) VALUES (?, ?, ?, ?, ?)",
        ("old00001", "admin", auth_mod.hash_password(PW), "Administrator", "admin"))
    conn.commit()
    conn.close()

    mgr = AuthManager(SentinelDB(str(path)))
    cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(users)")}
    assert {"is_active", "token_version"} <= cols
    assert mgr.list_users()[0]["is_active"] is True
    payload = _payload(mgr, "admin")
    assert payload["tv"] == 0 and mgr.session_is_current(payload) is True
    # a token issued by v1.1.0 carries no session counter: it stays good until its expiry
    legacy = {k: v for k, v in payload.items() if k != "tv"}
    assert mgr.session_is_current(legacy) is True
    SentinelDB(str(path))                                        # opening it again changes nothing


def test_a_token_for_a_removed_or_unknown_account_is_not_a_session(mgr):
    _add(mgr, "doctor")
    payload = _payload(mgr, "doctor")
    assert mgr.session_is_current(None) is False
    assert mgr.session_is_current({}) is False
    assert mgr.session_is_current({**payload, "sub": "nobody"}) is False
    assert mgr.session_is_current({**payload, "role": "admin"}) is False     # role claim must match the account
    assert mgr.session_is_current({**payload, "tv": 7}) is False


def test_recovery_gives_the_oldest_administrator_a_one_time_password(mgr):
    boss = _add(mgr, "boss", "admin")
    payload = _payload(mgr, "boss")
    mgr.admin_update_user(boss, "someone-else", full_name="Chief")           # no effect on recovery

    username, one_time = mgr.recover_admin()
    assert username == "boss" and len(one_time) >= 12
    assert mgr.session_is_current(payload) is False
    assert mgr.login("boss", PW) is None
    assert mgr.login("boss", one_time)["must_change_password"] is True
    assert "admin_recovery" in _actions(mgr)
    assert one_time not in str(mgr.db.get_audit_log(limit=500))
    assert mgr.db.verify_audit_chain()["ok"] is True


def test_recovery_switches_a_switched_off_administrator_back_on(mgr):
    first = _add(mgr, "first", "admin")
    second = _add(mgr, "second", "admin")
    mgr.admin_update_user(first, second, active=False)
    username, one_time = mgr.recover_admin()
    assert username == "first"
    assert mgr.login("first", one_time)["user"]["role"] == "admin"


def test_recovery_creates_an_administrator_when_none_is_left(mgr):
    _add(mgr, "admin", "technician")                  # the name is taken by another role
    username, one_time = mgr.recover_admin()
    assert username == "admin2"
    res = mgr.login("admin2", one_time)
    assert res["user"]["role"] == "admin" and res["must_change_password"] is True


def test_too_short_first_run_password_is_ignored_not_fatal(mgr, monkeypatch, capsys):
    monkeypatch.setenv("SENTINEL_ADMIN_PASSWORD", "short")
    mgr.create_default_admin()
    printed = capsys.readouterr().out
    assert "FIRST-RUN ADMIN ACCOUNT CREATED" in printed       # a one-time password was generated instead
    admins = [u for u in mgr.list_users() if u["role"] == "admin"]
    assert len(admins) == 1 and admins[0]["must_change_password"] is True
    assert mgr.login("admin", "short") is None


def test_reset_admin_password_command_runs_without_starting_the_server(tmp_path):
    """run_server.py --reset-admin-password: prints the name and a one-time password, exits 0,
    opens no port and loads no model (it must work with the application closed)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SENTINEL_") and k != "GOOGLE_AI_KEY"}
    env["SENTINEL_DATA_DIR"] = str(tmp_path / "clinic")
    cmd = [sys.executable, str(REPO / "run_server.py"), "--reset-admin-password"]

    # Run from another Windows account, or with another data folder, there is no database: the
    # command must say so and create nothing, not report success on a database it has just made
    # while the clinic's own stays as it was.
    wrong_place = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert wrong_place.returncode == 2, wrong_place.stdout + wrong_place.stderr[-2000:]
    assert "NOTHING RECOVERED" in wrong_place.stdout and str(tmp_path / "clinic") in wrong_place.stdout
    assert "ADMINISTRATOR ACCESS RECOVERED" not in wrong_place.stdout
    assert not (tmp_path / "clinic").exists()

    SentinelDB(str(tmp_path / "clinic" / "sentinel.db"))          # the database the application made
    first = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert first.returncode == 0, first.stderr[-2000:]
    assert "ADMINISTRATOR ACCESS RECOVERED" in first.stdout and str(tmp_path / "clinic") in first.stdout
    assert "Uvicorn running" not in first.stdout + first.stderr

    def one_time(out: str) -> str:
        return [ln.split("password:", 1)[1].strip() for ln in out.splitlines() if "password:" in ln][-1]

    mgr = AuthManager(SentinelDB(str(tmp_path / "clinic" / "sentinel.db")))
    assert [u["username"] for u in mgr.list_users() if u["role"] == "admin"] == ["admin"]
    second = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert second.returncode == 0, second.stderr[-2000:]
    assert mgr.login("admin", one_time(first.stdout)) is None           # the earlier one is dead
    assert mgr.login("admin", one_time(second.stdout))["must_change_password"] is True


# ─── The /auth routes ────────────────────────────────────────────────────────

@pytest.fixture()
def api(client):
    """The shared app, a signed-in administrator, and helpers that clean up after themselves."""
    from src.inference import auth_routes

    auth_routes._FAILED_LOGINS.clear()
    auth_routes._FAILED_UNKNOWN.clear()
    r = client.post("/auth/login", json={"username": "admin", "password": os.environ["SENTINEL_ADMIN_PASSWORD"]})
    assert r.status_code == 200, r.text
    admin = {"Authorization": f"Bearer {r.json()['access_token']}"}
    created: list[str] = []

    class Api:
        headers = admin
        admin_id = r.json()["user"]["id"]

        @staticmethod
        def add(username: str, role: str = "radiologist", password: str = PW, **extra) -> str:
            res = client.post("/auth/register", headers=admin, json={
                "username": username, "password": password, "fullName": f"Dr. {username}", "role": role, **extra})
            assert res.status_code == 200, res.text
            created.append(res.json()["userId"])
            return res.json()["userId"]

        @staticmethod
        def login(username: str, password: str = PW):
            return client.post("/auth/login", json={"username": username, "password": password})

        @staticmethod
        def bearer(username: str, password: str = PW) -> dict:
            res = Api.login(username, password)
            assert res.status_code == 200, res.text
            return {"Authorization": f"Bearer {res.json()['access_token']}"}

    yield Api
    # Leave the shared database as other tests expect it: no extra active accounts.
    for uid in created:
        client.put(f"/auth/users/{uid}", headers=admin, json={"role": "technician", "active": False})
    auth_routes._FAILED_LOGINS.clear()
    auth_routes._FAILED_UNKNOWN.clear()


def _name(tag: str) -> str:
    import uuid
    return f"t.{tag}.{uuid.uuid4().hex[:8]}"


def test_admin_creates_an_account_that_must_choose_its_own_password(client, api):
    name = _name("new")
    uid = api.add(name, mustChangePassword=True)
    res = api.login(name)
    assert res.status_code == 200 and res.json()["must_change_password"] is True
    row = next(u for u in client.get("/auth/users", headers=api.headers).json() if u["id"] == uid)
    assert row["is_active"] is True and row["must_change_password"] is True
    assert "password_hash" not in row and PW not in str(row)

    service = _name("svc")
    api.add(service)                                   # the documented API call: no forced change
    assert api.login(service).json()["must_change_password"] is False


def test_register_refusals_carry_a_reason_code(client, api):
    taken = _name("taken")
    api.add(taken)
    base = {"username": _name("x"), "password": PW, "fullName": "Dr. X", "role": "radiologist"}
    cases = [
        ({"username": "ab"}, 400, "invalid_username"),
        ({"username": "has space"}, 400, "invalid_username"),
        ({"username": "-dash.first"}, 400, "invalid_username"),
        ({"username": "доктор"}, 400, "invalid_username"),
        ({"fullName": "   "}, 400, "invalid_full_name"),
        ({"fullName": "x" * 81}, 400, "invalid_full_name"),
        ({"role": "superuser"}, 400, "invalid_role"),
        ({"password": "1234567"}, 400, "password_too_short"),
        ({"username": taken}, 409, "username_taken"),
        ({"username": taken.upper()}, 409, "username_taken"),
    ]
    for patch, status, code in cases:
        res = client.post("/auth/register", headers=api.headers, json={**base, **patch})
        assert (res.status_code, res.json()["detail"]) == (status, code), patch


def test_only_an_administrator_reaches_the_account_routes(client, api):
    name = _name("doc")
    uid = api.add(name)
    doctor = api.bearer(name)
    assert client.get("/auth/users", headers=doctor).status_code == 403
    assert client.put(f"/auth/users/{uid}", headers=doctor, json={"role": "admin"}).status_code == 403
    assert client.post(f"/auth/users/{api.admin_id}/reset_password", headers=doctor,
                       json={"new_password": PW2}).status_code == 403
    assert client.post("/auth/register", headers=doctor, json={
        "username": _name("y"), "password": PW, "fullName": "Y", "role": "admin"}).status_code == 403
    for call in (client.get("/auth/users"),
                 client.put(f"/auth/users/{uid}", json={"active": False}),
                 client.post(f"/auth/users/{uid}/reset_password", json={"new_password": PW2})):
        assert call.status_code == 401                  # no token: these are never open, even dev-insecure
    assert client.get("/auth/me", headers=doctor).status_code == 200      # and nothing above changed the doctor


def test_switch_off_signs_the_person_out_at_once(client, api):
    name = _name("off")
    uid = api.add(name)
    doctor = api.bearer(name)
    assert client.get("/auth/me", headers=doctor).status_code == 200

    res = client.put(f"/auth/users/{uid}", headers=api.headers, json={"active": False})
    assert res.status_code == 200 and res.json()["changed"] == ["switched off"]
    assert client.get("/auth/me", headers=doctor).status_code == 401
    refused = api.login(name)
    assert (refused.status_code, refused.json()["detail"]) == (403, "account_disabled")
    assert api.login(name, "wrong-password").status_code == 401

    assert client.put(f"/auth/users/{uid}", headers=api.headers, json={"active": True}).status_code == 200
    assert client.get("/auth/me", headers=doctor).status_code == 401      # the old token stays dead
    assert client.get("/auth/me", headers=api.bearer(name)).status_code == 200


def test_role_change_and_reset_end_the_open_session(client, api):
    name = _name("role")
    uid = api.add(name)
    doctor = api.bearer(name)
    assert client.put(f"/auth/users/{uid}", headers=api.headers, json={"role": "technician"}).status_code == 200
    assert client.get("/auth/me", headers=doctor).status_code == 401
    technician = api.bearer(name)
    assert client.get("/auth/me", headers=technician).json()["role"] == "technician"

    res = client.post(f"/auth/users/{uid}/reset_password", headers=api.headers, json={"new_password": PW2})
    assert res.status_code == 200
    assert client.get("/auth/me", headers=technician).status_code == 401
    assert api.login(name).status_code == 401
    assert api.login(name, PW2).json()["must_change_password"] is True


def test_account_route_refusals(client, api):
    name = _name("ref")
    uid = api.add(name)
    me = api.admin_id
    cases = [
        ("put", f"/auth/users/{me}", {"role": "radiologist"}, 400, "cannot_change_self"),
        ("put", f"/auth/users/{me}", {"active": False}, 400, "cannot_change_self"),
        ("post", f"/auth/users/{me}/reset_password", {"new_password": PW2}, 400, "use_change_password"),
        ("put", "/auth/users/nobody", {"active": False}, 404, "user_not_found"),
        ("post", "/auth/users/nobody/reset_password", {"new_password": PW2}, 404, "user_not_found"),
        ("put", f"/auth/users/{uid}", {"role": "superuser"}, 400, "invalid_role"),
        ("put", f"/auth/users/{uid}", {"fullName": " "}, 400, "invalid_full_name"),
        ("post", f"/auth/users/{uid}/reset_password", {"new_password": "1234567"}, 400, "password_too_short"),
    ]
    for method, url, body, status, code in cases:
        res = getattr(client, method)(url, headers=api.headers, json=body)
        assert (res.status_code, res.json()["detail"]) == (status, code), (url, body)
    assert client.get("/auth/me", headers=api.headers).status_code == 200     # the administrator is untouched
    assert api.login(name).status_code == 200


def test_dev_insecure_treats_an_ended_session_as_no_token(client, api):
    """In the developer posture a clinical route answers without a token; an ended
    session must not do better than that (and in strict mode it is a 401, see test_auth.py)."""
    name = _name("dev")
    uid = api.add(name, role="technician")
    technician = api.bearer(name)
    client.put(f"/auth/users/{uid}", headers=api.headers, json={"active": False})
    assert client.get("/auth/me", headers=technician).status_code == 401
    assert client.get("/studies", headers=technician).status_code == client.get("/studies").status_code == 200


def test_five_wrong_passwords_pause_that_sign_in_name(client, api, monkeypatch):
    from src.inference import auth_routes

    clock = {"t": 1000.0}
    monkeypatch.setattr(auth_routes, "_now", lambda: clock["t"])
    name = _name("pause")
    api.add(name)
    other = _name("other")
    api.add(other)

    for _ in range(auth_routes.MAX_FAILED_LOGINS):
        assert api.login(name, "wrong-password").status_code == 401
        clock["t"] += 1
    paused = api.login(name)                                   # even the right password waits
    assert (paused.status_code, paused.json()["detail"]) == (429, "too_many_attempts")
    assert 1 <= int(paused.headers["Retry-After"]) <= auth_routes.LOGIN_PAUSE_S
    assert api.login(name.upper(), "wrong-password").status_code == 429     # same name, other letter case
    assert api.login(other).status_code == 200                 # another person is not held up

    clock["t"] += auth_routes.LOGIN_PAUSE_S
    assert api.login(name).status_code == 200                  # after the pause the right password works
    assert name not in auth_routes._FAILED_LOGINS              # and the count starts again
    for _ in range(auth_routes.MAX_FAILED_LOGINS - 1):
        assert api.login(name, "wrong-password").status_code == 401
    assert api.login(name).status_code == 200                  # four slips are not a pause

    for _ in range(auth_routes.MAX_FAILED_LOGINS):             # old slips are forgotten after the window
        api.login(name, "wrong-password")
    clock["t"] += auth_routes.FAILED_LOGIN_WINDOW_S + 1
    assert api.login(name, "wrong-password").status_code == 401


# ─── Findings of the independent review of 12 December 2026 ────────────────────────────────────

def test_a_flood_of_made_up_names_does_not_lift_the_pause_of_a_real_account(client, api, monkeypatch):
    """The table of wrong tries used to be emptied when it passed 2000 names, so 2001 sign-ins
    with invented names wiped every running pause and the guessing went on at full speed. Names
    of real accounts are now kept until their window ends; invented names live in a bounded
    table of their own and still get the same answers."""
    from src.inference import auth_routes

    clock = {"t": 5000.0}
    monkeypatch.setattr(auth_routes, "_now", lambda: clock["t"])
    monkeypatch.setattr(auth_routes, "MAX_UNKNOWN_NAMES", 40)
    name = _name("flood")
    api.add(name)
    for _ in range(auth_routes.MAX_FAILED_LOGINS):
        assert api.login(name, "wrong-password").status_code == 401
    assert api.login(name).status_code == 429

    for i in range(3 * auth_routes.MAX_UNKNOWN_NAMES):
        assert api.login(f"nobody.{i}", "x").status_code == 401
        clock["t"] += 0.01
    assert len(auth_routes._FAILED_UNKNOWN) <= auth_routes.MAX_UNKNOWN_NAMES    # memory stays bounded
    assert api.login(name).status_code == 429                                   # and the pause holds

    for _ in range(auth_routes.MAX_FAILED_LOGINS):                              # an invented name
        assert api.login("nobody.at.all", "x").status_code == 401               # is answered like a real one
    assert api.login("nobody.at.all", "x").status_code == 429


def test_own_password_route_gives_reasons_counts_wrong_tries_and_starts_a_new_session(client, api, monkeypatch):
    from src.inference import auth_routes

    clock = {"t": 9000.0}
    monkeypatch.setattr(auth_routes, "_now", lambda: clock["t"])
    name = _name("own")
    api.add(name)
    before = api.bearer(name)

    def change(headers: dict, old: str, new: str):
        return client.post("/auth/change_password", headers=headers,
                           json={"old_password": old, "new_password": new})

    for new, reason in (("short", "password_too_short"), (PW, "password_unchanged")):
        r = change(before, PW, new)
        assert (r.status_code, r.json()["detail"]) == (400, reason)
    r = change(before, PW, PW2)
    assert r.status_code == 200 and r.json()["token_type"] == "bearer"
    after = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get("/auth/me", headers=before).status_code == 401    # sessions opened before end
    assert client.get("/auth/me", headers=after).status_code == 200     # the caller goes on with the new one

    # A workstation left signed in: the current password cannot be guessed without limit.
    for _ in range(auth_routes.MAX_FAILED_LOGINS):
        r = change(after, "not-the-password", "Another-Pass-77")
        assert (r.status_code, r.json()["detail"]) == (400, "wrong_password")
        clock["t"] += 1
    r = change(after, PW2, "Another-Pass-77")                           # even the right one waits now
    assert (r.status_code, r.json()["detail"]) == (429, "too_many_attempts")
    assert api.login(name, PW2).status_code == 429                      # the sign-in name waits as well
    assert client.get("/auth/me", headers=after).status_code == 200     # the session itself goes on
    clock["t"] += auth_routes.LOGIN_PAUSE_S
    assert change(after, PW2, "Another-Pass-77").status_code == 200

    actions = [e["action"] for e in client.get("/audit/log", headers=api.headers).json()["entries"]]
    assert actions.count("change_password_refused") >= auth_routes.MAX_FAILED_LOGINS


def test_two_administrators_cannot_lock_each_other_out_in_the_same_moment(mgr):
    """Anna switches Boris off while Boris resets Anna's password. Both requests passed the role
    check before either wrote; both succeeding leaves Boris off and Anna with a password only
    Boris knows. Inside the write transaction the later request now finds its own session ended."""
    anna, boris = _add(mgr, "anna", "admin"), _add(mgr, "boris", "admin")
    anna_tv, boris_tv = _payload(mgr, "anna")["tv"], _payload(mgr, "boris")["tv"]
    mgr.admin_reset_password(anna, boris, PW2, by_tv=boris_tv)          # Boris's request is written first
    with pytest.raises(UserAdminError) as e:
        mgr.admin_update_user(boris, anna, active=False, by_tv=anna_tv)
    assert (e.value.code, e.value.status) == ("session_ended", 401)
    assert {u["username"]: u["is_active"] for u in mgr.list_users()}["boris"] is True

    carl, dina = _add(mgr, "carl", "admin"), _add(mgr, "dina", "admin")
    carl_tv, dina_tv = _payload(mgr, "carl")["tv"], _payload(mgr, "dina")["tv"]
    mgr.admin_update_user(dina, carl, active=False, by_tv=carl_tv)      # the other order
    with pytest.raises(UserAdminError) as e:
        mgr.admin_reset_password(carl, dina, PW2, by_tv=dina_tv)
    assert e.value.code == "session_ended"
    assert mgr.login("carl", PW)["user"]["role"] == "admin"             # Carl's own password still works


def test_a_signed_report_keeps_the_name_it_was_signed_with(mgr):
    """The signer's name used to be read from the account whenever the report was shown or
    exported, so renaming an account rewrote the signer of every report it had signed. The name
    is now stored with the signature; the rename goes to the audit log with both names."""
    db = mgr.db
    boss, doctor = _add(mgr, "boss", "admin"), _add(mgr, "doctor")
    name_at_signing = {u["id"]: u["full_name"] for u in mgr.list_users()}[doctor]
    study = db.create_study(patient_id="9000001", modality="MR", body_part="BRAIN")
    signed = db.create_signed_report(study_id=study, signer_id=doctor, report_text="Synthetic report.",
                                     language="en", sha256="0" * 64)
    assert signed["signer_name"] == name_at_signing

    mgr.admin_update_user(doctor, boss, full_name="Dr. Somebody Else")
    row = db.get_reports_for_study(study)[0]
    assert (row["signer_name"], row["signer_full_name"]) == (name_at_signing, name_at_signing)
    assert db.get_report(signed["report_id"])["signer_name"] == name_at_signing
    details = [r["details"] for r in db.get_audit_log(limit=50) if r["action"] == "user_update"]
    assert details == [f"name '{name_at_signing}' -> 'Dr. Somebody Else'"]

    # A report signed by an earlier version has no stored name. Opening the database fills it in
    # once with the name the account has at that moment (no account could be renamed before).
    conn = db._connect()
    conn.execute("UPDATE reports SET signer_name=NULL")
    conn.commit()
    conn.close()
    SentinelDB(str(db.db_path))
    assert db.get_reports_for_study(study)[0]["signer_name"] == "Dr. Somebody Else"
