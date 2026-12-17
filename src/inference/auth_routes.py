"""Authentication API routes + reusable auth dependencies for Sentinel."""

import os
import time
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional
from loguru import logger

from src.utils.auth import (
    AuthManager, verify_token, create_token, check_permission, REQUIRE_AUTH, DEV_INSECURE,
    UserAdminError, USERNAME_RE, FULL_NAME_MAX, MIN_PASSWORD_LENGTH, ROLES,
)
from src.utils.database import SentinelDB

# Auth is REQUIRED BY DEFAULT (REQUIRE_AUTH=True). Only SENTINEL_DEV_INSECURE=1
# relaxes it for local development; SENTINEL_REQUIRE_AUTH=1 forces it back on.
# The flags live in src.utils.auth so server.py can gate docs/license on them.

router = APIRouter(prefix="/auth", tags=["authentication"])

# Shared instances
db = SentinelDB()
auth = AuthManager(db)

# Create default admin on import (logs a loud warning to force a password change)
auth.create_default_admin()

_bearer = HTTPBearer(auto_error=False)


# ─── Reusable auth dependencies (import these into server.py endpoints) ──────
def _session(token: str) -> Optional[dict]:
    """The token's payload while its session is still good: signature and expiry
    (verify_token), and the account behind it still exists, is switched on, has
    the same role and has not had its sessions ended (AuthManager.session_is_current).
    One indexed read of the local database per request."""
    payload = verify_token(token)
    if payload is None:
        return None
    account = auth.session_account(payload)
    if account is None:
        return None
    payload["must_change"] = bool(account.get("must_change_password") or 0)
    return payload


# A session opened with a temporary password (first run, new account, reset,
# recovery) may do one thing: replace that password. The desktop app shows only
# the change form in that state; the server enforces the same for every client.
PASSWORD_CHANGE_REQUIRED = "password_change_required"


def get_signed_in_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> dict:
    """Validate the Bearer token and return the user payload. 401 if invalid.
    Also accepts a session that still has to replace a temporary password: only
    for the routes such a session needs (/auth/change_password, /auth/me)."""
    if creds is None or not creds.credentials:
        raise HTTPException(status_code=401, detail="Missing authentication token")
    payload = _session(creds.credentials)
    if payload is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload


def get_current_user(user: dict = Depends(get_signed_in_user)) -> dict:
    """A valid session whose password is the person's own. 403
    password_change_required while a temporary password is still in place."""
    if user.get("must_change"):
        raise HTTPException(status_code=403, detail=PASSWORD_CHANGE_REQUIRED)
    return user


def require_permission(action: str):
    """Dependency factory: enforce that the user's role permits `action`."""
    def _dep(user: dict = Depends(get_current_user)) -> dict:
        role = user.get("role", "")
        if not check_permission(role, action):
            raise HTTPException(
                status_code=403,
                detail=f"Role '{role}' is not permitted to '{action}'",
            )
        return user
    return _dep


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return user


def clinical_auth(action: str = "analyze"):
    """Endpoint guard for clinical routes. Enforces auth+RBAC by default;
    permissive (returns an anonymous admin principal) ONLY when
    SENTINEL_DEV_INSECURE=1 and SENTINEL_REQUIRE_AUTH is not forcing it on.
    Returns the user dict either way."""
    def _dep(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> dict:
        if not REQUIRE_AUTH and DEV_INSECURE:
            # Dev-insecure mode — allow, but tag the principal so audit logs show it.
            if creds and creds.credentials:
                payload = _session(creds.credentials)
                if payload:
                    return payload
            return {"sub": "anonymous-dev", "username": "anonymous", "role": "admin"}
        # Default — strict.
        if creds is None or not creds.credentials:
            raise HTTPException(status_code=401, detail="Authentication required")
        payload = _session(creds.credentials)
        if payload is None:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        if payload.get("must_change"):
            raise HTTPException(status_code=403, detail=PASSWORD_CHANGE_REQUIRED)
        if not check_permission(payload.get("role", ""), action):
            raise HTTPException(status_code=403,
                                detail=f"Role '{payload.get('role')}' cannot '{action}'")
        return payload
    return _dep


# ─── Wrong-password pause ────────────────────────────────────
# After MAX_FAILED_LOGINS wrong passwords for one sign-in name within
# FAILED_LOGIN_WINDOW_S, further tries for that name wait LOGIN_PAUSE_S after the
# latest one (HTTP 429 "too_many_attempts"). A wrong current password at
# /auth/change_password counts for the same name. Kept in memory: a restart
# clears it, and guessing stays limited to about one password a minute. The
# server log records every refused sign-in by name.
#
# Names of accounts that exist are forgotten only when their window has passed.
# Made-up names get the same answers but live in a table of their own, and only
# that table is trimmed when it grows: a flood of invented names can neither
# grow memory without end nor wipe the pause of a real account.
MAX_FAILED_LOGINS = 5
FAILED_LOGIN_WINDOW_S = 300
LOGIN_PAUSE_S = 60
MAX_UNKNOWN_NAMES = 2000
_FAILED_LOGINS: dict[str, list[float]] = {}
_FAILED_UNKNOWN: dict[str, list[float]] = {}
_now = time.monotonic


def _pause_key(username: Optional[str]) -> str:
    return (username or "").strip().lower()[:64]


def _login_pause(key: str) -> int:
    """Seconds this sign-in name still has to wait (0 = may try now)."""
    now = _now()
    wait = 0
    for table in (_FAILED_LOGINS, _FAILED_UNKNOWN):
        recent = [t for t in table.get(key, []) if now - t < FAILED_LOGIN_WINDOW_S]
        if recent:
            table[key] = recent
        else:
            table.pop(key, None)
        if len(recent) >= MAX_FAILED_LOGINS and now - recent[-1] < LOGIN_PAUSE_S:
            wait = max(wait, 1, int(LOGIN_PAUSE_S - (now - recent[-1]) + 0.999))
    return wait


def _note_failed_login(key: str, known: bool = True) -> None:
    table = _FAILED_LOGINS if known else _FAILED_UNKNOWN
    if not known and key not in table and len(table) >= MAX_UNKNOWN_NAMES:
        for old in sorted(table, key=lambda k: table[k][-1])[: MAX_UNKNOWN_NAMES // 2]:
            del table[old]
    table.setdefault(key, []).append(_now())
    if len(table[key]) == MAX_FAILED_LOGINS:
        logger.warning(f"Sign-in paused for {LOGIN_PAUSE_S}s after {MAX_FAILED_LOGINS} wrong passwords: '{key}'")


def _forget_failed_logins(key: str) -> None:
    _FAILED_LOGINS.pop(key, None)
    _FAILED_UNKNOWN.pop(key, None)


# ─── Request models ──────────────────────────────────────────────────────────
class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str
    fullName: str
    role: str = "radiologist"
    # The desktop app sends true: the person replaces the temporary password at
    # the first sign-in. Off by default so a service account (archive link) and
    # the documented PowerShell call keep working.
    mustChangePassword: bool = False


class UserUpdateRequest(BaseModel):
    """PUT /auth/users/{id}. Only the fields that are sent are changed."""
    fullName: Optional[str] = None
    role: Optional[str] = None
    active: Optional[bool] = None


class ResetPasswordRequest(BaseModel):
    new_password: str
    must_change: bool = True


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str


class LoginUser(BaseModel):
    id: str
    username: str
    full_name: str
    role: str


class LoginResponse(BaseModel):
    """API contract v1: {access_token, token_type, user, must_change_password}."""
    access_token: str
    token_type: str = "bearer"
    user: LoginUser
    must_change_password: bool = False


# ─── Routes ──────────────────────────────────────────────────────────────────
@router.post("/login", response_model=LoginResponse)
async def login(req: LoginRequest, request: Request):
    """Authenticate user and return a JWT bearer token."""
    key = _pause_key(req.username)
    wait = _login_pause(key)
    if wait > 0:
        raise HTTPException(status_code=429, detail="too_many_attempts",
                            headers={"Retry-After": str(wait)})
    result = auth.login(req.username, req.password)
    if result is None:
        _note_failed_login(key, known=auth.username_exists(req.username))
        raise HTTPException(status_code=401, detail="Invalid username or password")
    _forget_failed_logins(key)
    if result.get("disabled"):
        # The password was right, so this tells nothing to an outsider.
        raise HTTPException(status_code=403, detail="account_disabled")
    return result


@router.post("/register")
async def register(req: RegisterRequest, admin: dict = Depends(require_admin)):
    """Register a new user — ADMIN ONLY (fix: was anonymous + could self-grant admin).

    Refusals carry a reason code in `detail`: invalid_username, invalid_full_name,
    invalid_role, password_too_short (400) and username_taken (409)."""
    username = (req.username or "").strip()
    full_name = (req.fullName or "").strip()
    if not USERNAME_RE.match(username):
        raise HTTPException(status_code=400, detail="invalid_username")
    if not full_name or len(full_name) > FULL_NAME_MAX:
        raise HTTPException(status_code=400, detail="invalid_full_name")
    if req.role not in ROLES:
        raise HTTPException(status_code=400, detail="invalid_role")
    if not req.password or len(req.password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(status_code=400, detail="password_too_short")
    # "Ivanova" and "ivanova" would be two accounts for one person at the login screen.
    conn = db._connect()
    try:
        taken = conn.execute(
            "SELECT 1 FROM users WHERE lower(username)=lower(?)", (username,)).fetchone()
    finally:
        conn.close()
    if taken:
        raise HTTPException(status_code=409, detail="username_taken")
    user_id = auth.register_user(
        username=username,
        password=req.password,
        full_name=full_name,
        role=req.role,
        created_by=admin.get("sub"),
        must_change_password=req.mustChangePassword,
    )
    if user_id is None:
        raise HTTPException(status_code=400, detail="registration_failed")
    return {"userId": user_id, "message": "User registered successfully"}


@router.post("/change_password")
async def change_password(req: ChangePasswordRequest, user: dict = Depends(get_signed_in_user)):
    """Change your own password (required while a temporary password is in place).

    Every open session of the account ends, this one included: the answer
    carries the new `access_token` to go on with. Refusals (reason code in
    `detail`): password_too_short, wrong_password, password_unchanged (400),
    too_many_attempts (429, wrong current passwords count like wrong sign-ins)."""
    key = _pause_key(user.get("username"))
    wait = _login_pause(key)
    if wait > 0:
        raise HTTPException(status_code=429, detail="too_many_attempts",
                            headers={"Retry-After": str(wait)})
    try:
        token_version = auth.change_own_password(user.get("sub"), req.old_password, req.new_password)
    except UserAdminError as e:
        if e.code == "wrong_password":
            _note_failed_login(key)
        raise HTTPException(status_code=e.status, detail=e.code)
    _forget_failed_logins(key)
    token = create_token(user.get("sub"), user.get("username"), user.get("role"), token_version)
    return {"message": "Password changed", "access_token": token, "token_type": "bearer"}


@router.get("/me")
async def whoami(user: dict = Depends(get_signed_in_user)):
    """Return the current authenticated user."""
    row = db.get_user(user.get("sub")) or {}
    return {
        "id": user.get("sub"),
        "username": user.get("username"),
        "full_name": row.get("full_name"),
        "role": user.get("role"),
        "must_change_password": bool(row.get("must_change_password") or 0),
    }


@router.get("/users")
async def list_users(admin: dict = Depends(require_admin)):
    """List all users — ADMIN ONLY."""
    return auth.list_users()


@router.put("/users/{user_id}")
async def update_user(user_id: str, req: UserUpdateRequest, admin: dict = Depends(require_admin)):
    """Change an account's name, role or on/off state — ADMIN ONLY.

    Refusals (reason code in `detail`): user_not_found (404), invalid_role,
    invalid_full_name, cannot_change_self (400), last_admin (409), session_ended
    (401: another administrator changed your own account in the same moment).
    A new role or a switched-off account ends that person's open sessions at
    once. Reports already signed keep the name they were signed with."""
    try:
        result = auth.admin_update_user(
            user_id, admin.get("sub"), full_name=req.fullName, role=req.role, active=req.active,
            by_tv=int(admin.get("tv") or 0))
    except UserAdminError as e:
        raise HTTPException(status_code=e.status, detail=e.code)
    return result


@router.post("/users/{user_id}/reset_password")
async def reset_password(user_id: str, req: ResetPasswordRequest, admin: dict = Depends(require_admin)):
    """Give another account a temporary password — ADMIN ONLY. The person chooses
    their own at the next sign-in, and their open sessions end.

    Refusals: user_not_found (404), password_too_short, use_change_password (400)."""
    try:
        auth.admin_reset_password(user_id, admin.get("sub"), req.new_password, req.must_change,
                                  by_tv=int(admin.get("tv") or 0))
    except UserAdminError as e:
        raise HTTPException(status_code=e.status, detail=e.code)
    return {"message": "Password reset"}


@router.get("/stats")
async def get_stats(admin: dict = Depends(require_admin)):
    """Database statistics — ADMIN ONLY."""
    return db.get_stats()
