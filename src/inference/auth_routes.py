"""Authentication API routes + reusable auth dependencies for Sentinel."""

import os
import time
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional
from loguru import logger

from src.utils.auth import (
    AuthManager, verify_token, check_permission, REQUIRE_AUTH, DEV_INSECURE,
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
    if payload is None or not auth.session_is_current(payload):
        return None
    return payload


def get_current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> dict:
    """Validate the Bearer token and return the user payload. 401 if invalid."""
    if creds is None or not creds.credentials:
        raise HTTPException(status_code=401, detail="Missing authentication token")
    payload = _session(creds.credentials)
    if payload is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload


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
        if not check_permission(payload.get("role", ""), action):
            raise HTTPException(status_code=403,
                                detail=f"Role '{payload.get('role')}' cannot '{action}'")
        return payload
    return _dep


# ─── Wrong-password pause ────────────────────────────────────
# After MAX_FAILED_LOGINS wrong passwords for one sign-in name within
# FAILED_LOGIN_WINDOW_S, further tries for that name wait LOGIN_PAUSE_S after the
# latest one (HTTP 429 "too_many_attempts"). Kept in memory: a restart clears it,
# and guessing stays limited to about one password a minute. The server log
# records every refused sign-in by name.
MAX_FAILED_LOGINS = 5
FAILED_LOGIN_WINDOW_S = 300
LOGIN_PAUSE_S = 60
_FAILED_LOGINS: dict[str, list[float]] = {}
_now = time.monotonic


def _login_pause(key: str) -> int:
    """Seconds this sign-in name still has to wait (0 = may try now)."""
    now = _now()
    recent = [t for t in _FAILED_LOGINS.get(key, []) if now - t < FAILED_LOGIN_WINDOW_S]
    if recent:
        _FAILED_LOGINS[key] = recent
    else:
        _FAILED_LOGINS.pop(key, None)
    if len(recent) >= MAX_FAILED_LOGINS and now - recent[-1] < LOGIN_PAUSE_S:
        return max(1, int(LOGIN_PAUSE_S - (now - recent[-1]) + 0.999))
    return 0


def _note_failed_login(key: str) -> None:
    if len(_FAILED_LOGINS) > 2000:            # made-up names must not grow the table without end
        _FAILED_LOGINS.clear()
    _FAILED_LOGINS.setdefault(key, []).append(_now())
    if len(_FAILED_LOGINS[key]) == MAX_FAILED_LOGINS:
        logger.warning(f"Sign-in paused for {LOGIN_PAUSE_S}s after {MAX_FAILED_LOGINS} wrong passwords: '{key}'")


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
    key = (req.username or "").strip().lower()[:64]
    wait = _login_pause(key)
    if wait > 0:
        raise HTTPException(status_code=429, detail="too_many_attempts",
                            headers={"Retry-After": str(wait)})
    result = auth.login(req.username, req.password)
    if result is None:
        _note_failed_login(key)
        raise HTTPException(status_code=401, detail="Invalid username or password")
    _FAILED_LOGINS.pop(key, None)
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
async def change_password(req: ChangePasswordRequest, user: dict = Depends(get_current_user)):
    """Change your own password (required after first login for the default admin)."""
    ok = auth.change_password(user.get("sub"), req.old_password, req.new_password)
    if not ok:
        raise HTTPException(status_code=400, detail="Old password incorrect or new password too weak")
    return {"message": "Password changed"}


@router.get("/me")
async def whoami(user: dict = Depends(get_current_user)):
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
    invalid_full_name, cannot_change_self (400), last_admin (409). A new role or
    a switched-off account ends that person's open sessions at once."""
    try:
        result = auth.admin_update_user(
            user_id, admin.get("sub"), full_name=req.fullName, role=req.role, active=req.active)
    except UserAdminError as e:
        raise HTTPException(status_code=e.status, detail=e.code)
    return result


@router.post("/users/{user_id}/reset_password")
async def reset_password(user_id: str, req: ResetPasswordRequest, admin: dict = Depends(require_admin)):
    """Give another account a temporary password — ADMIN ONLY. The person chooses
    their own at the next sign-in, and their open sessions end.

    Refusals: user_not_found (404), password_too_short, use_change_password (400)."""
    try:
        auth.admin_reset_password(user_id, admin.get("sub"), req.new_password, req.must_change)
    except UserAdminError as e:
        raise HTTPException(status_code=e.status, detail=e.code)
    return {"message": "Password reset"}


@router.get("/stats")
async def get_stats(admin: dict = Depends(require_admin)):
    """Database statistics — ADMIN ONLY."""
    return db.get_stats()
