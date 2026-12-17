"""User authentication and role management for Sentinel Medical AI.

Handles login, password hashing, JWT tokens, and RBAC.
All auth is local — no internet required.
"""

import hashlib
import os
import re
import secrets
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from loguru import logger
import bcrypt
from jose import jwt, JWTError

from src.utils.database import SentinelDB
from src.utils.paths import JWT_SECRET_PATH


# ─── Runtime security flags ──────────────────────────────────────────────────
# Auth is REQUIRED BY DEFAULT. It is switched off only by SENTINEL_DEV_INSECURE=1
# (local development), and SENTINEL_REQUIRE_AUTH=1 forces it back on even then.
# DEV_INSECURE also gates DEV_BYPASS_LICENSE and the OpenAPI docs in server.py.
DEV_INSECURE = os.environ.get("SENTINEL_DEV_INSECURE") == "1"
REQUIRE_AUTH = (not DEV_INSECURE) or os.environ.get("SENTINEL_REQUIRE_AUTH") == "1"


def _load_or_create_secret() -> str:
    """JWT secret: prefer env var, else persist a stable key under DATA_DIR so
    tokens survive restarts and work across workers. (Fix: previously
    regenerated every process start, invalidating all sessions.)"""
    env = os.environ.get("SENTINEL_JWT_SECRET")
    if env:
        return env
    key_file = JWT_SECRET_PATH
    key_file.parent.mkdir(parents=True, exist_ok=True)
    if key_file.exists():
        try:
            return key_file.read_text().strip()
        except Exception:
            pass
    secret = secrets.token_hex(32)
    try:
        key_file.write_text(secret)
        os.chmod(key_file, 0o600)
    except Exception:
        pass
    return secret


# JWT config
SECRET_KEY = _load_or_create_secret()
ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 12

# One floor for every new password: the same one the desktop app asks for.
MIN_PASSWORD_LENGTH = 8
ROLES = ("admin", "radiologist", "technician")
# Sign-in names are typed at the login screen and printed in the audit trail.
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,31}$")
FULL_NAME_MAX = 80


class UserAdminError(Exception):
    """A refused account operation. `code` is the machine-readable reason the
    desktop app translates; `status` is the HTTP status the route answers with."""

    def __init__(self, code: str, status: int = 400):
        super().__init__(code)
        self.code = code
        self.status = status


def hash_password(password: str) -> str:
    """Hash a password using bcrypt directly."""
    # Truncate to 72 bytes (bcrypt limit)
    pw_bytes = password.encode('utf-8')[:72]
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(pw_bytes, salt)
    return hashed.decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its bcrypt hash."""
    try:
        pw_bytes = plain_password.encode('utf-8')[:72]
        hashed_bytes = hashed_password.encode('utf-8')
        return bcrypt.checkpw(pw_bytes, hashed_bytes)
    except Exception:
        return False


def create_token(user_id: str, username: str, role: str, token_version: int = 0) -> str:
    """Create a JWT token for authenticated sessions.

    `tv` is the account's session counter at sign-in (users.token_version). The
    route guards compare it with the stored value on every request, so a reset
    password, a new role or a switched-off account ends the open sessions at
    once instead of when the token expires."""
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "tv": int(token_version or 0),
        "exp": int(time.time()) + TOKEN_EXPIRE_HOURS * 3600,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> Optional[dict]:
    """Verify and decode a JWT token."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except JWTError:
        return None


# Role → allowed actions. Module-level so endpoints can import it directly.
ROLE_PERMISSIONS = {
    "admin":       {"view", "analyze", "edit_report", "sign_report", "manage_users", "view_audit", "upload"},
    "radiologist": {"view", "analyze", "edit_report", "sign_report", "upload"},
    "technician":  {"upload"},
}


def check_permission(role: str, action: str) -> bool:
    """Module-level RBAC check used by the FastAPI auth dependencies."""
    return action in ROLE_PERMISSIONS.get(role, set())


class AuthManager:
    """Manages user authentication and role-based access control."""

    def __init__(self, db: Optional[SentinelDB] = None):
        self.db = db or SentinelDB()

    def register_user(
        self,
        username: str,
        password: str,
        full_name: str,
        role: str = "radiologist",
        created_by: Optional[str] = None,
        must_change_password: bool = False,
    ) -> Optional[str]:
        """Register a new user. Returns user ID or None if failed."""
        if role not in ROLES:
            logger.error(f"Invalid role: {role}")
            return None
        if not password or len(password) < MIN_PASSWORD_LENGTH:
            logger.error(f"Password too short (min {MIN_PASSWORD_LENGTH} chars)")
            return None

        password_hash = hash_password(password)

        try:
            user_id = self.db.create_user(
                username=username,
                password_hash=password_hash,
                full_name=full_name,
                role=role,
                must_change_password=must_change_password,
            )
            logger.info(f"User registered: {username} ({role})")
            self.db.log_action(created_by or user_id, "register", "user", user_id)
            return user_id
        except Exception as e:
            logger.error(f"Registration failed for {username}: {e}")
            return None

    def change_own_password(self, user_id: str, old_password: str, new_password: str) -> int:
        """Change your own password. Returns the account's new session counter.

        Refused with a reason code (UserAdminError): password_too_short,
        user_not_found (404), wrong_password, password_unchanged. A temporary
        password typed again as the new one is refused: whoever handed it over
        still knows it. Every open session of the account ends (the route gives
        the caller a new token), so a sign-in made earlier with the temporary
        password stops working. A wrong current password goes to the audit log."""
        if not new_password or len(new_password) < MIN_PASSWORD_LENGTH:
            raise UserAdminError("password_too_short")
        conn = self.db._connect()
        try:
            row = conn.execute(
                "SELECT username, password_hash FROM users WHERE id=?", (user_id,)).fetchone()
        finally:
            conn.close()
        if row is None:
            raise UserAdminError("user_not_found", 404)
        cur = dict(row)
        if not verify_password(old_password, cur["password_hash"]):
            logger.warning(f"Password change refused: wrong current password for '{cur['username']}'")
            self.db.log_action(user_id, "change_password_refused", "user", user_id,
                               details="wrong current password")
            raise UserAdminError("wrong_password")
        if new_password == old_password:
            raise UserAdminError("password_unchanged")
        new_hash = hash_password(new_password)      # slow on purpose: kept outside the write lock
        conn = self.db._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            done = conn.execute(
                "UPDATE users SET password_hash=?, must_change_password=0, "
                "token_version=COALESCE(token_version, 0)+1 WHERE id=? AND password_hash=?",
                (new_hash, user_id, cur["password_hash"]),
            ).rowcount
            if done != 1:                           # an administrator reset it in the meantime
                raise UserAdminError("wrong_password")
            tv = conn.execute(
                "SELECT COALESCE(token_version, 0) FROM users WHERE id=?", (user_id,)).fetchone()[0]
            self.db.log_action(user_id, "change_password", "user", user_id, conn=conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return int(tv)

    def change_password(self, user_id: str, old_password: str, new_password: str) -> bool:
        """change_own_password as yes or no, for callers that need no reason."""
        try:
            self.change_own_password(user_id, old_password, new_password)
            return True
        except UserAdminError:
            return False
        except Exception as e:
            logger.error(f"change_password failed: {e}")
            return False

    def username_exists(self, username: str) -> bool:
        """True when an account has this sign-in name (letter case ignored)."""
        conn = self.db._connect()
        try:
            return conn.execute(
                "SELECT 1 FROM users WHERE lower(username)=lower(?)", (username or "",)).fetchone() is not None
        finally:
            conn.close()

    def login(self, username: str, password: str) -> Optional[dict]:
        """Authenticate user and return token + user info.

        Returns the API-contract login payload
        {access_token, token_type, user{id, username, full_name, role},
        must_change_password} or None if auth fails.
        """
        import sqlite3

        try:
            conn = self.db._connect()
            row = conn.execute(
                "SELECT * FROM users WHERE username=?", (username,)
            ).fetchone()
            if row is None:
                # "Ivanova" typed for "ivanova": accepted when exactly one account matches
                # (new accounts cannot differ only in letter case; an old database might).
                rows = conn.execute(
                    "SELECT * FROM users WHERE lower(username)=lower(?) LIMIT 2", (username,)
                ).fetchall()
                row = rows[0] if len(rows) == 1 else None
            conn.close()
        except Exception as e:
            logger.error(f"Login query failed: {e}")
            return None

        if row is None:
            logger.warning(f"Login failed: user '{username}' not found")
            return None

        user = dict(row)
        if not verify_password(password, user["password_hash"]):
            logger.warning(f"Login failed: wrong password for '{username}'")
            return None

        # Only someone who knows the password learns that the account is switched off.
        if not int(user["is_active"] if user.get("is_active") is not None else 1):
            logger.warning(f"Login refused: account '{username}' is switched off")
            self.db.log_action(user["id"], "login_refused", "user", user["id"], details="account switched off")
            return {"disabled": True}

        # Update last login
        conn = self.db._connect()
        conn.execute(
            "UPDATE users SET last_login=? WHERE id=?",
            (datetime.now().isoformat(), user["id"]),
        )
        conn.commit()
        conn.close()

        # Generate token
        token = create_token(user["id"], user["username"], user["role"], user.get("token_version") or 0)

        self.db.log_action(user["id"], "login", "user", user["id"])

        logger.info(f"User logged in: {username} ({user['role']})")
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user["id"],
                "username": user["username"],
                "full_name": user["full_name"],
                "role": user["role"],
            },
            "must_change_password": bool(user.get("must_change_password") or 0),
        }

    def check_permission(self, role: str, action: str) -> bool:
        """Check if a role has permission for an action.

        Role permissions:
        - admin: everything
        - radiologist: view, analyze, edit reports, sign reports
        - technician: upload only
        """
        permissions = {
            "admin": {"view", "analyze", "edit_report", "sign_report", "manage_users", "view_audit", "upload"},
            "radiologist": {"view", "analyze", "edit_report", "sign_report", "upload"},
            "technician": {"upload"},
        }
        return action in permissions.get(role, set())

    def create_default_admin(self):
        """Create default admin account if none exists."""
        conn = self.db._connect()
        admin_count = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role='admin'"
        ).fetchone()[0]
        conn.close()

        if admin_count == 0:
            # Default admin password comes from env if set; otherwise a random
            # one-time password is generated and printed ONCE. We never ship a
            # known hardcoded credential. (Fix: was hardcoded 'sentinel2024'.)
            # Either way the account is flagged must_change_password until
            # POST /auth/change_password succeeds.
            pw = os.environ.get("SENTINEL_ADMIN_PASSWORD")
            generated = False
            if pw and len(pw) < MIN_PASSWORD_LENGTH:
                # A too-short value must not leave the installation without an administrator.
                logger.warning(
                    f"SENTINEL_ADMIN_PASSWORD is shorter than {MIN_PASSWORD_LENGTH} characters and was "
                    "ignored; a one-time password is generated instead."
                )
                pw = None
            if not pw:
                pw = secrets.token_urlsafe(12)
                generated = True
            user_id = self.register_user(
                username="admin",
                password=pw,
                full_name="Administrator",
                role="admin",
            )
            if user_id:
                conn = self.db._connect()
                conn.execute("UPDATE users SET must_change_password=1 WHERE id=?", (user_id,))
                conn.commit()
                conn.close()
            if generated:
                banner = [
                    "=" * 70,
                    "  FIRST-RUN ADMIN ACCOUNT CREATED (one-time password)",
                    "  username: admin",
                    f"  password: {pw}",
                    "  ^ Save this now and change it via /auth/change_password.",
                    "  (Set SENTINEL_ADMIN_PASSWORD env to choose your own.)",
                    "=" * 70,
                ]
                # Console (stdout, so a wrapping launcher can capture it) AND the
                # rotating log file in DATA_DIR at WARNING level.
                print("\n".join(banner), flush=True)
                for line in banner:
                    logger.warning(line)
            else:
                logger.warning(
                    "Default admin created with SENTINEL_ADMIN_PASSWORD from env — "
                    "must_change_password is set; change it via /auth/change_password."
                )

    def list_users(self) -> list[dict]:
        """List all users (admin only). Never returns password hashes."""
        conn = self.db._connect()
        rows = conn.execute(
            "SELECT id, username, full_name, role, created_at, last_login, must_change_password, "
            "is_active FROM users ORDER BY created_at, username"
        ).fetchall()
        conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["is_active"] = bool(d["is_active"] if d.get("is_active") is not None else 1)
            d["must_change_password"] = bool(d.get("must_change_password") or 0)
            out.append(d)
        return out

    # ─── Sessions ────────────────────────────────────────────────────────────
    def session_account(self, payload: Optional[dict]) -> Optional[dict]:
        """The account row behind a decoded token while its session is still
        good: the account exists, is switched on, has the role the token was
        issued for and has not had its sessions ended since (password change or
        reset, role change, switch-off). None otherwise."""
        if not payload:
            return None
        row = self.db.get_user(str(payload.get("sub") or ""))
        if row is None:
            return None
        if not int(row["is_active"] if row.get("is_active") is not None else 1):
            return None
        if row.get("role") != payload.get("role"):
            return None
        if int(row.get("token_version") or 0) != int(payload.get("tv") or 0):
            return None
        return row

    def session_is_current(self, payload: Optional[dict]) -> bool:
        return self.session_account(payload) is not None

    # ─── Account administration (admin only; the routes check the role) ──────
    @staticmethod
    def _active_admins(conn, exclude_id: str = "") -> int:
        return conn.execute(
            "SELECT COUNT(*) FROM users WHERE role='admin' AND COALESCE(is_active, 1)=1 AND id<>?",
            (exclude_id,),
        ).fetchone()[0]

    @staticmethod
    def _require_acting_admin(conn, by_id: str, by_tv: Optional[int]) -> None:
        """Inside the write transaction: the administrator who asked must still
        be one, with the session the request came from. Two administrators
        acting on each other at the same moment would otherwise both succeed
        (one switched off, the other left with a password only the first knows)
        and nobody could sign in. The later request is refused as an ended
        session. Skipped when the caller gives no session counter."""
        if by_tv is None:
            return
        row = conn.execute(
            "SELECT role, COALESCE(is_active, 1) AS is_active, COALESCE(token_version, 0) AS tv "
            "FROM users WHERE id=?", (by_id,)).fetchone()
        if row is None or row["role"] != "admin" or not row["is_active"] or int(row["tv"]) != int(by_tv):
            raise UserAdminError("session_ended", 401)

    def admin_update_user(
        self,
        target_id: str,
        by_id: str,
        full_name: Optional[str] = None,
        role: Optional[str] = None,
        active: Optional[bool] = None,
        by_tv: Optional[int] = None,
    ) -> dict:
        """Change another account's name, role or on/off state.

        Refused: your own role or on/off state (an administrator cannot lock
        themselves out by a slip), and any change that would leave the
        installation without an active administrator. A role change or a
        switch-off ends the account's open sessions. Every change is audit-logged."""
        if role is not None and role not in ROLES:
            raise UserAdminError("invalid_role")
        if full_name is not None:
            full_name = full_name.strip()
            if not full_name or len(full_name) > FULL_NAME_MAX:
                raise UserAdminError("invalid_full_name")

        conn = self.db._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._require_acting_admin(conn, by_id, by_tv)
            row = conn.execute(
                "SELECT id, username, full_name, role, COALESCE(is_active, 1) AS is_active "
                "FROM users WHERE id=?", (target_id,)
            ).fetchone()
            if row is None:
                raise UserAdminError("user_not_found", 404)
            cur = dict(row)
            new_role = cur["role"] if role is None else role
            new_active = bool(cur["is_active"]) if active is None else bool(active)
            role_changes = new_role != cur["role"]
            active_changes = new_active != bool(cur["is_active"])

            if target_id == by_id and (role_changes or active_changes):
                raise UserAdminError("cannot_change_self")
            loses_admin = cur["role"] == "admin" and bool(cur["is_active"]) and (
                new_role != "admin" or not new_active)
            if loses_admin and self._active_admins(conn, exclude_id=target_id) == 0:
                raise UserAdminError("last_admin", 409)

            changes = []
            if full_name is not None and full_name != cur["full_name"]:
                conn.execute("UPDATE users SET full_name=? WHERE id=?", (full_name, target_id))
                changes.append(f"name '{cur['full_name']}' -> '{full_name}'")
            if role_changes:
                conn.execute("UPDATE users SET role=? WHERE id=?", (new_role, target_id))
                changes.append(f"role {cur['role']} -> {new_role}")
            if active_changes:
                conn.execute("UPDATE users SET is_active=? WHERE id=?", (int(new_active), target_id))
                changes.append("switched on" if new_active else "switched off")
            if role_changes or active_changes:
                conn.execute(
                    "UPDATE users SET token_version=COALESCE(token_version, 0)+1 WHERE id=?", (target_id,))
            if changes:
                self.db.log_action(by_id, "user_update", "user", target_id,
                                   details="; ".join(changes), conn=conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        if changes:
            logger.info(f"User {cur['username']} updated by {by_id}: {'; '.join(changes)}")
        return {"id": target_id, "changed": changes}

    def admin_reset_password(self, target_id: str, by_id: str, new_password: str,
                             must_change: bool = True, by_tv: Optional[int] = None) -> None:
        """Set another account's password. The person must choose their own at
        the next sign-in (unless `must_change` is off, for a service account),
        and the account's open sessions end. Your own password is changed with
        change_password, which asks for the old one."""
        if target_id == by_id:
            raise UserAdminError("use_change_password")
        if not new_password or len(new_password) < MIN_PASSWORD_LENGTH:
            raise UserAdminError("password_too_short")
        new_hash = hash_password(new_password)      # slow on purpose: kept outside the write lock
        conn = self.db._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._require_acting_admin(conn, by_id, by_tv)
            row = conn.execute("SELECT username FROM users WHERE id=?", (target_id,)).fetchone()
            if row is None:
                raise UserAdminError("user_not_found", 404)
            conn.execute(
                "UPDATE users SET password_hash=?, must_change_password=?, "
                "token_version=COALESCE(token_version, 0)+1 WHERE id=?",
                (new_hash, int(bool(must_change)), target_id),
            )
            self.db.log_action(by_id, "user_reset_password", "user", target_id, conn=conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        logger.info(f"Password of {dict(row)['username']} reset by {by_id}")

    def recover_admin(self) -> tuple[str, str]:
        """Local recovery when nobody can sign in as an administrator any more
        (run_server.py --reset-admin-password, on the clinic PC itself).

        Gives the oldest administrator account a new one-time password, switches
        it on and ends its sessions; creates `admin` when no administrator exists.
        Returns (username, one-time password). The caller prints it once."""
        pw = secrets.token_urlsafe(12)
        conn = self.db._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT id, username FROM users WHERE role='admin' ORDER BY created_at, username LIMIT 1"
            ).fetchone()
            if row is None:
                conn.rollback()
                conn.close()
                conn = None
                # "admin" may be taken by an account that is no longer an administrator.
                for name in ("admin", "admin2", "admin3", "admin4", "admin5"):
                    user_id = self.register_user(name, pw, "Administrator", "admin",
                                                 must_change_password=True)
                    if user_id is not None:
                        self.db.log_action(user_id, "admin_recovery", "user", user_id,
                                           details="administrator account created on the clinic PC")
                        return name, pw
                raise UserAdminError("recovery_failed", 500)
            cur = dict(row)
            conn.execute(
                "UPDATE users SET password_hash=?, must_change_password=1, is_active=1, "
                "token_version=COALESCE(token_version, 0)+1 WHERE id=?",
                (hash_password(pw), cur["id"]),
            )
            self.db.log_action(cur["id"], "admin_recovery", "user", cur["id"],
                               details="one-time password issued on the clinic PC", conn=conn)
            conn.commit()
            return cur["username"], pw
        except Exception:
            if conn is not None:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                conn.close()
