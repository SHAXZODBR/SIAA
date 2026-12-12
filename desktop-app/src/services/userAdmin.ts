/**
 * Pure helpers behind Preferences → Accounts (v1.2.0): validation of a new
 * account, the reasons an account cannot be changed from here, the
 * localisation of the server's refusal codes, and a readable temporary password.
 *
 * Like adminTools.ts this module has NO runtime imports, so `npm test` loads it
 * directly — see desktop-app/tests/userAdmin.test.mjs. The server enforces the
 * same rules (src/utils/auth.py); these only save the administrator a round trip
 * and explain a refusal in their own language.
 */
import type { I18nKey } from '../i18n/en';

export type UserRole = 'admin' | 'radiologist' | 'technician';

/** In the order the role menu shows them: the everyday role first. */
export const USER_ROLES: UserRole[] = ['radiologist', 'technician', 'admin'];

/** Same floor as the server's MIN_PASSWORD_LENGTH. */
export const MIN_PASSWORD_LENGTH = 8;
/** Same pattern as the server's USERNAME_RE. */
export const USERNAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{2,31}$/;
export const FULL_NAME_MAX = 80;

export interface AdminUser {
  id: string;
  username: string;
  fullName: string;
  role: string;
  /** false = switched off by an administrator: cannot sign in, open sessions ended. */
  active: boolean;
  /** true = still on a temporary password. */
  mustChangePassword: boolean;
  createdAt: string | null;
  lastLogin: string | null;
}

function text(v: unknown): string | null {
  return typeof v === 'string' && v.trim() ? v : null;
}

/** One row of GET /auth/users, or null when it is not an account. */
export function mapAdminUser(raw: unknown): AdminUser | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const id = text(r.id);
  const username = text(r.username);
  if (!id || !username) return null;
  return {
    id,
    username,
    fullName: text(r.full_name) ?? text(r.fullName) ?? username,
    role: text(r.role) ?? 'radiologist',
    // A server older than v1.2.0 sends no is_active: every account it has can sign in.
    active: r.is_active === undefined || r.is_active === null ? true : !!r.is_active,
    mustChangePassword: !!r.must_change_password,
    createdAt: text(r.created_at),
    lastLogin: text(r.last_login),
  };
}

/** GET /auth/users body → accounts, or null when the body is not the contract's list. */
export function mapAdminUsers(raw: unknown): AdminUser[] | null {
  if (!Array.isArray(raw)) return null;
  const out: AdminUser[] = [];
  for (const row of raw) {
    const u = mapAdminUser(row);
    if (!u) return null;
    out.push(u);
  }
  return out;
}

/** The role names the rest of the app already shows (top bar, report signature). */
const ROLE_KEYS: Record<UserRole, I18nKey> = {
  admin: 'role.admin',
  radiologist: 'role.radiologist',
  technician: 'role.technician',
};

export function isUserRole(role: unknown): role is UserRole {
  return typeof role === 'string' && (USER_ROLES as string[]).includes(role);
}

export function roleLabelKey(role: string | null | undefined): I18nKey {
  return isUserRole(role) ? ROLE_KEYS[role] : 'users.roleUnknown';
}

/** Why this password cannot be used, or null. */
export function passwordProblem(password: string): I18nKey | null {
  return password.length < MIN_PASSWORD_LENGTH ? 'login.passwordTooShort' : null;
}

/** The first reason a new account cannot be created, or null when it can be sent. */
export function newUserProblem(
  input: { username: string; fullName: string; password: string; role: string },
  existing: AdminUser[],
): I18nKey | null {
  const username = input.username.trim();
  const fullName = input.fullName.trim();
  if (!fullName || fullName.length > FULL_NAME_MAX) return 'users.errFullName';
  if (!USERNAME_PATTERN.test(username)) return 'users.errUsername';
  if (existing.some((u) => u.username.toLowerCase() === username.toLowerCase())) return 'users.errTaken';
  if (!isUserRole(input.role)) return 'users.errGeneric';
  return passwordProblem(input.password);
}

export function activeAdminCount(users: AdminUser[]): number {
  return users.filter((u) => u.active && u.role === 'admin').length;
}

/**
 * Why this account's role or on/off state cannot be changed from here, or null.
 * Your own account: another administrator has to do it. The only active
 * administrator: the installation would be left without one.
 */
export function lockReason(target: AdminUser, users: AdminUser[], selfId: string | null | undefined): I18nKey | null {
  if (selfId && target.id === selfId) return 'users.errSelf';
  if (target.active && target.role === 'admin' && activeAdminCount(users) <= 1) return 'users.errLastAdmin';
  return null;
}

const ERROR_KEYS: Record<string, I18nKey> = {
  invalid_username: 'users.errUsername',
  invalid_full_name: 'users.errFullName',
  username_taken: 'users.errTaken',
  password_too_short: 'login.passwordTooShort',
  cannot_change_self: 'users.errSelf',
  use_change_password: 'users.errSelf',
  last_admin: 'users.errLastAdmin',
  user_not_found: 'users.errNotFound',
};

/** Localized sentence for a refused account request (reason code in the response's `detail`). */
export function userAdminErrorKey(code: string | null | undefined, httpStatus: number | null | undefined): I18nKey {
  if (typeof code === 'string' && ERROR_KEYS[code.trim()]) return ERROR_KEYS[code.trim()];
  if (httpStatus === null || httpStatus === undefined) return 'health.aiServerDown';
  if (httpStatus === 401) return 'health.sessionExpired';
  if (httpStatus === 403) return 'error.forbidden';
  return 'users.errGeneric';
}

/** No look-alikes (0 O, 1 l I), so it can be read out or copied from paper. */
const PASSWORD_ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789';

/**
 * A temporary password from 24 random bytes (crypto.getRandomValues in the app):
 * three groups of four, e.g. "Kp7m-Xw3d-Rt9b". Two bytes per character keep the
 * choice even. Throws when given fewer bytes rather than pad with something guessable.
 */
export function temporaryPassword(bytes: ArrayLike<number>): string {
  if (!bytes || bytes.length < 24) throw new Error('temporaryPassword needs 24 random bytes');
  let out = '';
  for (let i = 0; i < 12; i += 1) {
    const n = ((bytes[2 * i] & 0xff) << 8) | (bytes[2 * i + 1] & 0xff);
    out += PASSWORD_ALPHABET[n % PASSWORD_ALPHABET.length];
    if (i === 3 || i === 7) out += '-';
  }
  return out;
}

/** "2026-12-12" from the server's timestamp (either of its two formats), or null. */
export function dayOf(stamp: string | null | undefined): string | null {
  const m = typeof stamp === 'string' ? /^(\d{4}-\d{2}-\d{2})/.exec(stamp.trim()) : null;
  return m ? m[1] : null;
}
