import React, { useCallback, useEffect, useState } from 'react';
import { useAppStore } from '../store/appStore';
import { useT } from '../i18n';
import {
  changePassword, changePasswordErrorKey, listUsers, createUser, updateUser, resetUserPassword,
  userAdminFailure, describeApiError,
} from '../services/api';
import { isAdminRole } from '../services/adminTools';
import {
  USER_ROLES, roleLabelKey, newUserProblem, passwordProblem, lockReason, userAdminErrorKey,
  temporaryPassword, dayOf,
} from '../services/userAdmin';
import type { AdminUser } from '../services/userAdmin';

/**
 * Preferences → Accounts (v1.2.0).
 *
 * Everyone: change your own password (POST /auth/change_password, asks for the
 * current one). Administrators: the accounts of this installation — add one
 * with a temporary password, change a role, switch an account off or on, give
 * a forgotten password a temporary replacement. Accounts are never deleted:
 * a signed report keeps the account that signed it.
 *
 * The server enforces every rule (src/utils/auth.py) and ends the open
 * sessions of an account whose role, password or on/off state was changed.
 * A temporary password is shown once, here, and is never written to the console.
 */

function freshPassword(): string {
  const bytes = new Uint8Array(24);
  crypto.getRandomValues(bytes);
  return temporaryPassword(bytes);
}

export function UsersSection() {
  const { currentUser } = useAppStore();
  const t = useT();
  const admin = isAdminRole(currentUser?.role);
  return (
    <div>
      <div className="p-6 border-b border-ink-800">
        <h3 className="text-lg font-bold text-ink-100">{t('users.title')}</h3>
        <p className="text-xs text-ink-400 mt-0.5">{t('users.desc')}</p>
      </div>
      <div className="p-6 space-y-6">
        <MyAccountCard />
        {admin
          ? <AccountsCard />
          : <div className="text-[11px] text-ink-500">🔒 {t('users.adminOnly')}</div>}
      </div>
    </div>
  );
}

// ─── Your account ────────────────────────────────────────────────────────────

function MyAccountCard() {
  const { currentUser, addNotification } = useAppStore();
  const t = useT();
  const [open, setOpen] = useState(false);
  const [oldPassword, setOldPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  const close = () => {
    setOpen(false); setOldPassword(''); setNewPassword(''); setConfirm(''); setError('');
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    const problem = passwordProblem(newPassword);
    if (problem) { setError(t(problem)); return; }
    if (newPassword !== confirm) { setError(t('login.passwordsDiffer')); return; }
    if (newPassword === oldPassword) { setError(t('login.passwordUnchanged')); return; }
    setSaving(true);
    try {
      await changePassword(oldPassword, newPassword);
      addNotification({ type: 'success', title: t('users.passwordChanged'), message: '' });
      close();
    } catch (err) {
      const info = describeApiError(err);
      console.warn('change password failed:', info.code);
      setError(t(changePasswordErrorKey(err)));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="rounded-lg border border-ink-800 bg-ink-950/30 p-4">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="text-[11px] uppercase tracking-wide text-ink-500">{t('users.me')}</div>
          <div className="text-sm font-medium text-ink-100 truncate">{currentUser?.fullName || currentUser?.username}</div>
          <div className="text-xs text-ink-400">{currentUser?.username} · {t(roleLabelKey(currentUser?.role))}</div>
        </div>
        {!open && (
          <button onClick={() => setOpen(true)} className="btn-secondary flex-shrink-0">{t('users.changeMyPassword')}</button>
        )}
      </div>
      {open && (
        <form onSubmit={submit} className="mt-3 space-y-2">
          <input
            type="password" autoComplete="current-password" value={oldPassword}
            onChange={(e) => setOldPassword(e.target.value)} placeholder={t('login.currentPassword')}
            className="input-medical !py-1 !w-72 block"
          />
          <input
            type="password" autoComplete="new-password" value={newPassword}
            onChange={(e) => setNewPassword(e.target.value)} placeholder={t('login.newPassword')}
            className="input-medical !py-1 !w-72 block"
          />
          <input
            type="password" autoComplete="new-password" value={confirm}
            onChange={(e) => setConfirm(e.target.value)} placeholder={t('login.confirmPassword')}
            className="input-medical !py-1 !w-72 block"
          />
          {error && <div className="text-xs text-critical">{error}</div>}
          <div className="flex gap-2">
            <button type="submit" disabled={saving || !oldPassword || !newPassword} className="btn-primary">{t('common.save')}</button>
            <button type="button" onClick={close} className="btn-ghost">{t('common.cancel')}</button>
          </div>
        </form>
      )}
    </div>
  );
}

// ─── The installation's accounts (administrator) ─────────────────────────────

/** A temporary password just set for `username`: shown until the administrator closes it. */
interface HandOver { username: string; password: string }

/**
 * The one-time password is shown exactly once, so it must outlive this screen: Esc, a click
 * outside Preferences or another section unmounts the card, and the account would keep a
 * password nobody saw. It is held here, in memory only (never in the saved settings), for the
 * administrator who created it, until they dismiss it or the application closes.
 */
let pendingHandOver: (HandOver & { by: string }) | null = null;

function AccountsCard() {
  const { currentUser, addNotification } = useAppStore();
  const t = useT();
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [adding, setAdding] = useState(false);
  const [handOver, setHandOverState] = useState<HandOver | null>(
    pendingHandOver && pendingHandOver.by === (currentUser?.id ?? '') ? pendingHandOver : null);
  const setHandOver = (h: HandOver | null) => {
    pendingHandOver = h ? { ...h, by: currentUser?.id ?? '' } : null;
    setHandOverState(h);
  };
  /** id of the row with an open form, and which one */
  const [rowForm, setRowForm] = useState<{ id: string; kind: 'reset' | 'off' } | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      setUsers(await listUsers());
      setState('ready');
    } catch (e) {
      console.warn('GET /auth/users failed:', describeApiError(e).code);
      setState('error');
    }
  }, []);
  useEffect(() => { load(); }, [load]);

  const fail = (e: unknown) => {
    const f = userAdminFailure(e);
    console.warn('account change refused:', f.status, f.code);
    addNotification({ type: 'error', title: t('users.errGeneric'), message: t(userAdminErrorKey(f.code, f.status)) });
  };

  const run = async (work: () => Promise<void>, doneTitle: string) => {
    if (busy) return;
    setBusy(true);
    try {
      await work();
      addNotification({ type: 'success', title: doneTitle, message: '' });
      setRowForm(null);
      await load();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="flex items-center justify-between gap-4 mb-2">
        <div className="text-sm font-medium text-ink-100">{t('users.listTitle')}</div>
        {!adding && <button onClick={() => setAdding(true)} className="btn-secondary">{t('users.add')}</button>}
      </div>

      {handOver && (
        <div className="mb-3 rounded-lg border border-accent-600/40 bg-accent-600/10 p-3">
          <div className="text-xs text-ink-200">{t('users.handOver', { username: handOver.username })}</div>
          <div className="mt-1 flex items-center gap-3">
            <code className="text-base font-mono text-white select-all">{handOver.password}</code>
            <button onClick={() => setHandOver(null)} className="btn-ghost">{t('common.dismiss')}</button>
          </div>
        </div>
      )}

      {adding && (
        <AddAccountForm
          users={users}
          onCancel={() => setAdding(false)}
          onCreated={async (h) => { setAdding(false); setHandOver(h); await load(); }}
          onFail={fail}
        />
      )}

      {state === 'loading' && <div className="text-xs text-ink-500 py-3">…</div>}
      {state === 'error' && (
        <div className="text-xs text-critical py-3">
          {t('users.loadFailed')} <button onClick={load} className="underline">{t('common.retry')}</button>
        </div>
      )}

      {state === 'ready' && (
        <div className="rounded-lg border border-ink-800 divide-y divide-ink-800/70">
          {users.map((u) => {
            const lock = lockReason(u, users, currentUser?.id);
            const isSelf = u.id === currentUser?.id;
            const day = dayOf(u.lastLogin);
            return (
              <div key={u.id} className={`p-3 ${u.active ? '' : 'opacity-60'}`}>
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-ink-100 truncate">
                      {u.fullName}
                      {isSelf && <span className="ml-2 text-[10px] text-ink-500">({t('users.you')})</span>}
                    </div>
                    <div className="flex flex-wrap gap-x-2 text-xs text-ink-400">
                      <span>{u.username}</span>
                      <span className={`whitespace-nowrap ${u.active ? 'text-ink-500' : 'text-critical'}`}>· {t(u.active ? 'users.active' : 'users.off')}</span>
                      {u.mustChangePassword && <span className="whitespace-nowrap text-amber-400">· {t('users.tempBadge')}</span>}
                    </div>
                    <div className="text-[11px] text-ink-500">
                      {day ? t('users.lastLogin', { date: day }) : t('users.neverSignedIn')}
                    </div>
                  </div>
                  <div className="flex flex-shrink-0 items-center gap-1">
                    <select
                      aria-label={t('users.role')}
                      value={u.role}
                      disabled={busy || !!lock || !u.active}
                      title={lock ? t(lock) : undefined}
                      onChange={(e) => run(() => updateUser(u.id, { role: e.target.value }), t('users.roleChanged'))}
                      className="input-medical !py-1 !w-44"
                    >
                      {USER_ROLES.map((r) => <option key={r} value={r}>{t(roleLabelKey(r))}</option>)}
                      {!USER_ROLES.includes(u.role as typeof USER_ROLES[number]) && <option value={u.role}>{u.role}</option>}
                    </select>
                    {!isSelf && (
                      <button
                        disabled={busy}
                        onClick={() => setRowForm({ id: u.id, kind: 'reset' })}
                        className="btn-ghost"
                      >{t('users.resetPassword')}</button>
                    )}
                    {u.active ? (
                      <button
                        disabled={busy || !!lock}
                        title={lock ? t(lock) : undefined}
                        onClick={() => setRowForm({ id: u.id, kind: 'off' })}
                        className="btn-ghost"
                      >{t('users.switchOff')}</button>
                    ) : (
                      <button
                        disabled={busy}
                        onClick={() => run(() => updateUser(u.id, { active: true }), t('users.switchedOn'))}
                        className="btn-ghost"
                      >{t('users.switchOn')}</button>
                    )}
                  </div>
                </div>

                {rowForm?.id === u.id && rowForm.kind === 'off' && (
                  <div className="mt-2 flex items-center justify-between gap-3 rounded-md bg-ink-900/60 p-2">
                    <div className="text-xs text-ink-200">{t('users.confirmOff', { username: u.username })}</div>
                    <div className="flex gap-2 flex-shrink-0">
                      <button
                        disabled={busy}
                        onClick={() => run(() => updateUser(u.id, { active: false }), t('users.switchedOff'))}
                        className="btn-danger"
                      >{t('users.switchOff')}</button>
                      <button onClick={() => setRowForm(null)} className="btn-ghost">{t('common.cancel')}</button>
                    </div>
                  </div>
                )}

                {rowForm?.id === u.id && rowForm.kind === 'reset' && (
                  <ResetPasswordForm
                    busy={busy}
                    onCancel={() => setRowForm(null)}
                    onSubmit={(password, mustChange) => run(async () => {
                      await resetUserPassword(u.id, password, mustChange);
                      setHandOver({ username: u.username, password });
                    }, t('users.resetDone'))}
                  />
                )}
              </div>
            );
          })}
        </div>
      )}

      <p className="text-[11px] text-ink-500 mt-3">{t('users.neverDeleted')}</p>
    </div>
  );
}

function TempPasswordField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const t = useT();
  return (
    <div className="flex items-center gap-2">
      <input
        type="text" autoComplete="off" spellCheck={false} value={value}
        onChange={(e) => onChange(e.target.value)} placeholder={t('users.tempPassword')}
        aria-label={t('users.tempPassword')}
        className="input-medical !py-1 !w-56 font-mono"
      />
      <button type="button" onClick={() => onChange(freshPassword())} className="btn-ghost">{t('users.generate')}</button>
    </div>
  );
}

function MustChangeBox({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  const t = useT();
  return (
    <label className="flex items-start gap-2 text-xs text-ink-200">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="mt-0.5" />
      <span>
        {t('users.mustChange')}
        <span className="block text-[11px] text-ink-500">{t('users.mustChangeHint')}</span>
      </span>
    </label>
  );
}

function ResetPasswordForm({ busy, onCancel, onSubmit }: {
  busy: boolean;
  onCancel: () => void;
  onSubmit: (password: string, mustChange: boolean) => void;
}) {
  const t = useT();
  const [password, setPassword] = useState(freshPassword);
  const [mustChange, setMustChange] = useState(true);
  const [error, setError] = useState('');
  return (
    <form
      className="mt-2 space-y-2 rounded-md bg-ink-900/60 p-2"
      onSubmit={(e) => {
        e.preventDefault();
        const problem = passwordProblem(password);
        if (problem) { setError(t(problem)); return; }
        setError('');
        onSubmit(password, mustChange);
      }}
    >
      <TempPasswordField value={password} onChange={setPassword} />
      <MustChangeBox checked={mustChange} onChange={setMustChange} />
      {error && <div className="text-xs text-critical">{error}</div>}
      <div className="flex gap-2">
        <button type="submit" disabled={busy} className="btn-primary">{t('users.resetPassword')}</button>
        <button type="button" onClick={onCancel} className="btn-ghost">{t('common.cancel')}</button>
      </div>
    </form>
  );
}

function AddAccountForm({ users, onCancel, onCreated, onFail }: {
  users: AdminUser[];
  onCancel: () => void;
  onCreated: (h: HandOver) => Promise<void>;
  onFail: (e: unknown) => void;
}) {
  const { addNotification } = useAppStore();
  const t = useT();
  const [fullName, setFullName] = useState('');
  const [username, setUsername] = useState('');
  const [role, setRole] = useState<string>(USER_ROLES[0]);
  const [password, setPassword] = useState(freshPassword);
  const [mustChange, setMustChange] = useState(true);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const input = { username: username.trim(), fullName: fullName.trim(), role, password };
    const problem = newUserProblem(input, users);
    if (problem) { setError(t(problem)); return; }
    setError('');
    setSaving(true);
    try {
      await createUser({ ...input, mustChangePassword: mustChange });
      addNotification({ type: 'success', title: t('users.created'), message: '' });
      await onCreated({ username: input.username, password });
    } catch (err) {
      onFail(err);
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={submit} className="mb-3 space-y-2 rounded-lg border border-ink-800 bg-ink-950/30 p-4">
      <div className="flex flex-wrap gap-2">
        <input
          type="text" value={fullName} onChange={(e) => setFullName(e.target.value)}
          placeholder={t('users.fullNamePlaceholder')} aria-label={t('users.fullName')}
          className="input-medical !py-1 !w-64"
        />
        <input
          type="text" autoComplete="off" spellCheck={false} value={username}
          onChange={(e) => setUsername(e.target.value)}
          placeholder={t('users.username')} aria-label={t('users.username')} title={t('users.usernameHint')}
          className="input-medical !py-1 !w-44"
        />
        <select
          value={role} onChange={(e) => setRole(e.target.value)} aria-label={t('users.role')}
          className="input-medical !py-1 !w-48"
        >
          {USER_ROLES.map((r) => <option key={r} value={r}>{t(roleLabelKey(r))}</option>)}
        </select>
      </div>
      <div className="text-[11px] text-ink-500">{t('users.usernameHint')}</div>
      <div className="text-[11px] text-ink-500">{t('users.roleHint')}</div>
      <TempPasswordField value={password} onChange={setPassword} />
      <MustChangeBox checked={mustChange} onChange={setMustChange} />
      {error && <div className="text-xs text-critical">{error}</div>}
      <div className="flex gap-2">
        <button type="submit" disabled={saving} className="btn-primary">{t('users.create')}</button>
        <button type="button" onClick={onCancel} className="btn-ghost">{t('common.cancel')}</button>
      </div>
    </form>
  );
}
