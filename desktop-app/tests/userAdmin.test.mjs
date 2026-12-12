/**
 * Unit tests for src/services/userAdmin.ts — the pure logic behind
 * Preferences → Accounts (v1.2.0) — and for its wiring into the app.
 *
 * Run: cd desktop-app && npm test
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTs, i18nKeys, readText } from './_loadTs.mjs';

const m = await loadTs('src/services/userAdmin.ts');
const LANGS = ['en', 'ru', 'uz'];
const KEYS = Object.fromEntries(LANGS.map((l) => [l, i18nKeys(l)]));

const row = (over = {}) => ({
  id: 'u1', username: 'ivanova', full_name: 'Dr. A. Ivanova', role: 'radiologist',
  created_at: '2031-01-05 09:00:00', last_login: '2031-01-06T08:12:44.120000',
  must_change_password: false, is_active: true, ...over,
});
const user = (over = {}) => m.mapAdminUser(row(over));

test('a row of GET /auth/users becomes an account, and never carries a password', () => {
  const u = user();
  assert.deepEqual(u, {
    id: 'u1', username: 'ivanova', fullName: 'Dr. A. Ivanova', role: 'radiologist', active: true,
    mustChangePassword: false, createdAt: '2031-01-05 09:00:00', lastLogin: '2031-01-06T08:12:44.120000',
  });
  assert.equal(user({ is_active: 0 }).active, false);
  assert.equal(user({ must_change_password: 1 }).mustChangePassword, true);
  assert.equal(user({ last_login: null }).lastLogin, null);
  assert.equal(user({ full_name: '' }).fullName, 'ivanova');
  assert.equal(Object.keys(m.mapAdminUser({ ...row(), password_hash: 'x' })).includes('password_hash'), false);
});

test('a server older than v1.2.0 sends no is_active: its accounts count as active', () => {
  const old = { ...row() };
  delete old.is_active;
  assert.equal(m.mapAdminUser(old).active, true);
});

test('a body that is not a list of accounts is refused as a whole', () => {
  assert.equal(m.mapAdminUsers({ users: [] }), null);
  assert.equal(m.mapAdminUsers(null), null);
  assert.equal(m.mapAdminUsers([row(), { username: 'no-id' }]), null);
  assert.equal(m.mapAdminUsers([row(), 'text']), null);
  assert.deepEqual(m.mapAdminUsers([]), []);
  assert.equal(m.mapAdminUsers([row(), row({ id: 'u2', username: 'karimov' })]).length, 2);
});

test('a new account is checked in the order the form shows its fields', () => {
  const existing = [user()];
  const ok = { fullName: 'Dr. B. Karimov', username: 'karimov', role: 'radiologist', password: 'Kp7m-Xw3d-Rt9b' };
  assert.equal(m.newUserProblem(ok, existing), null);
  assert.equal(m.newUserProblem({ ...ok, fullName: '   ' }, existing), 'users.errFullName');
  assert.equal(m.newUserProblem({ ...ok, fullName: 'x'.repeat(81) }, existing), 'users.errFullName');
  assert.equal(m.newUserProblem({ ...ok, fullName: 'x'.repeat(80) }, existing), null);
  for (const bad of ['ab', 'has space', '-dash', 'доктор', 'x'.repeat(33), '']) {
    assert.equal(m.newUserProblem({ ...ok, username: bad }, existing), 'users.errUsername', bad);
  }
  for (const good of ['abc', 'a.b-c_d', '9lives', 'x'.repeat(32), '  karimov  ']) {
    assert.equal(m.newUserProblem({ ...ok, username: good }, existing), null, good);
  }
  assert.equal(m.newUserProblem({ ...ok, username: 'IVANOVA' }, existing), 'users.errTaken');
  assert.equal(m.newUserProblem({ ...ok, role: 'superuser' }, existing), 'users.errGeneric');
  assert.equal(m.newUserProblem({ ...ok, password: '1234567' }, existing), 'login.passwordTooShort');
  assert.equal(m.passwordProblem('12345678'), null);
});

test('the client rules are the server rules (src/utils/auth.py)', () => {
  const py = readText('../src/utils/auth.py');
  assert.match(py, new RegExp(`MIN_PASSWORD_LENGTH = ${m.MIN_PASSWORD_LENGTH}\\b`));
  assert.match(py, new RegExp(`FULL_NAME_MAX = ${m.FULL_NAME_MAX}\\b`));
  assert.ok(py.includes(`USERNAME_RE = re.compile(r"${m.USERNAME_PATTERN.source}")`), 'sign-in name pattern differs');
  const roles = /ROLES = \(([^)]*)\)/.exec(py)[1].split(',').map((s) => s.trim().replace(/"/g, '')).filter(Boolean);
  assert.deepEqual([...m.USER_ROLES].sort(), roles.sort());
});

test('your own account and the only active administrator are locked', () => {
  const boss = user({ id: 'a1', username: 'boss', role: 'admin' });
  const second = user({ id: 'a2', username: 'second', role: 'admin' });
  const doctor = user();
  assert.equal(m.lockReason(boss, [boss, doctor], 'a1'), 'users.errSelf');
  assert.equal(m.lockReason(boss, [boss, doctor], 'someone'), 'users.errLastAdmin');
  assert.equal(m.lockReason(boss, [boss, second, doctor], 'a2'), null);
  assert.equal(m.lockReason(doctor, [boss, doctor], 'a1'), null);
  const off = { ...second, active: false };
  assert.equal(m.activeAdminCount([boss, off, doctor]), 1);
  assert.equal(m.lockReason(boss, [boss, off], 'someone'), 'users.errLastAdmin');
  assert.equal(m.lockReason(off, [boss, off], 'a1'), null);        // switching it back on is always allowed
});

test('every refusal of the server has a sentence in all three languages', () => {
  const codes = ['invalid_username', 'invalid_full_name', 'username_taken', 'password_too_short',
    'cannot_change_self', 'use_change_password', 'last_admin', 'user_not_found'];
  const routes = readText('../src/inference/auth_routes.py') + readText('../src/utils/auth.py');
  for (const code of codes) {
    assert.ok(routes.includes(`"${code}"`), `${code} is not a server reason code`);
    const key = m.userAdminErrorKey(code, 400);
    assert.notEqual(key, 'users.errGeneric', code);
    for (const l of LANGS) assert.ok(KEYS[l].has(key), `${l}: ${key}`);
  }
  assert.equal(m.userAdminErrorKey(' last_admin ', 409), 'users.errLastAdmin');
  assert.equal(m.userAdminErrorKey(null, null), 'health.aiServerDown');
  assert.equal(m.userAdminErrorKey('Invalid or expired token', 401), 'health.sessionExpired');
  assert.equal(m.userAdminErrorKey('Admin privileges required', 403), 'error.forbidden');
  assert.equal(m.userAdminErrorKey('something new', 500), 'users.errGeneric');
  for (const key of ['health.aiServerDown', 'health.sessionExpired', 'error.forbidden', 'users.errGeneric']) {
    for (const l of LANGS) assert.ok(KEYS[l].has(key), `${l}: ${key}`);
  }
});

test('role names are translated, and an unknown role is shown as unknown', () => {
  for (const role of m.USER_ROLES) {
    const key = m.roleLabelKey(role);
    assert.match(key, /^role\./);                                   // the names the top bar already shows
    for (const l of LANGS) assert.ok(KEYS[l].has(key), `${l}: ${key}`);
  }
  assert.equal(m.roleLabelKey('superuser'), 'users.roleUnknown');
  assert.equal(m.roleLabelKey(undefined), 'users.roleUnknown');
  assert.equal(m.USER_ROLES[0], 'radiologist');                       // the everyday role is the default
});

test('a temporary password is long enough, readable and uses every random byte', () => {
  const bytes = Uint8Array.from({ length: 24 }, (_, i) => (i * 37 + 11) & 0xff);
  const pw = m.temporaryPassword(bytes);
  assert.match(pw, /^[A-HJ-NP-Za-hj-km-z2-9]{4}-[A-HJ-NP-Za-hj-km-z2-9]{4}-[A-HJ-NP-Za-hj-km-z2-9]{4}$/);
  assert.equal(m.passwordProblem(pw), null);
  assert.doesNotMatch(pw, /[0O1lI]/);
  assert.equal(m.temporaryPassword(bytes), pw);                       // same bytes, same password
  for (let i = 0; i < 24; i += 1) {
    const other = Uint8Array.from(bytes);
    other[i] = (other[i] + 1) & 0xff;
    assert.notEqual(m.temporaryPassword(other), pw, `byte ${i} is ignored`);
  }
  assert.throws(() => m.temporaryPassword(new Uint8Array(23)));
  assert.throws(() => m.temporaryPassword(null));
});

test('dates of the server are shown as a day', () => {
  assert.equal(m.dayOf('2031-01-06T08:12:44.120000'), '2031-01-06');
  assert.equal(m.dayOf('2031-01-05 09:00:00'), '2031-01-05');
  assert.equal(m.dayOf(null), null);
  assert.equal(m.dayOf('yesterday'), null);
});

test('the Accounts section is wired into Preferences, the API client and the login screen', () => {
  const modal = readText('src/components/SettingsModal.tsx');
  assert.match(modal, /\{ id: 'users', labelKey: 'settings\.users'/);
  assert.match(modal, /section === 'users' && <UsersSection \/>/);

  const api = readText('src/services/api.ts');
  assert.match(api, /inferenceAPI\.get\('\/auth\/users'\)/);
  assert.match(api, /inferenceAPI\.post\('\/auth\/register', input\)/);
  assert.match(api, /inferenceAPI\.put\(`\/auth\/users\/\$\{encodeURIComponent\(id\)\}`/);
  assert.match(api, /\/reset_password`/);

  const login = readText('src/components/LoginScreen.tsx');
  assert.match(login, /account_disabled[\s\S]{0,80}login\.accountDisabled/);
  assert.match(login, /too_many_attempts[\s\S]{0,80}login\.tooManyAttempts/);

  const screen = readText('src/components/UsersAdmin.tsx');
  assert.match(screen, /crypto\.getRandomValues/);
  assert.doesNotMatch(screen, /Math\.random/);
  // a temporary password is shown once on the screen and never written to the console
  const logged = screen.split('\n').filter((l) => /console\.(log|warn|error|info|debug)\(/.test(l));
  assert.ok(logged.length >= 3);
  for (const line of logged) {
    assert.doesNotMatch(line, /password\b(?! failed)/i, line.trim());
  }
});

test('every text of the Accounts screen exists in English, Russian and Uzbek', () => {
  const used = new Set();
  for (const file of ['src/components/UsersAdmin.tsx', 'src/services/userAdmin.ts']) {
    for (const hit of readText(file).matchAll(/'((?:users|login|common|health|error|settings|role)\.[A-Za-z]+)'/g)) used.add(hit[1]);
  }
  assert.ok(used.size > 40, `only ${used.size} keys found`);
  for (const key of used) for (const l of LANGS) assert.ok(KEYS[l].has(key), `${l}: ${key}`);
  const mine = [...KEYS.en].filter((k) => k.startsWith('users.'));
  for (const key of mine) assert.ok(used.has(key), `unused text: ${key}`);
});
