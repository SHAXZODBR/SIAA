const { app, BrowserWindow, ipcMain, dialog, shell } = require('electron');
const path = require('path');
const fs = require('fs');
const os = require('os');
const crypto = require('crypto');
const { spawn } = require('child_process');
const adminIpc = require('./adminIpc');

let mainWindow;
let inferenceProcess = null;

// Single instance lock
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
}

// ===== Main-process UI strings (RU default · UZ Latin · EN) =====
// Native dialogs (file pickers, backend crash boxes) are shown by the main
// process, outside React, so they carry their own tiny dictionary. The renderer
// pushes settings.language through the 'set-language' IPC whenever it changes;
// until then Russian — the product default — is used. Keep entries short and
// professional; {name} placeholders are filled by msg().
const UI_LANGS = ['ru', 'uz', 'en'];
let uiLang = 'ru';

const MESSAGES = {
  en: {
    ok: 'OK',
    openDicomTitle: 'Open DICOM files',
    openFolderTitle: 'Open DICOM folder',
    dicomFiles: 'DICOM files',
    allFiles: 'All files',
    savePdfTitle: 'Save report PDF',
    pdfFiles: 'PDF',
    backendNotFoundTitle: 'AI server not found',
    backendNotFoundBody: 'The Sentinel inference server was not found in this install. Reinstall the full package or start the server manually.',
    backendStartFailedTitle: 'AI server failed to start',
    backendStoppedTitle: 'AI server stopped',
    backendStoppedBody: 'The Sentinel inference server stopped {n} times in a row ({reason}) and will not be restarted automatically.',
    backendStoppedDetail: 'Log file: {log}\n\nContact IT support. Analysis is unavailable until the server is running again.',
    backendRestartingTitle: 'AI server restarting',
    backendRestartingBody: 'The Sentinel inference server stopped unexpectedly ({reason}). Restarting in {seconds} s (attempt {attempt} of {max}).',
    logFile: 'Log file: {log}',
    exitCode: 'exit code {code}',
    signal: 'signal {signal}',
    importBundleTitle: 'Select the model bundle',
    modelBundleFiles: 'Model bundle (.zip)',
    saveDiagnosticsTitle: 'Save diagnostics for support',
    zipFiles: 'ZIP archives',
    savePilotLogTitle: 'Save the pilot log',
    csvFiles: 'CSV tables',
  },
  ru: {
    ok: 'ОК',
    openDicomTitle: 'Открыть файлы DICOM',
    openFolderTitle: 'Открыть папку DICOM',
    dicomFiles: 'Файлы DICOM',
    allFiles: 'Все файлы',
    savePdfTitle: 'Сохранить отчёт PDF',
    pdfFiles: 'PDF',
    backendNotFoundTitle: 'Сервер ИИ не найден',
    backendNotFoundBody: 'Сервер анализа Sentinel не найден в этой установке. Переустановите полный пакет или запустите сервер вручную.',
    backendStartFailedTitle: 'Не удалось запустить сервер ИИ',
    backendStoppedTitle: 'Сервер ИИ остановлен',
    backendStoppedBody: 'Сервер анализа Sentinel остановился {n} раз подряд ({reason}) и не будет перезапущен автоматически.',
    backendStoppedDetail: 'Файл журнала: {log}\n\nОбратитесь в ИТ-поддержку. Анализ недоступен, пока сервер не запущен.',
    backendRestartingTitle: 'Перезапуск сервера ИИ',
    backendRestartingBody: 'Сервер анализа Sentinel неожиданно остановился ({reason}). Перезапуск через {seconds} с (попытка {attempt} из {max}).',
    logFile: 'Файл журнала: {log}',
    exitCode: 'код выхода {code}',
    signal: 'сигнал {signal}',
    importBundleTitle: 'Выберите пакет модели',
    modelBundleFiles: 'Пакет модели (.zip)',
    saveDiagnosticsTitle: 'Сохранить диагностику для поддержки',
    zipFiles: 'Архивы ZIP',
    savePilotLogTitle: 'Сохранить журнал пилота',
    csvFiles: 'Таблицы CSV',
  },
  uz: {
    ok: 'OK',
    openDicomTitle: 'DICOM fayllarini ochish',
    openFolderTitle: 'DICOM papkasini ochish',
    dicomFiles: 'DICOM fayllari',
    allFiles: 'Barcha fayllar',
    savePdfTitle: 'Hisobot PDF faylini saqlash',
    pdfFiles: 'PDF',
    backendNotFoundTitle: 'AI serveri topilmadi',
    backendNotFoundBody: 'Sentinel tahlil serveri ushbu o‘rnatishda topilmadi. To‘liq paketni qayta o‘rnating yoki serverni qo‘lda ishga tushiring.',
    backendStartFailedTitle: 'AI serverini ishga tushirib bo‘lmadi',
    backendStoppedTitle: 'AI serveri to‘xtadi',
    backendStoppedBody: 'Sentinel tahlil serveri ketma-ket {n} marta to‘xtadi ({reason}) va avtomatik qayta ishga tushirilmaydi.',
    backendStoppedDetail: 'Jurnal fayli: {log}\n\nIT xizmatiga murojaat qiling. Server ishga tushguncha tahlil mavjud emas.',
    backendRestartingTitle: 'AI serveri qayta ishga tushirilmoqda',
    backendRestartingBody: 'Sentinel tahlil serveri kutilmaganda to‘xtadi ({reason}). {seconds} soniyadan so‘ng qayta ishga tushiriladi ({attempt}/{max} urinish).',
    logFile: 'Jurnal fayli: {log}',
    exitCode: 'chiqish kodi {code}',
    signal: 'signal {signal}',
    importBundleTitle: 'Model paketini tanlang',
    modelBundleFiles: 'Model paketi (.zip)',
    saveDiagnosticsTitle: 'Qo‘llab-quvvatlash uchun diagnostikani saqlash',
    zipFiles: 'ZIP arxivlari',
    savePilotLogTitle: 'Pilot jurnalini saqlash',
    csvFiles: 'CSV jadvallari',
  },
};

function msg(key, params) {
  const dict = MESSAGES[uiLang] || MESSAGES.ru;
  const raw = dict[key] ?? MESSAGES.en[key] ?? key;
  if (!params) return raw;
  return raw.replace(/\{(\w+)\}/g, (m, name) =>
    Object.prototype.hasOwnProperty.call(params, name) ? String(params[name]) : m);
}

// Renderer → main: settings.language changed (also sent once on startup).
ipcMain.on('set-language', (_, lang) => {
  if (UI_LANGS.includes(lang)) uiLang = lang;
});

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1600,
    height: 1000,
    minWidth: 1200,
    minHeight: 800,
    title: 'Sentinel Medical AI',
    backgroundColor: '#0f172a',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js'),
    },
    show: false,
  });

  // Load React app
  const isDev = !app.isPackaged;
  if (isDev) {
    mainWindow.loadURL('http://localhost:5173');
    mainWindow.webContents.openDevTools({ mode: 'detach' });
  } else {
    mainWindow.loadFile(path.join(__dirname, '..', 'dist', 'index.html'));
  }

  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
    mainWindow.maximize();
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

// ===== IPC Handlers =====

// Open DICOM file dialog
ipcMain.handle('open-dicom-file', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    title: msg('openDicomTitle'),
    filters: [
      { name: msg('dicomFiles'), extensions: ['dcm', 'dicom'] },
      { name: msg('allFiles'), extensions: ['*'] },
    ],
    properties: ['openFile', 'multiSelections'],
  });
  return result.filePaths;
});

// Open folder dialog
ipcMain.handle('open-dicom-folder', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    title: msg('openFolderTitle'),
    properties: ['openDirectory'],
  });
  return result.filePaths[0] || null;
});

// Get app info
ipcMain.handle('get-app-info', () => ({
  version: app.getVersion(),
  name: app.getName(),
  platform: process.platform,
  arch: process.arch,
}));

// ===== PDF EXPORT — Native Chromium rendering (full Unicode support) =====
// Renders an HTML string to a PDF using Chromium's printToPDF.
// This solves the Cyrillic/Uzbek garbled-text problem that jsPDF has.
ipcMain.handle('export-pdf', async (_, { html, filename, suggestedDir }) => {
  try {
    // Create a hidden BrowserWindow to render the HTML
    const pdfWin = new BrowserWindow({
      show: false,
      webPreferences: { offscreen: true, sandbox: true },
    });

    // Load the HTML as a data URL (no temp file needed)
    const dataUrl = 'data:text/html;charset=utf-8,' + encodeURIComponent(html);
    await pdfWin.loadURL(dataUrl);

    // Wait for fonts/images to settle
    await new Promise((r) => setTimeout(r, 250));

    const pdfBuffer = await pdfWin.webContents.printToPDF({
      pageSize: 'A4',
      printBackground: true,
      margins: { marginType: 'custom', top: 0.5, bottom: 0.5, left: 0.5, right: 0.5 },
    });

    pdfWin.destroy();

    // Ask user where to save
    const defaultPath = path.join(
      suggestedDir || app.getPath('downloads'),
      filename || `report_${Date.now()}.pdf`
    );
    const saveResult = await dialog.showSaveDialog(mainWindow, {
      title: msg('savePdfTitle'),
      defaultPath,
      filters: [{ name: msg('pdfFiles'), extensions: ['pdf'] }],
    });

    if (saveResult.canceled || !saveResult.filePath) {
      return { success: false, canceled: true };
    }

    fs.writeFileSync(saveResult.filePath, pdfBuffer);

    // Reveal in OS file manager
    shell.showItemInFolder(saveResult.filePath);

    return { success: true, filePath: saveResult.filePath };
  } catch (e) {
    console.error('PDF export failed:', e);
    return { success: false, error: e.message };
  }
});

// ===== LICENSE / MACHINE BINDING =====
// Returns a stable machine fingerprint used to validate the license.
// Combines hardware identifiers so the license can't be moved between machines.
ipcMain.handle('get-machine-id', () => {
  const networkInterfaces = os.networkInterfaces();
  const macs = [];
  for (const name of Object.keys(networkInterfaces)) {
    for (const net of networkInterfaces[name]) {
      if (!net.internal && net.mac && net.mac !== '00:00:00:00:00:00') {
        macs.push(net.mac);
      }
    }
  }
  macs.sort();

  const fingerprint = [
    os.hostname(),
    os.platform(),
    os.arch(),
    os.cpus()[0]?.model || 'cpu-unknown',
    String(os.totalmem()),
    macs.join(','),
  ].join('|');

  return crypto.createHash('sha256').update(fingerprint).digest('hex');
});

// Read license file from app data directory
ipcMain.handle('read-license', async () => {
  try {
    const licensePath = path.join(app.getPath('userData'), 'license.dat');
    if (!fs.existsSync(licensePath)) return null;
    return fs.readFileSync(licensePath, 'utf8');
  } catch {
    return null;
  }
});

// Write license file (after activation)
// Lets the renderer hand an exported (signed) PDF back to the server so it can be
// filed to PACS as a DICOM Encapsulated PDF. Only .pdf files are readable.
ipcMain.handle('read-file-base64', async (_, filePath) => {
  try {
    const p = String(filePath || '');
    if (!p || !p.toLowerCase().endsWith('.pdf') || !fs.existsSync(p)) return null;
    return fs.readFileSync(p).toString('base64');
  } catch (e) {
    console.error('read-file-base64 failed:', e);
    return null;
  }
});

ipcMain.handle('write-license', async (_, licenseData) => {
  try {
    const licensePath = path.join(app.getPath('userData'), 'license.dat');
    fs.writeFileSync(licensePath, licenseData, 'utf8');
    return { success: true };
  } catch (e) {
    return { success: false, error: e.message };
  }
});

// ===== Administration: model bundle import, diagnostics export, pilot log export =====
// All handlers resolve {ok:true, path} or {ok:false, canceled?|error, detail}
// and never throw into the renderer; reason codes come from adminIpc.js.

// DATA_DIR of the backend this shell started = SENTINEL_DATA_DIR = userData.
// In dev the developer runs the server by hand with its own DATA_DIR, so the
// renderer may pass /health data_dir as a hint; a packaged app ignores it.
function adminDataDir(hint) {
  const own = app.getPath('userData');
  if (app.isPackaged || typeof hint !== 'string' || !path.isAbsolute(hint)) return own;
  try { return fs.statSync(hint).isDirectory() ? hint : own; } catch { return own; }
}

ipcMain.handle('model-bundle:import', async (_, opts) => {
  try {
    const picked = await dialog.showOpenDialog(mainWindow, {
      title: msg('importBundleTitle'),
      filters: [{ name: msg('modelBundleFiles'), extensions: ['zip'] }],
      properties: ['openFile'],
    });
    if (picked.canceled || !picked.filePaths || !picked.filePaths.length) return { ok: false, canceled: true };
    const res = await adminIpc.stageModelBundle(picked.filePaths[0], adminDataDir(opts && opts.dataDirHint));
    logBackend(res.ok
      ? `model bundle staged for import: ${res.path} (${res.bytes} bytes)`
      : `model bundle staging failed: ${res.error}${res.detail ? ` (${res.detail})` : ''}`);
    return res;
  } catch (e) {
    logBackend(`model-bundle:import failed: ${e}`);
    return { ok: false, error: 'internal_error', detail: String((e && e.message) || e) };
  }
});

ipcMain.handle('diagnostics:save', async (_, payload) => {
  try {
    const checked = adminIpc.validateDiagnosticsPayload(payload && payload.bytes);
    if (!checked.ok) return checked;
    const name = adminIpc.safeFileName(payload && payload.suggestedName, '.zip') || 'sentinel-diagnostics.zip';
    const save = await dialog.showSaveDialog(mainWindow, {
      title: msg('saveDiagnosticsTitle'),
      defaultPath: path.join(app.getPath('downloads'), name),
      filters: [{ name: msg('zipFiles'), extensions: ['zip'] }],
    });
    if (save.canceled || !save.filePath) return { ok: false, canceled: true };
    const res = await adminIpc.writeDiagnostics(save.filePath, checked.buffer);
    logBackend(res.ok ? `diagnostics saved: ${res.path} (${res.bytes} bytes)` : `diagnostics save failed: ${res.error}`);
    if (res.ok) shell.showItemInFolder(res.path);
    return res.ok ? { ok: true, path: res.path, bytes: res.bytes } : res;
  } catch (e) {
    logBackend(`diagnostics:save failed: ${e}`);
    return { ok: false, error: 'internal_error', detail: String((e && e.message) || e) };
  }
});

ipcMain.handle('pilot-log:save', async (_, payload) => {
  try {
    const checked = adminIpc.validatePilotLogPayload(payload && payload.bytes);
    if (!checked.ok) return checked;
    const name = adminIpc.safeFileName(payload && payload.suggestedName, '.csv') || 'sentinel-pilot-log.csv';
    const save = await dialog.showSaveDialog(mainWindow, {
      title: msg('savePilotLogTitle'),
      defaultPath: path.join(app.getPath('downloads'), name),
      filters: [{ name: msg('csvFiles'), extensions: ['csv'] }],
    });
    if (save.canceled || !save.filePath) return { ok: false, canceled: true };
    const res = await adminIpc.writePilotLog(save.filePath, checked.buffer);
    logBackend(res.ok ? `pilot log saved: ${res.path} (${res.bytes} bytes)` : `pilot log save failed: ${res.error}`);
    if (res.ok) shell.showItemInFolder(res.path);
    return res.ok ? { ok: true, path: res.path, bytes: res.bytes } : res;
  } catch (e) {
    logBackend(`pilot-log:save failed: ${e}`);
    return { ok: false, error: 'internal_error', detail: String((e && e.message) || e) };
  }
});

// ===== Documentation =====
// A packaged build may ship a docs/ folder next to the backend
// (electron-builder extraResources); in dev the repo root is used. When no
// folder exists the renderer falls back to its in-app quick guide.
function docsDir() {
  const candidates = [
    path.join(process.resourcesPath || '', 'docs'),
    path.join(__dirname, '..', '..', 'docs'),
  ];
  return candidates.find((p) => { try { return p && fs.statSync(p).isDirectory(); } catch { return false; } }) || null;
}

ipcMain.handle('open-docs', async () => {
  const dir = docsDir();
  if (!dir) return { opened: false, path: null };
  try {
    const err = await shell.openPath(dir);
    if (err) return { opened: false, path: dir, error: err };
    return { opened: true, path: dir };
  } catch (e) {
    return { opened: false, path: dir, error: String(e) };
  }
});

// ===== Server-side machine fingerprint =====
// Licenses are bound to the fingerprint computed by the Python server
// (src/utils/license.py::get_machine_id), which is NOT the same recipe as
// 'get-machine-id' above. The setup wizard therefore asks the server's own
// CLI for it, so the value the clinic sends to the vendor is the one that
// verify_license() will compare against.
// A packaged install may ship the backend as a PyInstaller bundle
// (resources/backend/sentinel-backend/sentinel-backend[.exe]) instead of Python
// sources + venv. Built by packaging/build_backend.sh from packaging/sentinel_backend.spec.
function frozenBackendExe() {
  const resourcesPath = process.resourcesPath || path.join(__dirname, '..');
  const exe = path.join(resourcesPath, 'backend', 'sentinel-backend',
    process.platform === 'win32' ? 'sentinel-backend.exe' : 'sentinel-backend');
  try { return fs.existsSync(exe) ? exe : null; } catch { return null; }
}

function bundledModelsDir() {
  const resourcesPath = process.resourcesPath || path.join(__dirname, '..');
  return path.join(resourcesPath, 'backend', 'models');
}

function backendPaths() {
  const resourcesPath = process.resourcesPath || path.join(__dirname, '..');
  const packagedDir = path.join(resourcesPath, 'backend');
  const devDir = path.join(__dirname, '..', '..');
  const backendDir = fs.existsSync(path.join(packagedDir, 'src', 'utils', 'license.py')) ? packagedDir
    : fs.existsSync(path.join(devDir, 'src', 'utils', 'license.py')) ? devDir : null;
  if (!backendDir) {
    const fx = frozenBackendExe();
    return fx ? { backendDir: path.dirname(fx), pythonExe: null, frozenExe: fx } : null;
  }
  const candidates = [
    path.join(backendDir, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'),
    process.env.SENTINEL_PYTHON || '',
    process.platform === 'win32' ? 'python.exe' : 'python3',
  ].filter(Boolean);
  const pythonExe = candidates.find((p) => { try { return fs.existsSync(p); } catch { return false; } }) || candidates[candidates.length - 1];
  return { backendDir, pythonExe };
}

ipcMain.handle('get-server-fingerprint', () => new Promise((resolve) => {
  const bp = backendPaths();
  if (!bp) return resolve({ fingerprint: null, error: 'backend not found' });
  let out = '';
  let done = false;
  const finish = (result) => { if (!done) { done = true; resolve(result); } };
  try {
    const fpCmd = bp.frozenExe || bp.pythonExe;
    const fpArgs = bp.frozenExe ? ['--print-fingerprint'] : ['-m', 'src.utils.license', 'fingerprint'];
    const child = spawn(fpCmd, fpArgs, {
      cwd: bp.backendDir,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const timer = setTimeout(() => { try { child.kill(); } catch {} finish({ fingerprint: null, error: 'timeout' }); }, 15000);
    child.stdout.on('data', (d) => { out += String(d); });
    child.stderr.on('data', (d) => { out += String(d); });
    child.on('error', (err) => { clearTimeout(timer); finish({ fingerprint: null, error: String(err) }); });
    child.on('exit', () => {
      clearTimeout(timer);
      const m = out.match(/\b([0-9a-f]{64})\b/);
      finish(m ? { fingerprint: m[1], error: null } : { fingerprint: null, error: out.trim().slice(0, 400) || 'no output' });
    });
  } catch (e) {
    finish({ fingerprint: null, error: String(e) });
  }
}));

// ===== Backend lifecycle =====
// In a packaged build the desktop app launches the inference server itself so
// the user doesn't have to start Python/Ollama by hand. In dev we assume the
// developer ran `python run_server.py` already.
//
// - SENTINEL_DATA_DIR points the server's DB / audit log / license / logs at
//   the per-user app-data folder (writable, survives reinstall).
// - SENTINEL_REQUIRE_AUTH=1 keeps login mandatory in every packaged build.
// - stdout/stderr are appended to <userData>/logs/backend.log for IT support.
// - An unexpected exit is reported to the doctor and the server is restarted
//   up to MAX_BACKEND_RESTARTS times with exponential backoff.
const MAX_BACKEND_RESTARTS = 3;
const BACKEND_STABLE_MS = 120000; // an exit after this long of uptime resets the restart counter
let backendRestarts = 0;
let backendStartedAt = 0;
let backendLog = null;
let quitting = false;

function backendLogPath() {
  return path.join(app.getPath('userData'), 'logs', 'backend.log');
}

function openBackendLog() {
  try {
    fs.mkdirSync(path.dirname(backendLogPath()), { recursive: true });
    return fs.createWriteStream(backendLogPath(), { flags: 'a' });
  } catch (e) {
    console.error('Could not open backend log:', e);
    return null;
  }
}

function logBackend(line) {
  if (!backendLog) backendLog = openBackendLog();
  if (backendLog) backendLog.write(`[${new Date().toISOString()}] [electron] ${line}\n`);
}

function backendEnv() {
  return {
    ...process.env,
    SENTINEL_REQUIRE_AUTH: '1',                    // enforce auth in production
    SENTINEL_DATA_DIR: app.getPath('userData'),    // DB, audit log, license, logs
    SENTINEL_HOSPITAL_BUILD: '1',                  // offline posture; dev bypasses ignored
    // D2: an installed app encrypts proprietary weights at rest on first start.
    // Only the packaged shell sets '1', so dev runs / CI smoke tests never
    // encrypt the build tree.
    SENTINEL_ENCRYPT_MODELS_AT_REST: app.isPackaged ? '1' : '0',
    ...(fs.existsSync(bundledModelsDir()) ? { SENTINEL_MODELS_DIR: bundledModelsDir() } : {}),
  };
}

function showBackendDialog(type, title, message, detail) {
  const opts = { type, title, message, detail, buttons: [msg('ok')] };
  const p = mainWindow && !mainWindow.isDestroyed()
    ? dialog.showMessageBox(mainWindow, opts)
    : dialog.showMessageBox(opts);
  p.catch(() => {});
}

function spawnBackend() {
  const resourcesPath = process.resourcesPath || path.join(__dirname, '..');
  const backendDir = path.join(resourcesPath, 'backend');
  const serverScript = path.join(backendDir, 'run_server.py');
  const candidates = [
    path.join(backendDir, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'),
    process.platform === 'win32' ? 'python.exe' : 'python3',
  ];
  const pythonExe = candidates.find((p) => { try { return fs.existsSync(p); } catch { return false; } }) || candidates[candidates.length - 1];

  const frozenExe = frozenBackendExe();
  if (!frozenExe && !fs.existsSync(serverScript)) {
    logBackend(`server script not found: ${serverScript}`);
    dialog.showErrorBox(msg('backendNotFoundTitle'), msg('backendNotFoundBody'));
    return;
  }

  if (!backendLog) backendLog = openBackendLog();

  try {
    const child = spawn(frozenExe || pythonExe,
      frozenExe ? ['--host', '127.0.0.1', '--port', '8000'] : [serverScript], {
      cwd: backendDir,
      env: backendEnv(),
      detached: false,
      windowsHide: true,               // no stray console window for the frozen backend on Windows
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    inferenceProcess = child;
    backendStartedAt = Date.now();
    logBackend(`backend start attempt=${backendRestarts + 1} pid=${child.pid} python=${pythonExe}`);

    if (backendLog) {
      child.stdout.pipe(backendLog, { end: false });
      child.stderr.pipe(backendLog, { end: false });
    } else {
      child.stdout.resume();
      child.stderr.resume();
    }

    child.on('error', (err) => {
      logBackend(`spawn error: ${err}`);
      if (!quitting) dialog.showErrorBox(msg('backendStartFailedTitle'), String(err));
    });

    child.on('exit', (code, signal) => {
      logBackend(`backend exit code=${code} signal=${signal}`);
      if (inferenceProcess === child) inferenceProcess = null;
      if (quitting) return;
      handleBackendExit(code, signal);
    });
  } catch (e) {
    logBackend(`spawn threw: ${e}`);
    dialog.showErrorBox(msg('backendStartFailedTitle'), String(e));
  }
}

function handleBackendExit(code, signal) {
  // A server that ran for a while before dying gets a fresh restart budget.
  if (Date.now() - backendStartedAt > BACKEND_STABLE_MS) backendRestarts = 0;

  const reason = code !== null && code !== undefined ? msg('exitCode', { code }) : msg('signal', { signal });
  if (backendRestarts >= MAX_BACKEND_RESTARTS) {
    logBackend(`giving up after ${MAX_BACKEND_RESTARTS} restarts`);
    showBackendDialog(
      'error',
      msg('backendStoppedTitle'),
      msg('backendStoppedBody', { n: MAX_BACKEND_RESTARTS, reason }),
      msg('backendStoppedDetail', { log: backendLogPath() }),
    );
    return;
  }

  backendRestarts += 1;
  const delayMs = 2000 * Math.pow(2, backendRestarts - 1); // 2s, 4s, 8s
  logBackend(`scheduling restart ${backendRestarts}/${MAX_BACKEND_RESTARTS} in ${delayMs}ms`);
  showBackendDialog(
    'warning',
    msg('backendRestartingTitle'),
    msg('backendRestartingBody', { reason, seconds: delayMs / 1000, attempt: backendRestarts, max: MAX_BACKEND_RESTARTS }),
    msg('logFile', { log: backendLogPath() }),
  );
  setTimeout(() => {
    if (!quitting && !inferenceProcess) spawnBackend();
  }, delayMs);
}

function startBackend() {
  if (!app.isPackaged) return; // dev: backend run manually

  // Already running? (a previous instance, or user started it)
  const http = require('http');
  const check = http.get('http://127.0.0.1:8000/health', (res) => {
    res.resume();
    logBackend('backend already running on :8000 — not spawning');
  });
  check.setTimeout(2000, () => check.destroy(new Error('health check timeout')));
  check.on('error', () => spawnBackend());
}

function stopBackend() {
  quitting = true;
  if (inferenceProcess) {
    try { inferenceProcess.kill(); } catch {}
    inferenceProcess = null;
  }
  if (backendLog) {
    try { backendLog.end(); } catch {}
    backendLog = null;
  }
}

// ===== App Lifecycle =====
app.whenReady().then(() => {
  startBackend();
  createWindow();
});

app.on('window-all-closed', () => {
  // On macOS the app (and its backend) stays alive until the user quits;
  // reopening a window via the Dock must not hit a dead server.
  if (process.platform !== 'darwin') {
    stopBackend();
    app.quit();
  }
});

app.on('before-quit', () => {
  stopBackend();
});

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    createWindow();
  }
});
