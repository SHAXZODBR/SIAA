const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  openDicomFile: () => ipcRenderer.invoke('open-dicom-file'),
  openDicomFolder: () => ipcRenderer.invoke('open-dicom-folder'),
  getAppInfo: () => ipcRenderer.invoke('get-app-info'),
  onNotification: (callback) => ipcRenderer.on('notification', (_, data) => callback(data)),

  // PDF export — uses Chromium's native printToPDF (full Unicode support)
  exportPDF: (html, filename, suggestedDir) =>
    ipcRenderer.invoke('export-pdf', { html, filename, suggestedDir }),

  // License/security
  getMachineId: () => ipcRenderer.invoke('get-machine-id'),
  readLicense: () => ipcRenderer.invoke('read-license'),
  writeLicense: (data) => ipcRenderer.invoke('write-license', data),
  // Fingerprint computed by the Python server (the one licenses are bound to)
  getServerFingerprint: () => ipcRenderer.invoke('get-server-fingerprint'),

  // Help → Documentation (bundled docs/ folder, if any)
  openDocs: () => ipcRenderer.invoke('open-docs'),
  // Language for main-process dialogs (file pickers, backend crash boxes); ru/uz/en
  setLanguage: (lang) => ipcRenderer.send('set-language', lang),
  readFileBase64: (filePath) => ipcRenderer.invoke('read-file-base64', filePath),

  // Administration (Preferences): all resolve {ok, path} / {ok:false, canceled|error}
  importModelBundle: (opts) => ipcRenderer.invoke('model-bundle:import', opts || {}),
  saveDiagnostics: (bytes, suggestedName) => ipcRenderer.invoke('diagnostics:save', { bytes, suggestedName }),
  savePilotLog: (bytes, suggestedName) => ipcRenderer.invoke('pilot-log:save', { bytes, suggestedName }),
});
