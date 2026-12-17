; ============================================================================
;  SENTINEL MEDICAL AI — Custom NSIS installer hooks
;  Bilingual: text shown in Russian (primary) + English (in parens)
;
;  Where the application keeps what it writes (database, signed reports, audit
;  log, licence, logs):  %APPDATA%\sentinel-medical-ai  of the Windows user who
;  runs it. That is Electron's userData folder (package.json "name") and the
;  server's SENTINEL_DATA_DIR; the application creates it at first start, so
;  this script creates no folder and writes no file.
;
;  Every MessageBox carries /SD: a silent run (/S) must never wait at a dialog.
;  The build treats NSIS warnings as errors (-WX): every label must be used.
; ============================================================================

!macro customInit
  ; Medical disclaimer in Russian + English
  MessageBox MB_OKCANCEL|MB_ICONINFORMATION \
    "Sentinel Medical AI — вспомогательный инструмент для лицензированных клиник.$\r$\n\
     (Sentinel Medical AI is an assistive radiology tool for licensed clinics.)$\r$\n$\r$\n\
     • Результаты ИИ требуют подтверждения врачом-рентгенологом.$\r$\n\
       (AI results require physician review.)$\r$\n$\r$\n\
     • НЕ используйте как единственное основание для диагноза.$\r$\n\
       (Do NOT use as the sole basis for diagnosis.)$\r$\n$\r$\n\
     • Данные пациентов остаются на этом ПК — не передаются в интернет.$\r$\n\
       (Patient data stays on this machine — never sent to cloud.)$\r$\n$\r$\n\
     Продолжить установку? (Continue with installation?)" \
    /SD IDOK IDOK +2
    Quit
!macroend

!macro customInstall
  ; Next steps, as the application really works: the licence and the model are imported
  ; inside the application (Preferences), never copied into a folder by hand.
  ; The text lines start at the margin: leading spaces of a continued line belong to the text.
  MessageBox MB_OK|MB_ICONINFORMATION \
    "Sentinel Medical AI установлен. (Installed.)$\r$\n$\r$\n\
1. Запустите программу из меню «Пуск». Первый запуск длится несколько минут.$\r$\n\
(Start it from the Start menu. The first start takes a few minutes.)$\r$\n$\r$\n\
2. Первый вход: имя admin, одноразовый пароль в файле$\r$\n\
(First sign-in: name admin, one-time password in the file)$\r$\n\
%APPDATA%\sentinel-medical-ai\logs\backend.log$\r$\n$\r$\n\
3. Настройки → Лицензия: отправьте отпечаток поставщику, затем импортируйте license.dat и пакет модели.$\r$\n\
(Preferences → License: send the fingerprint to your supplier, then import license.dat and the model bundle.)$\r$\n$\r$\n\
Подробно: руководство администратора, раздел 5. (Administrator guide, section 5.)" \
    /SD IDOK
!macroend

!macro customUnInstall
  ; Never during an update. Every newer installer first runs this uninstaller, silently and
  ; with --updated; the clinic's records (signed reports, audit log) must survive that, so the
  ; question is asked only when a person really uninstalls, and a silent uninstall keeps the data.
  ${ifNot} ${isUpdated}
    MessageBox MB_YESNO|MB_ICONEXCLAMATION|MB_DEFBUTTON2 \
      "Удалить также данные этого пользователя Windows: базу исследований, подписанные заключения, журнал аудита и лицензию?$\r$\n\
       (Also delete this Windows user's data: the study database, signed reports, the audit log and the licence?)$\r$\n$\r$\n\
       Папка / Folder: %APPDATA%\sentinel-medical-ai$\r$\n$\r$\n\
       Это действие необратимо. Выберите НЕТ, чтобы сохранить данные.$\r$\n\
       (This cannot be undone. Choose NO to keep the data.)" \
      /SD IDNO IDNO siaaKeepData
    ; The data folder is per user even when the program was installed for all users.
    ${if} $installMode == "all"
      SetShellVarContext current
    ${endIf}
    RMDir /r "$APPDATA\sentinel-medical-ai"
    ; Installers up to 1.2.0 also made this folder; the application never used it.
    RMDir /r "$APPDATA\Sentinel Medical AI"
    ${if} $installMode == "all"
      SetShellVarContext all
    ${endIf}
    siaaKeepData:
  ${endIf}
!macroend
