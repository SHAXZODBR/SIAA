# SIAA — Sentinel Medical AI · Connecting to the clinic archive (PACS)

Version 1.2.1 · Document revision 2026-12 · For the clinic's IT administrator and the vendor's engineer on installation day. Russian version: `pacs_setup_guide_ru.md`.

Without this link the product works as before: a radiologist loads a study folder by hand (user manual §5). The link removes that step. It is optional and can be switched on later.

---

## 1. What the link does

```
MRI scanner / clinic archive ──DICOM──►  gateway (Orthanc)  ──►  Sentinel  ──►  worklist
        ▲                                on the Sentinel PC      analyses the       "New studies
        │                                                        study by itself     received"
        └───────────DICOM (the signed report as a PDF document)──────────┘
```

1. The clinic archive forwards each brain MRI study to a small DICOM gateway that runs on the Sentinel PC. The gateway is **Orthanc**, a free archive server.
2. When no new image of a study has arrived for 60 seconds, Sentinel fetches the study from the gateway and analyses it exactly as if a radiologist had loaded the folder.
3. The study appears in the worklist of every signed-in user within a minute of the analysis, with the notice *New studies received*.
4. When the radiologist signs a report and exports the PDF, the document is filed into the same study in the gateway, and the gateway sends it on to the clinic archive.

**What was verified.** The whole chain above was run on 2026-11-30 with Orthanc 1.13.1 (package 26.11.1) and de-identified brain MRI studies: archive → DICOM → gateway → Sentinel → worklist, and the signed report back into the archive, three studies in a row. Also verified: a study is never analysed twice, the link resumes after Sentinel restarts, it recovers by itself after the gateway was down, and a study that is not brain MRI is recorded as "requires review" and does not block the queue. **That run was on macOS. The Windows steps below use the same programs and settings but have not yet been run on a Windows PC: do them once on a test PC before the clinic.**

---

## 2. Before installation day

Ask the administrator of the clinic archive for three values, and ask them to prepare two things.

| You need from the clinic | Example | Used in |
|---|---|---|
| AE title of the clinic archive | `CLINIC_ARCHIVE_AET` | gateway configuration, `DicomModalities` |
| IP address of the clinic archive | `192.168.0.10` | gateway configuration, `DicomModalities` |
| DICOM port of the clinic archive | `104` | gateway configuration, `DicomModalities` |

| The clinic prepares | Detail |
|---|---|
| A new destination in the archive | AE title `SENTINEL`, the IP address of the Sentinel PC, port `4242` |
| A forwarding rule | Brain MRI studies are sent to `SENTINEL` automatically. If the archive cannot filter, forwarding more is acceptable: Sentinel gives an AI result for brain MRI only. A head CT appears in the worklist as "requires review" without an AI result; any other study is recorded by the link and gets no worklist entry |

The Sentinel PC needs a **fixed IP address**. Its firewall must accept incoming TCP port `4242` from the IP address of the clinic archive only.

---

## 3. Step 1 — install the gateway

1. Download the Windows installer of Orthanc from the official site `orthanc.uclouvain.be` and install it **before the PC goes offline**. It runs as a Windows service named *Orthanc*.
2. Copy two files from the Sentinel installation folder `<install>\resources\pacs\` (admin guide §3) to `C:\Orthanc\`:
   `orthanc_gateway.example.json` and `forward_reports.lua`.

## 4. Step 2 — configure the gateway

Replace the configuration of the Orthanc service with a copy of `orthanc_gateway.example.json` (the official installer keeps its configuration files in the `Configuration` folder of the Orthanc installation; keep only this one file there). Change four things in it:

| Setting | Set it to |
|---|---|
| `RegisteredUsers` → `sentinel` | a long random password; you type it again in step 4 |
| `DicomModalities` → `CLINICPACS` | the AE title, IP address and port from §2. Keep the name `CLINICPACS`: `forward_reports.lua` uses it |
| `StorageDirectory`, `IndexDirectory` | a folder on a disk protected by BitLocker: the gateway keeps a copy of the images |
| `MaximumStorageSize` | the space the gateway may use, in megabytes (the example allows 50 GB); when it is full Orthanc removes the oldest studies. The clinic archive remains the place where studies are kept |

Leave the rest as it is. What the other settings mean:

- `RemoteAccessAllowed: false`: the web interface and the REST interface of the gateway answer only on this PC. Only the DICOM port is open to the network.
- `AuthenticationEnabled: true`: nothing on this PC reads the gateway without the password.
- `DicomAlwaysAllowStore: false`, `DicomCheckCalledAet: true`, `DicomCheckModalityHost: true`: only the archive listed in `DicomModalities` may send, only to the AE title `SENTINEL`, and only from its registered IP address.
- `StableAge: 60`: a study is treated as complete 60 seconds after its last image. Raise it if the scanner sends the series of one study with long pauses.
- `LuaScripts`: the rule that sends signed reports on to the clinic archive.

Restart the *Orthanc* service. Check on the Sentinel PC: `http://127.0.0.1:8042` asks for the user `sentinel` and the password, then shows the gateway.

## 5. Step 3 — a Sentinel account for the link

The link signs in to Sentinel like a person does. Create an account for it (role `radiologist`) in *Preferences → Accounts*, with a long random password and **without** the tick at *Ask for a new password at the first sign-in* (a program cannot choose a new password). Or create it through the API, admin guide §11.2:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/auth/register -Headers $h -ContentType application/json `
     -Body '{"username":"pacs_service","password":"<long random password>","fullName":"PACS link (service)","role":"radiologist"}'
```

Nobody signs reports with this account. Its name appears in the audit log beside every study that arrived through the link.

## 6. Step 4 — switch the link on

Set these **system** environment variables in Windows (*System Properties → Advanced → Environment Variables → System variables*), then close Sentinel completely and start it again.

| Variable | Value |
|---|---|
| `SENTINEL_ORTHANC` | `1` |
| `ORTHANC_URL` | `http://127.0.0.1:8042` |
| `ORTHANC_USER` | `sentinel` |
| `ORTHANC_PASSWORD` | the gateway password from step 2 |
| `SENTINEL_SERVICE_USER` | `pacs_service` |
| `SENTINEL_SERVICE_PASSWORD` | the password from step 3 |
| `SENTINEL_DEFAULT_LANGUAGE` | `ru`, `uz` or `en`: the language of the first report draft (optional; default `ru`) |

Every Windows account on this PC that is allowed to open *System Properties* can read these values. Use the Sentinel PC for Sentinel only.

## 7. Step 5 — check it

1. The status bar of Sentinel shows **PACS: online** after sign-in (it turns to *offline* when the gateway does not answer).
2. `http://127.0.0.1:8000/pacs/status` with the token of a signed-in user (admin guide §11): `configured: true`, `in_process_watcher: true`, `in_process_connected: true`, `watcher.last_error: null`.
3. Ask the clinic to send **one** brain MRI study from the archive. Within about two minutes of its last image the notice *New studies received* appears and the study is in the worklist with its AI result (60 seconds until the study counts as complete, a few seconds for the analysis, up to a minute until the worklist asks again). `/pacs/status` shows `watcher.counters.studies_processed: 1` as soon as the analysis is done.
4. Open that study, write a test report, sign it and export the PDF. The notice *Signed report sent to PACS* appears. Ask the clinic to confirm that the study in the archive now holds one more series: a document with the title *SIAA AI-assisted report (signed)*. Delete the test report from the archive if the clinic's rules require it.

## 8. What is stored and logged

- The gateway holds a copy of every forwarded study on the Sentinel PC until `MaximumStorageSize` is reached. Treat that folder like the Sentinel data directory (admin guide §6): encrypted disk, restricted access.
- The link keeps its position in `orthanc_watcher_state.json` in the Sentinel data directory: the number of the last change it handled and, for each study, what happened to it. Do not edit it. Deleting it makes the link look at every study in the gateway again; studies already analysed are analysed a second time.
- Sentinel's log names studies by the gateway's identifier and the study UID, never by patient name or patient ID.

## 9. Troubleshooting

| What you see | Cause | What to do |
|---|---|---|
| Status bar shows **PACS: offline**; `/pacs/status` → `last_error` contains `HTTP 401 (check ORTHANC_USER/ORTHANC_PASSWORD)` | The gateway refused the password | Compare `ORTHANC_PASSWORD` with `RegisteredUsers` in the gateway configuration; restart Sentinel after a change |
| The log says *the gateway still has the example password* and `/pacs/status` → `in_process_watcher: false` | `ORTHANC_PASSWORD` is the text from the example file | Choose a real password in the gateway configuration (step 2) and in `ORTHANC_PASSWORD`; restart both |
| `last_error` contains `ConnectionError` | The gateway is not running or `ORTHANC_URL` is wrong | Start the *Orthanc* service. The link retries by itself with growing pauses of up to five minutes and continues where it stopped |
| `last_error` contains `inference login rejected: HTTP 401` (or `HTTP 403`, `HTTP 429`) | 401: the account of step 3 does not exist or its password differs. 403: the account is switched off. 429: five wrong passwords in a row | Create the account, switch it on in *Preferences → Accounts*, or correct `SENTINEL_SERVICE_PASSWORD`; restart Sentinel |
| `last_error` contains `demo-limited (HTTP 402)` | The licence is not valid on this PC | Admin guide §5.3 |
| The study never arrives in the gateway (`http://127.0.0.1:8042` shows nothing new) | The archive cannot reach the PC, or the gateway refuses the sender | Firewall rule for port 4242; AE title and IP address in `DicomModalities` must be the ones the archive really uses |
| The study is in the gateway but not in the worklist after three minutes | The scanner is still sending (no pause of `StableAge` seconds yet), or Sentinel does not analyse this kind of study | `/pacs/status` → `watcher.processed` shows what happened to each study; `requires_review` there means the study is not brain MRI |
| A study was analysed before all of its series had arrived | `StableAge` is shorter than the pauses of the scanner | Raise `StableAge` (for example to 180) and restart the *Orthanc* service |
| The signed report does not reach the clinic archive | The archive does not accept documents from `SENTINEL`, or the name in `forward_reports.lua` differs from `DicomModalities` | Ask the archive administrator to allow storage from AE title `SENTINEL`; keep the name `CLINICPACS` in both files |

To switch the link off, set `SENTINEL_ORTHANC` to `0` and restart Sentinel. Loading study folders by hand keeps working in both cases.
