# Smoke-test the frozen Windows backend (packaging\dist\sentinel-backend\sentinel-backend.exe)
# the way the desktop app starts it: spawn the exe, poll /health, assert status ok|degraded,
# print the model table, kill it. PowerShell twin of packaging/smoke_backend.sh (macOS).
# Used by .github/workflows/build-windows.yml right after the freeze; runs on a developer PC too:
#
#     powershell -ExecutionPolicy Bypass -File packaging\smoke_backend.ps1
#     $env:SENTINEL_MODELS_DIR = 'D:\models'; $env:SMOKE_PORT = '8765'; $env:SMOKE_TIMEOUT = '300'
#
# $env:REQUIRE_VALIDATED = '1' additionally demands status 'ok' (brain_triage loaded) - CI sets it
# when the MODEL_BUNDLE_URL bundle was restored, so a bundle the frozen backend cannot load never
# ships silently. Nothing is written outside a throw-away SENTINEL_DATA_DIR.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Exe = Join-Path $Root 'packaging\dist\sentinel-backend\sentinel-backend.exe'
if (-not (Test-Path -LiteralPath $Exe)) { throw "$Exe not found - run packaging\build_backend.ps1 first" }
$Port = if ($env:SMOKE_PORT) { [int]$env:SMOKE_PORT } else { 8765 }
$TimeoutS = if ($env:SMOKE_TIMEOUT) { [int]$env:SMOKE_TIMEOUT } else { 300 }   # first launch of a FRESH bundle can exceed 120 s (Defender scans every DLL once; a warm launch is much faster)

$DataDir = Join-Path ([System.IO.Path]::GetTempPath()) ('sentinel-smoke-data-' + [System.IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
$Log = Join-Path $DataDir 'backend-smoke.log'
$ErrLog = Join-Path $DataDir 'backend-smoke.err.log'

$env:SENTINEL_DEV_INSECURE = '1'                    # /health is public; no admin bootstrap needed
$env:SENTINEL_OFFLINE = '1'                         # hospital posture: the bundle only, never a download
$env:SENTINEL_DATA_DIR = $DataDir
if (-not $env:SENTINEL_MODELS_DIR) { $env:SENTINEL_MODELS_DIR = Join-Path $Root 'models' }
Write-Host "smoke: $Exe --host 127.0.0.1 --port $Port  (models: $env:SENTINEL_MODELS_DIR, data: $DataDir)"

# The machine fingerprint every licence is bound to: the packaged program must print the same
# 64 hexadecimal characters at every start, and on Windows it must be built from the MachineGuid
# of the installation (a network adapter can change when Wi-Fi is switched off).
$Fp = @(1..3 | ForEach-Object { "$(& $Exe --print-fingerprint 2>$null | Select-Object -Last 1)".Trim() })
if ($Fp[0] -notmatch '^[0-9a-f]{64}$') { throw "--print-fingerprint did not print a fingerprint: '$($Fp[0])'" }
if ($Fp[0] -ne $Fp[1] -or $Fp[0] -ne $Fp[2]) { throw 'the machine fingerprint changed between starts of the packaged program' }
$FpSources = "$(& $Exe --print-fingerprint-sources 2>$null | Select-Object -Last 1)".Trim()
Write-Host "  fingerprint stable over three starts; built from: $FpSources"
if (($FpSources -split ',') -notcontains 'machine_guid') { throw "the Windows fingerprint is not built from the MachineGuid (sources: $FpSources)" }
if (($FpSources -split ',') -contains 'mac') { throw "the Windows fingerprint still contains a network address (sources: $FpSources)" }

# Local recovery of administrator access (admin guide, "User management"). A data folder without
# a database is what the command meets when it is run from another Windows account or folder: it
# must refuse (exit code 2) and create nothing, never report success on a database it just made.
# The program writes its log lines to the error stream: Windows PowerShell 5.1 would stop the
# script on the first of them while the preference is 'Stop', so it is relaxed for this one call.
$ErrorActionPreference = 'Continue'
$null = @(& $Exe --reset-admin-password 2>$null)
$RefuseExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($RefuseExit -ne 2) { throw "--reset-admin-password on an empty data folder: exit code $RefuseExit (expected 2, a refusal)" }
if (Test-Path (Join-Path $DataDir 'sentinel.db')) { throw '--reset-admin-password created a database in an empty data folder' }
Write-Host '  recovery refuses a data folder without a database'

$Proc = Start-Process -FilePath $Exe -ArgumentList @('--host', '127.0.0.1', '--port', "$Port") `
    -PassThru -NoNewWindow -RedirectStandardOutput $Log -RedirectStandardError $ErrLog
try {
    $Deadline = (Get-Date).AddSeconds($TimeoutS)
    $Health = $null
    while ((Get-Date) -lt $Deadline) {
        if ($Proc.HasExited) { break }
        try {
            $Health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
            break
        } catch {
            Start-Sleep -Seconds 3
        }
    }
    if ($null -eq $Health) {
        Write-Host '---- backend log (tail) ----'
        Get-Content -Path $Log, $ErrLog -ErrorAction SilentlyContinue | Select-Object -Last 80
        if ($Proc.HasExited) { throw "backend exited (code $($Proc.ExitCode)) before /health answered" }
        throw "/health did not answer within $TimeoutS s"
    }

    Write-Host ('status={0} version={1} offline={2} device={3}' -f $Health.status, $Health.version, $Health.offline, $Health.device)
    foreach ($entry in $Health.models.PSObject.Properties) {
        $m = $entry.Value
        $state = if ($m.loaded) { 'loaded' } else { 'NOT loaded' }
        Write-Host ('  {0,-20} {1,-10} {2}' -f $entry.Name, $state, $m.reason)
    }
    if ($Health.status -notin @('ok', 'degraded')) { throw "unexpected /health status: $($Health.status)" }
    # Compressed pixel data: a frozen build can silently lose a decoder library or its plug-in
    # metadata. The backend decodes one synthetic image per family (src/utils/dicom_selftest.py).
    $Decoders = $Health.dicom_decoders
    if ($null -ne $Decoders -and $null -ne $Decoders.syntaxes) {
        foreach ($entry in $Decoders.syntaxes.PSObject.Properties) {
            Write-Host ('  decoder {0,-20} {1}' -f $entry.Name, $entry.Value)
        }
    }
    if ($null -eq $Decoders -or $Decoders.ok -ne $true) {
        throw "the frozen backend cannot decode compressed DICOM pixel data: $($Decoders | ConvertTo-Json -Compress -Depth 4)"
    }
    if ($env:REQUIRE_VALIDATED -eq '1' -and $Health.status -ne 'ok') {
        throw "validated triage model was restored but /health is not 'ok' (brain_triage did not load)"
    }
    # One process imported the server, and nothing is left behind. A packaged program is its own
    # Python interpreter: a multiprocessing helper is started by running the program again. If such
    # a call reaches the server start-up it opens the database a second time
    # (run_server.py: _serve_multiprocessing_helper).
    Start-Sleep -Seconds 3
    $Inits = @(Get-Content -Path $Log, $ErrLog -ErrorAction SilentlyContinue | Select-String -SimpleMatch 'Database initialized').Count
    if ($Inits -ne 1) { throw "the server start-up ran $Inits times (expected 1): a helper process re-ran the server" }
    if (-not $Proc.HasExited) { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 6
    $Left = @(Get-Process -Name 'sentinel-backend' -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Exe }).Count
    if ($Left -ne 0) { throw "$Left process(es) of the backend are still running after it was stopped" }
    $Bad = @(Get-Content -Path $Log, $ErrLog -ErrorAction SilentlyContinue | Select-String -SimpleMatch 'unrecognized arguments').Count
    if ($Bad -ne 0) { throw "a helper call reached the server's argument parser" }
    Write-Host '  one start-up, no process left behind'

    # Now the data folder holds the database the server made: the packaged program must recover
    # administrator access on its own, without starting a server. The one-time password it prints
    # is not shown. (Error stream relaxed for this one call, as above.)
    $ErrorActionPreference = 'Continue'
    $Recover = @(& $Exe --reset-admin-password 2>$null)
    $RecoverExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($RecoverExit -ne 0) { throw "--reset-admin-password failed in the packaged program (exit code $RecoverExit)" }
    if (-not ($Recover | Select-String -SimpleMatch 'ADMINISTRATOR ACCESS RECOVERED')) { throw '--reset-admin-password did not recover an administrator account' }
    Write-Host '  administrator recovery command works in the packaged program'
    Write-Host 'SMOKE OK'
} finally {
    if (-not $Proc.HasExited) { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue }
    Get-Process -Name 'sentinel-backend' -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Exe } |
        Stop-Process -Force -ErrorAction SilentlyContinue
}
