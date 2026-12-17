# Install test for the Windows installer: what the first steps of the laptop checklist
# (docs/windows_laptop_test_en.md) do by hand, run on the build machine right after the installer
# is built (.github/workflows/build-windows.yml).
#
#   1. silent install for the current user, into the installer's default folder
#   2. start the installed application: it must start the AI server itself and open its window
#   3. the server answers /health with the expected version and keeps its data in
#      %APPDATA%\sentinel-medical-ai
#   4. first sign-in as the admin guide describes it (5.1): name admin, the one-time password from
#      logs\backend.log; that session can do nothing but replace the password; afterwards it works
#   5. close the window: the application ends and leaves no AI server process behind
#   6. silent uninstall: the program is gone, the data folder is kept
#   7. install again, into a folder with Cyrillic letters and a space (a Windows user name in
#      Cyrillic puts the program and its data under such a path; the build machine's code page has
#      no Cyrillic at all, so this is the hardest case); start; sign in with the password chosen in
#      step 4 (a reinstall keeps the accounts); close
#   8. run the installed AI server once on a data folder with Cyrillic letters, first sign-in there
#   9. silent uninstall
#
# For a clean build machine only: it refuses to run where the application or its data folder
# already exists. Never prints a password or a token; log lines shown on failure have their
# password hidden. Needs PowerShell 7 (pwsh). This file is plain ASCII on purpose: the Cyrillic
# names are built from code points, so no editor or code page can damage them.
#
#     pwsh -File packaging\install_test.ps1 -Installer "desktop-app\release\Sentinel Medical AI Setup <ver>.exe" [-ShotDir <folder>]
#Requires -Version 7.0
param(
    [Parameter(Mandatory = $true)][string]$Installer,
    [string]$ShotDir = ''
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ProgressPreference = 'SilentlyContinue'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Version = (Get-Content -Raw -LiteralPath (Join-Path $Root 'desktop-app\package.json') | ConvertFrom-Json).version
$AppName = 'Sentinel Medical AI'
$Base = 'http://127.0.0.1:8000'
$DataDir = Join-Path $env:APPDATA 'sentinel-medical-ai'
$StartTimeoutS = if ($env:INSTALL_TEST_TIMEOUT) { [int]$env:INSTALL_TEST_TIMEOUT } else { 600 }
# Folder names in Cyrillic, built from code points. The second has U+049B, an Uzbek letter that
# even the Russian code page 1251 lacks: no ANSI file call can open such a path on any clinic PC.
$Cyr1 = -join ([char[]](0x0420, 0x0435, 0x043D, 0x0442, 0x0433, 0x0435, 0x043D))                  # "X-ray"
$Cyr2 = -join ([char[]](0x049B, 0x0430, 0x0431, 0x0443, 0x043B, 0x0445, 0x043E, 0x043D, 0x0430))  # "reception room"
$Cyr3 = -join ([char[]](0x0434, 0x0430, 0x043D, 0x043D, 0x044B, 0x0435))                          # "data"
$script:ShotNo = 0

function Ok([string]$Text) { Write-Host "  ok    $Text" }

function Hide-Secrets($Lines) {
    foreach ($line in @($Lines)) { "$line" -replace '(?i)(password:\s*)\S+', '$1<hidden>' }
}

function Show-LogTail([string]$Path, [int]$Count = 60) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Write-Host "---- $(Split-Path -Leaf $Path): last $Count lines, passwords hidden ----"
    Hide-Secrets (Get-Content -LiteralPath $Path -Tail $Count -ErrorAction SilentlyContinue) | ForEach-Object { Write-Host $_ }
}

# The screen as it is now, for the person who reads the build afterwards. Never fatal.
function Save-Shot([string]$Name) {
    if (-not $ShotDir) { return }
    try {
        New-Item -ItemType Directory -Path $ShotDir -Force | Out-Null
        Add-Type -AssemblyName System.Windows.Forms
        Add-Type -AssemblyName System.Drawing
        $area = [System.Windows.Forms.SystemInformation]::VirtualScreen
        $bitmap = New-Object System.Drawing.Bitmap $area.Width, $area.Height
        $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
        $graphics.CopyFromScreen($area.Left, $area.Top, 0, 0, $bitmap.Size)
        $script:ShotNo += 1
        $file = Join-Path $ShotDir ('{0:d2}_{1}.png' -f $script:ShotNo, $Name)
        $bitmap.Save($file, [System.Drawing.Imaging.ImageFormat]::Png)
        $graphics.Dispose(); $bitmap.Dispose()
        Write-Host "  shot  $(Split-Path -Leaf $file)"
    } catch {
        Write-Host "  (no screenshot: $($_.Exception.Message))"
    }
}

# Where the installer put the program, read from the uninstall entry it wrote.
function Find-Install {
    foreach ($hive in 'HKCU:', 'HKLM:') {
        $keys = Get-ChildItem -Path "$hive\Software\Microsoft\Windows\CurrentVersion\Uninstall" -ErrorAction SilentlyContinue
        foreach ($key in @($keys)) {
            if ($null -eq $key) { continue }
            $entry = Get-ItemProperty -LiteralPath $key.PSPath -ErrorAction SilentlyContinue
            if ($null -eq $entry -or "$($entry.DisplayName)" -notlike "$AppName*") { continue }
            if ("$($entry.UninstallString)" -match '^"([^"]+)\\(Uninstall [^"\\]+\.exe)"') {
                $dir = $Matches[1]
                return [pscustomobject]@{
                    Dir         = $dir
                    Uninstaller = (Join-Path $dir $Matches[2])
                    App         = (Join-Path $dir "$AppName.exe")
                    Backend     = (Join-Path $dir 'resources\backend\sentinel-backend\sentinel-backend.exe')
                    Models      = (Join-Path $dir 'resources\backend\models')
                    Hive        = $hive
                }
            }
        }
    }
    return $null
}

function Install-App([string]$Target) {
    $line = '/S /currentuser'
    if ($Target) { $line += " /D=$Target" }        # /D= comes last and is never quoted, spaces included
    $started = Get-Date
    $proc = Start-Process -FilePath $Installer -ArgumentList $line -PassThru
    $null = $proc.Handle
    if (-not $proc.WaitForExit(1800000)) { throw 'the installer did not finish within 30 minutes' }
    if ($proc.ExitCode -ne 0) { throw "the installer ended with exit code $($proc.ExitCode)" }
    $deadline = (Get-Date).AddSeconds(120)
    $found = $null
    while ((Get-Date) -lt $deadline) {
        $found = Find-Install
        if ($null -ne $found -and (Test-Path -LiteralPath $found.App)) { break }
        Start-Sleep -Seconds 3
    }
    if ($null -eq $found) { throw 'the installer ended, but no uninstall entry was written' }
    foreach ($needed in $found.App, $found.Backend, $found.Uninstaller) {
        if (-not (Test-Path -LiteralPath $needed)) { throw "missing after the install: $needed" }
    }
    if ($Target -and ($found.Dir.TrimEnd('\') -ne $Target.TrimEnd('\'))) {
        throw "asked for the folder '$Target', installed into '$($found.Dir)'"
    }
    Ok ('installed in {0:n0} s into {1} ({2})' -f ((Get-Date) - $started).TotalSeconds, $found.Dir, $found.Hive)
    return $found
}

function Uninstall-App($Install) {
    $proc = Start-Process -FilePath $Install.Uninstaller -ArgumentList '/S /currentuser' -PassThru
    $null = $proc.Handle
    $null = $proc.WaitForExit(600000)
    # The uninstaller copies itself to a temporary folder and goes on from there: wait for its end.
    $deadline = (Get-Date).AddSeconds(900)
    while ((Get-Date) -lt $deadline -and ($null -ne (Find-Install))) { Start-Sleep -Seconds 5 }
    if ($null -ne (Find-Install)) { throw 'the uninstall entry is still there 15 minutes after the silent uninstall' }
    if (Test-Path -LiteralPath $Install.App) { throw "the program is still there after the uninstall: $($Install.App)" }
    if (-not (Test-Path -LiteralPath (Join-Path $DataDir 'sentinel.db'))) {
        throw 'a silent uninstall removed the data folder: the clinic records must be kept unless a person asks for their removal'
    }
    Ok 'uninstalled silently; the program is gone, the data folder is kept'
}

function Wait-Health([string]$Url, [int]$TimeoutS, $Proc = $null) {
    $deadline = (Get-Date).AddSeconds($TimeoutS)
    while ((Get-Date) -lt $deadline) {
        if ($null -ne $Proc) { $Proc.Refresh(); if ($Proc.HasExited) { return $null } }
        try { return Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 5 } catch { Start-Sleep -Seconds 3 }
    }
    return $null
}

function Invoke-Api([string]$Method, [string]$Url, $Body = $null, [string]$Token = '') {
    $call = @{ Method = $Method; Uri = $Url; TimeoutSec = 120; SkipHttpErrorCheck = $true }
    if ($Token) { $call['Headers'] = @{ Authorization = "Bearer $Token" } }
    if ($null -ne $Body) { $call['Body'] = ($Body | ConvertTo-Json -Compress); $call['ContentType'] = 'application/json' }
    $response = Invoke-WebRequest @call
    $json = $null
    try { $json = "$($response.Content)" | ConvertFrom-Json } catch { }
    return [pscustomobject]@{ Status = [int]$response.StatusCode; Json = $json }
}

# The one-time password of the first administrator, as the admin guide says to find it:
# the lines after the banner FIRST-RUN ADMIN ACCOUNT CREATED in the log files.
function Get-FirstRunPassword([string[]]$LogFiles) {
    foreach ($file in $LogFiles) {
        if (-not $file -or -not (Test-Path -LiteralPath $file)) { continue }
        $lines = @(Get-Content -LiteralPath $file -ErrorAction SilentlyContinue | ForEach-Object { "$_" -replace "\x1b\[[0-9;]*m", '' })
        for ($i = $lines.Count - 1; $i -ge 0; $i--) {
            if ($lines[$i] -notlike '*FIRST-RUN ADMIN ACCOUNT CREATED*') { continue }
            for ($j = $i + 1; $j -lt [Math]::Min($lines.Count, $i + 10); $j++) {
                if ($lines[$j] -match 'password:\s*(\S+)') { return $Matches[1] }
            }
        }
    }
    return $null
}

# First sign-in: the one-time password opens nothing but its own replacement. Returns the new password.
function Test-FirstSignIn([string]$Url, [string[]]$LogFiles) {
    $oneTime = Get-FirstRunPassword $LogFiles
    if (-not $oneTime) { throw 'the first administrator''s one-time password is not in the log files (admin guide 5.1)' }
    $login = Invoke-Api 'POST' "$Url/auth/login" @{ username = 'admin'; password = $oneTime }
    if ($login.Status -ne 200 -or -not $login.Json.access_token) { throw "sign-in with the one-time password: HTTP $($login.Status)" }
    $worklist = Invoke-Api 'GET' "$Url/studies" $null $login.Json.access_token
    if ($worklist.Status -ne 403 -or "$($worklist.Json.detail)" -ne 'password_change_required') {
        throw "a session with the one-time password was not held to the password change: /studies HTTP $($worklist.Status)"
    }
    $chosen = 'Ci-' + [guid]::NewGuid().ToString('N').Substring(0, 20)
    $change = Invoke-Api 'POST' "$Url/auth/change_password" @{ old_password = $oneTime; new_password = $chosen } $login.Json.access_token
    if ($change.Status -ne 200 -or -not $change.Json.access_token) { throw "replacing the one-time password: HTTP $($change.Status)" }
    $me = Invoke-Api 'GET' "$Url/auth/me" $null $change.Json.access_token
    $worklist = Invoke-Api 'GET' "$Url/studies" $null $change.Json.access_token
    if ($me.Status -ne 200 -or $worklist.Status -ne 200) {
        throw "after the password change: /auth/me HTTP $($me.Status), /studies HTTP $($worklist.Status)"
    }
    Ok 'first sign-in: one-time password from the log, held to the password change, then the worklist opens'
    return $chosen
}

function Start-InstalledApp($Install) {
    $proc = Start-Process -FilePath $Install.App -PassThru
    $null = $proc.Handle
    $health = Wait-Health $Base $StartTimeoutS $proc
    if ($null -eq $health) {
        $proc.Refresh()
        if ($proc.HasExited) { throw "the installed application ended on its own before its AI server answered (exit code $($proc.ExitCode))" }
        throw "the installed application did not bring the AI server up within $StartTimeoutS s"
    }
    if ("$($health.version)" -ne $Version) { throw "the AI server reports version '$($health.version)', expected '$Version'" }
    if ("$($health.status)" -notin @('ok', 'degraded')) { throw "unexpected /health status: $($health.status)" }
    if ("$($health.data_dir)".TrimEnd('\') -ne $DataDir.TrimEnd('\')) {
        throw "the AI server keeps its data in '$($health.data_dir)', expected '$DataDir'"
    }
    Ok "application started its AI server: version $($health.version), status $($health.status), licence mode $($health.license.mode)"
    $deadline = (Get-Date).AddSeconds(120)
    $window = $false
    while ((Get-Date) -lt $deadline -and -not $window) {
        $proc.Refresh()
        if ($proc.HasExited) { throw "the application ended on its own (exit code $($proc.ExitCode))" }
        $window = ($proc.MainWindowHandle -ne [IntPtr]::Zero)
        if (-not $window) { Start-Sleep -Seconds 2 }
    }
    if (-not $window) { throw 'the application opened no window within 120 s' }
    Start-Sleep -Seconds 8                                  # let the sign-in screen paint before the picture
    Ok "window open: '$($proc.MainWindowTitle)'"
    return $proc
}

function Close-InstalledApp($Proc) {
    $Proc.Refresh()
    if (-not $Proc.HasExited) {
        $null = $Proc.CloseMainWindow()
        if (-not $Proc.WaitForExit(90000)) { throw 'the application did not end within 90 s after its window was closed' }
    }
    $left = @()
    $deadline = (Get-Date).AddSeconds(45)
    do {
        $left = @(Get-Process -Name 'sentinel-backend' -ErrorAction SilentlyContinue)
        if ($left.Count -eq 0) { break }
        Start-Sleep -Seconds 3
    } while ((Get-Date) -lt $deadline)
    if ($left.Count -ne 0) {
        $left | Stop-Process -Force -ErrorAction SilentlyContinue
        throw "$($left.Count) AI server process(es) were still running 45 s after the application closed: the next update could not replace its files"
    }
    Ok 'window closed: the application ended and left no AI server process behind'
}

function Stop-Everything {
    Get-Process -Name $AppName, 'sentinel-backend' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}

# ---------------------------------------------------------------------------------------------
$Installer = (Resolve-Path -LiteralPath $Installer).Path
Write-Host "install test: $(Split-Path -Leaf $Installer), expected version $Version"
if ($null -ne (Find-Install)) { throw 'the application is already installed here: this test is for a clean build machine' }
if (Test-Path -LiteralPath $DataDir) { throw "the data folder $DataDir already exists: this test is for a clean build machine" }

$passed = $false
try {
    # 1 to 6: the default folder
    Write-Host 'A. install for the current user, default folder'
    $install = Install-App ''
    if (Test-Path -LiteralPath (Join-Path $env:APPDATA $AppName)) {
        throw "the installer made the folder %APPDATA%\$AppName again: the application never uses it"
    }
    $app = Start-InstalledApp $install
    Save-Shot 'first_start_default_folder'
    $backendLog = Join-Path $DataDir 'logs\backend.log'
    if (-not (Test-Path -LiteralPath $backendLog)) { throw "the file $backendLog is missing (the admin guide sends the installer there for the first password)" }
    $password = Test-FirstSignIn $Base @($backendLog)
    Close-InstalledApp $app
    Uninstall-App $install

    # 7: a folder with Cyrillic letters and a space
    Write-Host 'B. install again, into a folder with Cyrillic letters'
    $target = Join-Path $env:USERPROFILE ("$Cyr1 $Cyr2\$AppName")
    $install = Install-App $target
    $app = Start-InstalledApp $install
    Save-Shot 'start_from_cyrillic_folder'
    $login = Invoke-Api 'POST' "$Base/auth/login" @{ username = 'admin'; password = $password }
    if ($login.Status -ne 200 -or -not $login.Json.access_token) { throw "after the reinstall the administrator chosen before cannot sign in: HTTP $($login.Status)" }
    $worklist = Invoke-Api 'GET' "$Base/studies" $null $login.Json.access_token
    if ($worklist.Status -ne 200) { throw "after the reinstall: /studies HTTP $($worklist.Status)" }
    Ok 'a reinstall keeps the accounts: the administrator signs in with the password chosen before'
    Close-InstalledApp $app

    # 8: the installed AI server on a data folder with Cyrillic letters
    Write-Host 'C. the installed AI server on a data folder with Cyrillic letters'
    $cyrData = Join-Path $env:USERPROFILE ("$Cyr1 $Cyr2\$Cyr3")
    New-Item -ItemType Directory -Path $cyrData -Force | Out-Null
    $outLog = Join-Path ([System.IO.Path]::GetTempPath()) 'install-test-backend.out.log'
    $errLog = Join-Path ([System.IO.Path]::GetTempPath()) 'install-test-backend.err.log'
    $env:SENTINEL_DATA_DIR = $cyrData
    $env:SENTINEL_REQUIRE_AUTH = '1'
    $env:SENTINEL_HOSPITAL_BUILD = '1'
    $env:SENTINEL_MODELS_DIR = $install.Models
    $server = Start-Process -FilePath $install.Backend -ArgumentList @('--host', '127.0.0.1', '--port', '8791') `
        -PassThru -NoNewWindow -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $null = $server.Handle
    try {
        $health = Wait-Health 'http://127.0.0.1:8791' $StartTimeoutS $server
        if ($null -eq $health) {
            Show-LogTail $errLog; Show-LogTail $outLog
            throw 'the installed AI server did not start on a data folder with Cyrillic letters'
        }
        if (-not (Test-Path -LiteralPath (Join-Path $cyrData 'sentinel.db'))) {
            throw 'the AI server made no database in the data folder with Cyrillic letters it was given'
        }
        $dayLogs = @(Get-ChildItem -LiteralPath (Join-Path $cyrData 'logs') -Filter 'sentinel_*.log' -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
        $null = Test-FirstSignIn 'http://127.0.0.1:8791' (@($dayLogs) + @($errLog, $outLog))
        Ok 'database, log files and sign-in work under a path with Cyrillic letters'
    } finally {
        if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
        foreach ($name in 'SENTINEL_DATA_DIR', 'SENTINEL_REQUIRE_AUTH', 'SENTINEL_HOSPITAL_BUILD', 'SENTINEL_MODELS_DIR') {
            Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 6
    }

    # 9
    Uninstall-App $install
    $passed = $true
    Write-Host 'INSTALL TEST OK'
} finally {
    if (-not $passed) {
        Save-Shot 'at_failure'
        Show-LogTail (Join-Path $DataDir 'logs\backend.log')
        Stop-Everything
    }
}
