# Runs a game or 3D app on the iPhone's GPU.
#
#   Vulkan apps   run directly on the PhoneGPU Vulkan driver.
#   DirectX 9/10/11 games   go through DXVK (open-source DirectX -> Vulkan), which this script
#                           downloads once and places next to the game's .exe (originals backed up).
#
# Usage:  Run on Phone.bat [game.exe] [game arguments...]
#         Run on Phone.bat -Restore game.exe     (put the game's original DLLs back)
#         Run on Phone.bat -Vulkan|-DX game.exe  (skip the automatic API detection)
# Steam:  set the game's Launch Options to   "<this folder>\Run on Phone.bat" %command%

# No param() block on purpose: game arguments such as -dx11 must pass through untouched.
# Launcher options come first:  -Restore  -Vulkan  -DX
$Restore = $false
$Api = 'auto'
$Rest = @($args)
while ($Rest.Count -gt 0 -and "$($Rest[0])" -match '^-(Restore|Vulkan|DX)$') {
    switch ($Matches[1]) { 'Restore' { $Restore = $true } 'Vulkan' { $Api = 'vulkan' } 'DX' { $Api = 'dx' } }
    $Rest = @($Rest | Select-Object -Skip 1)
}

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$IcdJson = Join-Path $Root 'icd\phonegpu_icd.json'
$IcdDll = Join-Path $Root 'icd\bin\phonegpu_icd.dll'
$DxvkVersion = '1.10.3'   # the last DXVK that runs on Vulkan 1.1, which is what the phone driver offers
$DxvkUrl = "https://github.com/doitsujin/dxvk/releases/download/v$DxvkVersion/dxvk-$DxvkVersion.tar.gz"
$DxvkDir = Join-Path $Root "tools\dxvk\dxvk-$DxvkVersion"
$LogDir = Join-Path $Root 'logs'
$Marker = 'phonegpu-dxvk.txt'

function Say($text, $color = 'Gray') { Write-Host $text -ForegroundColor $color }
function Fail($text) {
    Say $text 'Red'
    Read-Host 'Press Enter to close' | Out-Null
    exit 1
}

# ------------------------------------------------------------------ which program
$Game = $null
$GameArgs = @()
if ($Rest -and $Rest.Count -gt 0) {
    $Game = $Rest[0]
    if ($Rest.Count -gt 1) { $GameArgs = $Rest[1..($Rest.Count - 1)] }
}
if (-not $Game) {
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = 'Pick the game or app to run on your iPhone GPU'
    $dlg.Filter = 'Programs (*.exe)|*.exe'
    if ($dlg.ShowDialog() -ne 'OK') { exit 0 }
    $Game = $dlg.FileName
}
$Game = $Game.Trim('"')
if (-not (Test-Path -LiteralPath $Game)) { Fail "Can't find $Game" }
$Game = (Resolve-Path -LiteralPath $Game).Path
$GameDir = Split-Path -Parent $Game
$GameName = [IO.Path]::GetFileNameWithoutExtension($Game)

# ------------------------------------------------------------------ undo
function Remove-Dxvk {
    $m = Join-Path $GameDir $Marker
    if (-not (Test-Path -LiteralPath $m)) { Say 'PhoneGPU has not changed this game folder.'; return }
    foreach ($dll in Get-Content -LiteralPath $m) {
        $path = Join-Path $GameDir $dll
        $backup = "$path.phonegpu-backup"
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
        if (Test-Path -LiteralPath $backup) { Rename-Item -LiteralPath $backup -NewName $dll }
    }
    Remove-Item -LiteralPath $m -Force
    Say "Restored the original files in $GameDir" 'Green'
}
if ($Restore) { Remove-Dxvk; Read-Host 'Press Enter to close' | Out-Null; exit 0 }

# ------------------------------------------------------------------ what kind of program
function Get-Bitness($path) {
    $fs = [IO.File]::OpenRead($path)
    try {
        $br = New-Object IO.BinaryReader($fs)
        $fs.Position = 0x3C
        $fs.Position = $br.ReadInt32() + 4
        switch ($br.ReadUInt16()) { 0x8664 { 64 } 0x14c { 32 } 0xAA64 { 'arm64' } default { 0 } }
    } finally { $fs.Dispose() }
}

# Graphics APIs are named in a program's import table (or in its engine DLL, e.g. UnityPlayer.dll).
function Get-Apis {
    $found = @{}
    $files = @(Get-Item -LiteralPath $Game) + @(Get-ChildItem -LiteralPath $GameDir -Filter *.dll -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -lt 200MB -and $_.Name -notmatch '^(d3d\d+|d3d10core|d3d10_1|dxgi|vulkan-1)\.dll$' })
    foreach ($f in $files) {
        $text = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($f.FullName)).ToLowerInvariant()
        foreach ($api in 'd3d12.dll', 'd3d11.dll', 'd3d10.dll', 'd3d10_1.dll', 'd3d9.dll', 'vulkan-1.dll') {
            if ($text.Contains($api)) { $found[$api] = $true }
        }
    }
    $found
}

$bits = Get-Bitness $Game
if ($bits -ne 64 -and $bits -ne 32) {
    Fail "$GameName.exe isn't a program the phone driver can run (detected: $bits-bit)."
}

if ($Api -eq 'auto') {
    $apis = Get-Apis
    $dx = $apis['d3d11.dll'] -or $apis['d3d10.dll'] -or $apis['d3d10_1.dll'] -or $apis['d3d9.dll']
    if ($dx) { $Api = 'dx' }
    elseif ($apis['vulkan-1.dll']) { $Api = 'vulkan' }
    elseif ($apis['d3d12.dll']) {
        Fail ("$GameName uses DirectX 12 only. DirectX 12 needs vkd3d-proton, which needs Vulkan 1.3 features the phone " +
            "driver doesn't have yet. If the game has a DirectX 11 mode (often a -dx11 launch option), use that.")
    }
    else {
        Say "Couldn't tell which graphics API $GameName uses."
        $a = Read-Host 'Type V for Vulkan or D for DirectX 9/10/11'
        $Api = if ($a -match '^[vV]') { 'vulkan' } else { 'dx' }
    }
    if ($Api -eq 'dx' -and $apis['d3d12.dll']) {
        Say 'This game also has a DirectX 12 renderer. If it picks DX12, start it in DX11 mode (often a -dx11 launch option).' 'Yellow'
    }
}

# ------------------------------------------------------------------ 32-bit or 64-bit program?
# A 32-bit program loads a 32-bit Vulkan driver and 32-bit DXVK, so pick by the exe's PE header.
$Is32 = ($bits -eq 32)
if ($Is32) {
    Say 'This is a 32-bit program: using the 32-bit phone driver.' 'DarkGray'
    $IcdJson = Join-Path $Root 'icd\phonegpu_icd32.json'
    $IcdDll = Join-Path $Root 'icd\bin\phonegpu_icd32.dll'
}

# ------------------------------------------------------------------ the phone must be connected
if (-not (Test-Path -LiteralPath $IcdDll)) { Fail "The phone driver is missing ($IcdDll). Build it with icd\build.ps1." }

function Get-ReadyPhone {
    try {
        $s = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/status' -TimeoutSec 2
        return @($s.workers | Where-Object { $_.ready -and -not $_.native }).Count   # the iPhone app's AI link is not a GPU
    } catch { return -1 }
}

$ready = Get-ReadyPhone
if ($ready -lt 0) {
    Say 'Starting PhoneGPU...' 'Cyan'
    Start-Process -FilePath (Join-Path $Root 'PhoneGPU.bat') -WorkingDirectory $Root -WindowStyle Minimized
    Say 'In the PhoneGPU window, turn the switch on and scan the QR code with your iPhone.'
}
if ($ready -le 0) {
    Say 'Waiting for your iPhone: open the PhoneGPU page in Safari and tap Start. (Ctrl+C to give up)' 'Cyan'
    while ((Get-ReadyPhone) -le 0) { Start-Sleep -Seconds 1 }
}
Say 'iPhone GPU connected.' 'Green'

# ------------------------------------------------------------------ DirectX: DXVK
if ($Api -eq 'dx') {
    $x64 = Join-Path $DxvkDir 'x64'
    $dllDir = if ($Is32) { Join-Path $DxvkDir 'x32' } else { $x64 }
    if (-not (Test-Path -LiteralPath (Join-Path $x64 'd3d11.dll'))) {
        Say ''
        Say "DirectX games need DXVK $DxvkVersion, a free open-source DirectX-to-Vulkan translator (about 9 MB)."
        Say "It comes from $DxvkUrl"
        $ok = Read-Host 'Download it now? (Y/N)'
        if ($ok -notmatch '^[yY]') { Fail 'DXVK not downloaded, so this DirectX game cannot run on the phone.' }
        $tmp = Join-Path $env:TEMP "dxvk-$DxvkVersion.tar.gz"
        Say 'Downloading...'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $DxvkUrl -OutFile $tmp -UseBasicParsing
        $dest = Join-Path $Root 'tools\dxvk'
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
        & tar.exe -xzf $tmp -C $dest
        Remove-Item -LiteralPath $tmp -Force
        if (-not (Test-Path -LiteralPath (Join-Path $x64 'd3d11.dll'))) { Fail 'The DXVK download did not unpack as expected.' }
        Say 'DXVK ready.' 'Green'
    }

    # Put DXVK's DLLs next to the game. Windows loads DLLs from the program's folder first.
    $installed = @()
    $m = Join-Path $GameDir $Marker
    if (Test-Path -LiteralPath $m) { $installed = @(Get-Content -LiteralPath $m) }
    try {
        foreach ($src in Get-ChildItem -LiteralPath $dllDir -Filter *.dll) {
            $dst = Join-Path $GameDir $src.Name
            if ($installed -notcontains $src.Name) {
                if (Test-Path -LiteralPath $dst) { Rename-Item -LiteralPath $dst -NewName "$($src.Name).phonegpu-backup" }
                $installed += $src.Name
                Set-Content -LiteralPath $m -Value $installed -Encoding ASCII
            }
            Copy-Item -LiteralPath $src.FullName -Destination $dst -Force
        }
    } catch {
        Fail ("Couldn't write to $GameDir ($($_.Exception.Message)). Games under Program Files may need this " +
            'launcher run as administrator.')
    }
    Say "DXVK is in the game folder. To undo: Run on Phone.bat -Restore `"$Game`"" 'DarkGray'
}

# ------------------------------------------------------------------ run it
# Steam games: started straight from their .exe, most ask Steam to start them instead (and then
# they'd run on the laptop's GPU). Telling them their Steam id keeps them here; Steam must run.
$SteamAppId = "$env:PHONEGPU_STEAM_APPID".Trim()
if ($SteamAppId -match '^\d+$') {
    $env:SteamAppId = $SteamAppId
    $env:SteamGameId = $SteamAppId
    $idFile = Join-Path $GameDir 'steam_appid.txt'
    if (-not (Test-Path -LiteralPath $idFile)) {
        try { Set-Content -LiteralPath $idFile -Value $SteamAppId -Encoding ascii -NoNewline } catch {
            Say "Could not write steam_appid.txt next to the game ($($_.Exception.Message)); it may restart through Steam." 'Yellow'
        }
    }
    if (-not (Get-Process -Name steam -ErrorAction SilentlyContinue)) {
        $steamExe = (Get-ItemProperty 'HKCU:\Software\Valve\Steam' -ErrorAction SilentlyContinue).SteamExe
        if ($steamExe -and (Test-Path -LiteralPath $steamExe)) {
            Say 'Starting Steam (the game needs it running)...' 'Cyan'
            Start-Process -FilePath $steamExe -ArgumentList '-silent'
            for ($i = 0; $i -lt 30 -and -not (Get-Process -Name steamwebhelper -ErrorAction SilentlyContinue); $i++) { Start-Sleep -Seconds 1 }
            Start-Sleep -Seconds 5   # let Steam sign in
        } else {
            Say 'Steam is not running; start Steam if the game asks for it.' 'Yellow'
        }
    }
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$env:VK_DRIVER_FILES = $IcdJson       # only the phone driver is visible to the game
$env:VK_ICD_FILENAMES = $IcdJson      # same, for older Vulkan loaders
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'   # overlays (Steam, OBS, RTSS) expect a desktop GPU driver
$env:PHONEGPU_COMPAT = '1'            # accept everything real games ask for; skip what the phone can't draw yet
$env:PHONEGPU_LOG_FILE = Join-Path $LogDir "$GameName-icd.log"   # the driver writes here even if the game replaces stderr
if (-not $env:PHONEGPU_ICD_LOG) { $env:PHONEGPU_ICD_LOG = '1' }   # per-job timing in the driver log (logs\<game>-driver.log)
$env:DXVK_LOG_PATH = $LogDir
$env:DXVK_LOG_LEVEL = 'info'
$env:DXVK_STATE_CACHE = '0'
$env:DXVK_HUD = if ($env:PHONEGPU_HUD) { 'fps,devinfo' } else { $null }

$stderr = Join-Path $LogDir "$GameName-driver.log"
Say "Starting $GameName on the iPhone GPU..." 'Cyan'
$startArgs = @{ FilePath = $Game; WorkingDirectory = $GameDir; PassThru = $true; RedirectStandardError = $stderr }
if ($GameArgs.Count -gt 0) { $startArgs.ArgumentList = $GameArgs }
$p = Start-Process @startArgs
$null = $p.Handle   # Windows PowerShell only keeps the exit code if the handle was opened
$p.WaitForExit()

if ($p.ExitCode -ne 0) {
    Say ''
    Say "$GameName stopped with code $($p.ExitCode)." 'Yellow'
    Say "Driver log: $stderr"
    if ($Api -eq 'dx') { Say "DXVK logs:  $LogDir\$GameName`_d3d11.log (or _d3d9 / _dxgi)" }
    Say 'Common causes: the game uses a feature the phone driver skips or lacks (see README), anti-cheat blocking the driver, or the game relaunching itself through Steam (use the Steam Launch Options line at the top of this script).'
    Read-Host 'Press Enter to close' | Out-Null
}
