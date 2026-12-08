# Installs the PhoneGPU AI app on a USB-connected iPhone, signed with your own Apple ID (free).
# Started by the PhoneGPU app's "Install the iPhone app" button, which has already fetched the
# latest build (tools\impactor\PhoneGPUAI.ipa). Signing and installing is done by Impactor's
# plumesign (MIT, https://github.com/claration/impactor). Your Apple ID and password are typed
# here, into plumesign, and go only to Apple.

# 'Continue', not 'Stop': plumesign logs to stderr, which Windows PowerShell would treat as a failure.
$ErrorActionPreference = 'Continue'
# Never close the window on an unexpected error: show it and wait.
trap {
    Write-Host ''
    Write-Host "Something went wrong: $_" -ForegroundColor Red
    Read-Host 'Press Enter to close'
    exit 1
}
$Root = Split-Path -Parent $PSScriptRoot
$Tool = Join-Path $Root 'tools\impactor\plumesign.exe'
$Ipa = Join-Path $Root 'tools\impactor\PhoneGPUAI.ipa'
$Done = Join-Path $Root 'tools\impactor\last-install.json'
$Host.UI.RawUI.WindowTitle = 'Install PhoneGPU AI on the iPhone'

function Stop-WithMessage($msg) {
    Write-Host ''
    Write-Host $msg -ForegroundColor Red
    Write-Host ''
    Read-Host 'Press Enter to close'
    exit 1
}

if (-not (Test-Path $Tool)) { Stop-WithMessage "plumesign.exe is missing from tools\impactor." }
if (-not (Test-Path $Ipa)) { Stop-WithMessage "The iPhone app build is missing. Press the install button in PhoneGPU again." }

Write-Host ''
Write-Host 'PhoneGPU AI - install on the iPhone' -ForegroundColor Cyan
Write-Host '-----------------------------------'
Write-Host 'Before you go on:'
Write-Host '  1. The iPhone is plugged into this laptop with its cable and unlocked.'
Write-Host '  2. If the iPhone asks "Trust This Computer?", tap Trust.'
Write-Host ''

# Sign in to Apple once; plumesign remembers the account.
$accounts = (& $Tool account list 2>&1 | ForEach-Object { "$_" } | Out-String)
if ($accounts -notmatch '@') {
    Write-Host 'Sign in with your Apple ID (a free one works). It is used to sign the app for your own iPhone.' -ForegroundColor Yellow
    Write-Host 'If Apple asks for a code, it appears on your iPhone or other Apple devices.'
    Write-Host ''
    $appleId = ''
    while ($appleId -notmatch '@') { $appleId = "$(Read-Host 'Apple ID email')".Trim() }
    Write-Host 'Now your Apple ID password (it is not shown while you type):'
    & $Tool account login -u $appleId
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage 'Signing in to Apple did not work. Check the Apple ID and password and try again.' }
} else {
    Write-Host 'Using your saved Apple ID.'
}

Write-Host ''
Write-Host 'Signing the app and installing it on the iPhone (about a minute)...' -ForegroundColor Yellow
& $Tool sign --package $Ipa --apple-id --register-and-install
if ($LASTEXITCODE -ne 0) {
    Stop-WithMessage ("Installing did not work.`n" +
        "- Is the iPhone plugged in, unlocked and set to trust this computer?`n" +
        "- A free Apple ID allows 3 sideloaded apps on a phone at once: delete one you don't use.`n" +
        "- If it says the device is not found, open the Apple Devices app once so Windows sees the iPhone.")
}

@{ installed = (Get-Date).ToUniversalTime().ToString('o') } | ConvertTo-Json | Set-Content -Encoding utf8 $Done

Write-Host ''
Write-Host 'Installed!' -ForegroundColor Green
Write-Host ''
Write-Host 'The first time only, on the iPhone:'
Write-Host '  1. Settings > Privacy & Security > Developer Mode: turn it on, restart the iPhone, confirm.'
Write-Host '  2. Settings > General > VPN & Device Management: tap your Apple ID under Developer App, then Trust.'
Write-Host '  3. Open "PhoneGPU AI". Allow it to find devices on your local network when asked.'
Write-Host ''
Write-Host 'With a free Apple ID the app works for 7 days; press the install button again to renew it.'
Write-Host ''
Read-Host 'Press Enter to close'
