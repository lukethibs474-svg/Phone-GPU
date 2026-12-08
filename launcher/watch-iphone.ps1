# Prints the iPhones plugged into this laptop by USB, every 10 seconds, for the PhoneGPU app's
# automatic renewal of the iPhone app. One line per check: "IPHONES <serial>,<serial>" (empty when
# none). Windows lists only devices that are plugged in right now under Win32_PnPEntity.
$ErrorActionPreference = 'SilentlyContinue'
while ($true) {
    $ids = @(Get-CimInstance Win32_PnPEntity -Filter "PNPDeviceID LIKE 'USB\\VID_05AC&PID_12%'" |
        ForEach-Object { $_.PNPDeviceID } |
        Where-Object { $_ -notmatch '&MI_' } |
        ForEach-Object { ($_ -split '\\')[-1] })
    [Console]::Out.WriteLine('IPHONES ' + ($ids -join ','))
    [Console]::Out.Flush()
    Start-Sleep -Seconds 10
}
