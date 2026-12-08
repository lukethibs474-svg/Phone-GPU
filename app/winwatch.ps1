# Reports, once a second as one JSON line, which window is in front and how much of the
# laptop's 3D GPU each process is using (the same Windows counters Task Manager reads).
# Read-only: it changes nothing on the system.

$ErrorActionPreference = 'SilentlyContinue'
Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class PhoneGpuFg {
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hwnd, StringBuilder text, int max);
}
"@

while ($true) {
    $hwnd = [PhoneGpuFg]::GetForegroundWindow()
    [uint32]$fgPid = 0
    [void][PhoneGpuFg]::GetWindowThreadProcessId($hwnd, [ref]$fgPid)
    $sb = New-Object System.Text.StringBuilder 512
    [void][PhoneGpuFg]::GetWindowText($hwnd, $sb, 512)
    $proc = Get-Process -Id $fgPid

    # 3D engine utilization per process. Instance names look like "pid_1234_luid_..._engtype_3D".
    $perPid = @{}
    $total = 0.0
    $sample = Get-Counter -Counter '\GPU Engine(*engtype_3D)\Utilization Percentage' -SampleInterval 1 -MaxSamples 1
    if ($sample) {
        foreach ($c in $sample.CounterSamples) {
            if ($c.InstanceName -match '^pid_(\d+)_') {
                $p = [int]$Matches[1]
                $perPid[$p] = [double]$perPid[$p] + $c.CookedValue
                $total += $c.CookedValue
            }
        }
    } else {
        Start-Sleep -Seconds 1
    }

    $top = $perPid.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 8 |
        ForEach-Object { @{ pid = $_.Key; gpu = [math]::Round($_.Value, 1) } }

    $line = @{
        pid      = $fgPid
        name     = if ($proc) { $proc.ProcessName } else { '' }
        title    = $sb.ToString()
        gpu      = if ($perPid.ContainsKey([int]$fgPid)) { [math]::Round($perPid[[int]$fgPid], 1) } else { 0 }
        gpuTotal = [math]::Round([math]::Min(100, $total), 1)
        counters = [bool]$sample
        top      = @($top)
    } | ConvertTo-Json -Compress -Depth 4
    [Console]::Out.WriteLine($line)
    [Console]::Out.Flush()
}
