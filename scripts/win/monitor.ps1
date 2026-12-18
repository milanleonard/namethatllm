# Every 30 s: GPU memory/util, C:\ntl-train's python processes' working set and private bytes, host available and
# committed memory -> C:\ntl-train\logs\monitor.csv. Watchdog: three samples in a row with host available memory under
# 0.25 GB, committed memory over 95% of the commit limit, or the GPU over 15.5 GB (where Windows starts spilling GPU
# memory into RAM) stop the run (logs\watchdog.log). The RAM floor is low on purpose: the owner lets Windows page the
# desktop (Firefox) out to make room (PolyTrader's monitor stops at 1.5 GB).
$log = "C:\ntl-train\logs\monitor.csv"
if (-not (Test-Path $log)) { "time,gpu_used_mib,gpu_util,py_ws_gb,py_private_gb,host_avail_gb,host_commit_gb" | Out-File -Encoding ascii $log }
$bad = 0
while ($true) {
    $g = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) -split ",\s*"
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.ExecutablePath -like "C:\ntl-train\*" }
    $ws = ($p | Measure-Object WorkingSetSize -Sum).Sum / 1GB
    $pv = ($p | Measure-Object PrivatePageCount -Sum).Sum / 1GB
    $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $av, $cm = ($m.AvailableMBytes / 1KB), ($m.CommittedBytes / 1GB)
    "{0},{1},{2},{3:N2},{4:N2},{5:N2},{6:N2}" -f (Get-Date -Format s), $g[0], $g[1], $ws, $pv, $av, $cm | Out-File -Append -Encoding ascii $log
    $lim = $m.CommitLimit / 1GB
    if ($p -and ($av -lt 0.25 -or $cm -gt 0.95 * $lim -or [int]$g[0] -gt 15500)) { $bad += 1 } else { $bad = 0 }
    if ($bad -ge 3) {
        $msg = "$(Get-Date -Format s) FAILED: watchdog stopped the run (host available $([math]::Round($av,2)) GB, committed $([math]::Round($cm,1)) of $([math]::Round($lim,1)) GB, GPU $($g[0]) MiB)"
        foreach ($f in "watchdog.log", "run.log", "FAILED.txt") { $msg | Out-File -Append -Encoding ascii "C:\ntl-train\logs\$f" }
        $r = "C:\ntl-train\logs\run.pid"
        if (Test-Path $r) { & taskkill /T /F /PID (Get-Content $r) 2>$null | Out-Null; Remove-Item $r }
        $p | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        $bad = 0
    }
    Start-Sleep 30
}
