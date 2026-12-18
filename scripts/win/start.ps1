# start.ps1 CMDFILE: starts the watchdog monitor (if it is not running) and C:\ntl-train\repo\scripts\win\CMDFILE, both
# detached (detach.ps1), so they outlive the SSH session. stop.ps1 stops both.
param([Parameter(Mandatory)][string]$CmdFile)
$w = "C:\ntl-train\repo\scripts\win"
$mp = "C:\ntl-train\logs\monitor.pid"
if (-not ((Test-Path $mp) -and (Get-Process -Id (Get-Content $mp) -ErrorAction SilentlyContinue))) {
    & "$w\detach.ps1" "powershell -NoProfile -ExecutionPolicy Bypass -File $w\monitor.ps1" monitor.pid
}
& "$w\detach.ps1" "cmd /c $w\$CmdFile" run.pid
