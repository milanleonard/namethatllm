# detach.ps1 "COMMAND LINE" [PIDFILE]: starts a command detached from the SSH session (WMI, no admin), so it outlives it;
# its PID goes to C:\ntl-train\logs\PIDFILE (run.pid: monitor.ps1's watchdog and stop.ps1 stop that process tree).
param([Parameter(Mandatory)][string]$CommandLine, [string]$PidFile = "run.pid")
New-Item -ItemType Directory -Force C:\ntl-train\logs | Out-Null
$p = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = $CommandLine; CurrentDirectory = "C:\ntl-train"}
$p.ProcessId | Out-File -Encoding ascii "C:\ntl-train\logs\$PidFile"
"started $($p.ProcessId)"
