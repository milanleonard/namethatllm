# Stops the run (driver and its train.py processes) and the monitor.
foreach ($f in "run.pid", "monitor.pid") {
    $p = "C:\ntl-train\logs\$f"
    if (Test-Path $p) { & taskkill /T /F /PID (Get-Content $p) 2>$null; Remove-Item $p }
}
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.ExecutablePath -like "C:\ntl-train\*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
