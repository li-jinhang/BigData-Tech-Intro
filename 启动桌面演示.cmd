@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$config = if (Test-Path -LiteralPath 'settings.local.json') { 'settings.local.json' } else { 'settings.example.json' };" ^
  "$pythonw = (Get-Content -Raw -Encoding UTF8 -LiteralPath $config | ConvertFrom-Json).desktop_pythonw;" ^
  "Start-Process -FilePath $pythonw -ArgumentList 'desktop.py' -WorkingDirectory (Get-Location).Path"
set "launch_status=%errorlevel%"
popd
exit /b %launch_status%
