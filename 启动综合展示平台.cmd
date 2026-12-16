@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
  "$candidates = New-Object System.Collections.Generic.List[string];" ^
  "if (Test-Path -LiteralPath 'settings.local.json') {" ^
  "  try {" ^
  "    $cfg = Get-Content -Raw -Encoding UTF8 -LiteralPath 'settings.local.json' | ConvertFrom-Json;" ^
  "    if ($cfg.desktop_pythonw) {" ^
  "      $p = Join-Path (Split-Path $cfg.desktop_pythonw -Parent) 'python.exe';" ^
  "      if (Test-Path -LiteralPath $p) { $candidates.Add($p) }" ^
  "    }" ^
  "  } catch {}" ^
  "}" ^
  "foreach ($rel in @('.venv\Scripts\python.exe','venv\Scripts\python.exe')) {" ^
  "  if (Test-Path -LiteralPath $rel) { $candidates.Add((Resolve-Path $rel).Path) }" ^
  "}" ^
  "foreach ($cmd in (Get-Command python -All -ErrorAction SilentlyContinue)) {" ^
  "  if ($cmd.Source -and (Test-Path -LiteralPath $cmd.Source)) { $candidates.Add($cmd.Source) }" ^
  "}" ^
  "$py = $null; $seen = @{};" ^
  "foreach ($c in $candidates) {" ^
  "  $k = $c.ToLowerInvariant(); if ($seen[$k]) { continue }; $seen[$k] = $true;" ^
  "  & $c -c 'import numpy, scipy, pyarrow, requests' 2>$null;" ^
  "  if ($LASTEXITCODE -eq 0) { $py = $c; break }" ^
  "}" ^
  "if (-not $py -and $candidates.Count -gt 0) { $py = $candidates[0] }" ^
  "if (-not $py) { Write-Host '[ERROR] Python not found.'; exit 1 }" ^
  "Write-Host ('[GitHubRec Studio] Python: ' + $py);" ^
  "& $py 'studio.py' '--host' '127.0.0.1' '--port' '8788' '--open';" ^
  "if ($LASTEXITCODE -ne 0) {" ^
  "  Write-Host '';" ^
  "  Write-Host ('[ERROR] Startup failed. If packages are missing, run: ' + $py + ' -m pip install fastapi uvicorn numpy scipy pyarrow requests');" ^
  "  exit $LASTEXITCODE" ^
  "}"
if errorlevel 1 pause
popd
endlocal
