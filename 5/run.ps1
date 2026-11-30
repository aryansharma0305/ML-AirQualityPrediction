# Launch the forecast dashboard (Windows PowerShell). Uses the project venv if present.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $py)) { $py = 'python' }
if (-not (Test-Path '5/artifacts/replay.parquet')) { & $py 5/scripts/export_app_data.py }
& $py -m streamlit run 5/app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
