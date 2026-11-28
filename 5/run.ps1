$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '1_preprocesssinng and EDA/.venv313/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { $pythonPath = 'python' }
& $pythonPath -m streamlit run (Join-Path $PSScriptRoot 'app.py') --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
