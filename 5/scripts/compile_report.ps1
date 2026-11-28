$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$projectPython = Join-Path $projectRoot '1_preprocesssinng and EDA/.venv313/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
Push-Location $projectRoot
try {
    & $projectPython '5/scripts/build_latex_report.py'
    if ($LASTEXITCODE -ne 0) { throw 'Report source generation failed.' }
    New-Item -ItemType Directory -Force -Path '5/support/report_build' | Out-Null
    & tectonic --keep-logs --outdir '5/support/report_build' 'Air_Quality_Project_Report.tex'
    if ($LASTEXITCODE -ne 0) { throw 'LaTeX compilation failed. Install Tectonic if unavailable.' }
    Copy-Item -LiteralPath '5/support/report_build/Air_Quality_Project_Report.pdf' -Destination 'Air_Quality_Project_Report.pdf' -Force
} finally {
    Pop-Location
}
