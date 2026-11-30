# Build the project report PDF (Windows PowerShell). Needs a TeX distribution with pdflatex + latexmk (MiKTeX or TeX Live).
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$py = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $py)) { $py = 'python' }
& $py 5/scripts/build_latex_report.py
New-Item -ItemType Directory -Force -Path '5/support/report_build' | Out-Null
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=5/support/report_build Air_Quality_Project_Report.tex
if ($LASTEXITCODE -ne 0) { throw 'LaTeX compilation failed: see 5/support/report_build/Air_Quality_Project_Report.log' }
Copy-Item -LiteralPath '5/support/report_build/Air_Quality_Project_Report.pdf' -Destination 'Air_Quality_Project_Report.pdf' -Force
