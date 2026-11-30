#!/usr/bin/env bash
# Build the project report PDF (Linux/macOS). Needs pdflatex + latexmk (TeX Live).
set -e
cd "$(dirname "$0")/../.."
PY=python; [ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" 5/scripts/build_latex_report.py
mkdir -p 5/support/report_build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=5/support/report_build Air_Quality_Project_Report.tex > 5/support/report_build/latexmk.log 2>&1 \
  || { tail -40 5/support/report_build/Air_Quality_Project_Report.log; exit 1; }
cp 5/support/report_build/Air_Quality_Project_Report.pdf Air_Quality_Project_Report.pdf
echo "Air_Quality_Project_Report.pdf ($(pdfinfo Air_Quality_Project_Report.pdf 2>/dev/null | grep Pages | awk '{print $2}') pages)"
