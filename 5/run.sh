#!/usr/bin/env bash
# Launch the forecast dashboard (Linux/macOS). Uses the project venv if present.
cd "$(dirname "$0")/.." || exit 1
PY=python; [ -x .venv/bin/python ] && PY=.venv/bin/python
[ -f 5/artifacts/replay.parquet ] || "$PY" 5/scripts/export_app_data.py
exec "$PY" -m streamlit run 5/app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
