"""Run stage 2 end to end: features -> leakage audit -> selection -> notebook. Needs stage 1 outputs."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for step in ["01_build_features.py", "02_leakage_audit.py", "03_select_features.py", "04_validation_design.py", "build_notebook.py"]:
    print(f"\n=== {step}", flush=True)
    runpy.run_path(str(HERE / step), run_name="__main__")
