"""Run stage 4 end to end, one analysis at a time (~1.2 h). Needs stage 3 outputs (models + predictions)."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for step in ["01_ablation.py", "02_errors.py", "03_explain.py", "04_efficiency.py", "05_ablation_figure.py", "build_notebook.py"]:
    print(f"\n=== {step}", flush=True)
    sys.argv = [step]
    runpy.run_path(str(HERE / step), run_name="__main__")
