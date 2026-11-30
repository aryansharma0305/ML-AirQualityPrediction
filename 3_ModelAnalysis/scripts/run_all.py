"""Run stage 3 end to end (~1 h). Needs stage 2 outputs."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for step in ["01_baselines.py", "02_pca.py", "03_tune.py", "04_benchmark.py", "05_scenarios.py", "06_figures.py", "build_notebook.py"]:
    print(f"\n=== {step}", flush=True)
    sys.argv = [step]
    runpy.run_path(str(HERE / step), run_name="__main__")
