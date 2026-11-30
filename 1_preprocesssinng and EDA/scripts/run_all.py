"""Run stage 1 end to end: clean -> EDA -> missingness -> imputation -> notebook."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for step in ["01_clean.py", "02_eda.py", "03_missingness.py", "04_imputation.py", "build_notebook.py"]:
    print(f"\n=== {step}", flush=True)
    runpy.run_path(str(HERE / step), run_name="__main__")
