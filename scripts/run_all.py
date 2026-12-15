"""Rebuild every result and figure from the committed data snapshot (~2 minutes)."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for s in ["stage1_returns.py", "stage2_baseline_models.py", "stage3_vol_models.py",
          "stage4_var_backtests.py", "stage5_es_backtest.py"]:
    print(f"\n===== {s} =====", flush=True)
    out = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE, check=True,
                         capture_output=True, text=True).stdout
    print(out)
    (HERE.parent / "results" / (s.split("_")[0] + "_console_output.txt")).write_text(out)
