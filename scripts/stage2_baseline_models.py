"""Stage 2: historical simulation, normal and Student-t VaR / ES on a rolling
500-day window. One-day horizon, VaR at 99%, ES at 97.5%."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, RES, WINDOW, portfolio_pct
from varbt.models import historical_simulation, normal_model, student_t_model

r = portfolio_pct()
loss = -r
models = [historical_simulation(r, WINDOW), normal_model(r, WINDOW), student_t_model(r, WINDOW)]
keys = ["hs", "normal", "student_t"]
start, end = models[0].table.index[0].date(), models[0].table.index[-1].date()
print(f"Forecast days: {start} to {end}, {len(models[0].table)} days "
      f"(first {WINDOW} return days are the first window)")

rows = []
for k, m in zip(keys, models):
    t = m.table
    t.to_csv(RES / f"forecast_{k}.csv", float_format="%.6f")
    L = loss.loc[t.index]
    rows.append({"model": m.name,
                 "avg_VaR99_pct": t["VaR99"].mean(),
                 "avg_ES975_pct": t["ES975"].mean(),
                 "ES975 / VaR99": (t["ES975"] / t["VaR99"]).mean(),
                 "breaches_99": int((L > t["VaR99"]).sum()),
                 "expected_99": 0.01 * len(t),
                 "breach_rate_99_pct": 100 * (L > t["VaR99"]).mean(),
                 "breach_rate_975_pct": 100 * (L > t["VaR975"]).mean()})
summary = pd.DataFrame(rows).set_index("model")
summary.to_csv(RES / "stage2_summary.csv", float_format="%.4f")
print(summary.round(3).to_string())

nu = models[2].table["nu"]
print(f"\nStudent-t degrees of freedom on the window: median {nu.median():.1f}, "
      f"range {nu.min():.1f} to {nu.max():.1f}")

# Sensitivity: HS window length (a modelling choice, so we show its effect)
sens = []
for w in (250, 500, 1000):
    t = historical_simulation(r, w).table.loc[models[0].table.index[0]:]
    # (the 1000-day window can only start in Dec 2009, so its dates differ)
    L = loss.loc[t.index]
    sens.append({"window_days": w, "first_forecast": t.index[0].date(), "days": len(t),
                 "breach_rate_99_pct": 100 * (L > t["VaR99"]).mean(),
                 "avg_VaR99_pct": t["VaR99"].mean()})
sens = pd.DataFrame(sens)
sens.to_csv(RES / "stage2_hs_window_sensitivity.csv", index=False, float_format="%.4f")
print("\nHS window sensitivity:\n", sens.round(3).to_string(index=False))

# Ghost effect: the day a big loss leaves the HS window
hs = models[0].table["VaR99"]
jumps = hs.diff().sort_values().head(3)
print("\nLargest one-day drops in HS VaR99 (a big loss leaving the 500-day window):")
for d, v in jumps.items():
    pos = r.index.get_loc(d)
    left = r.index[pos - WINDOW - 1]
    print(f"  {d.date()}: VaR99 falls {v:.2f} pts; the day leaving the window is "
          f"{left.date()} (return {r.loc[left]:.2f}%)")

# ---- figure: 2007-2010 zoom and full history
fig, axes = plt.subplots(2, 1, figsize=(11, 8))
for ax, (a, b) in zip(axes, [("2008-01-01", "2010-12-31"), (None, None)]):
    L = loss.loc[a:b].loc[models[0].table.index[0]:]
    ax.bar(L.index, L.clip(lower=0), width=1.5, color="grey", alpha=0.5, label="daily loss")
    for m, c in zip(models, ["tab:blue", "tab:orange", "tab:green"]):
        s = m.table["VaR99"].loc[L.index]
        ax.plot(s.index, s, color=c, lw=1.2, label=f"{m.name} VaR99")
    hit = L > models[0].table["VaR99"].loc[L.index]
    ax.scatter(L.index[hit], L[hit], color="red", s=10, zorder=5, label="HS breach")
    ax.set_ylabel("loss, % of portfolio"); ax.grid(alpha=0.3)
axes[0].set_title("2008-2010: window models react late, then stay high for 2 years")
axes[1].set_title("Full sample, 1-day 99% VaR")
axes[0].legend(fontsize=8, ncol=3)
fig.tight_layout(); fig.savefig(FIG / "stage2_baseline_var.png", dpi=150); plt.close(fig)
print("figure saved")
