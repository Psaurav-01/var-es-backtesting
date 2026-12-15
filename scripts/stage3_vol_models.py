"""Stage 3: volatility-aware models. EWMA (RiskMetrics, lambda 0.94),
GARCH(1,1) with Student-t errors, and filtered historical simulation (FHS)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, RES, WINDOW, portfolio_pct, load_forecasts
from varbt.models import ewma_model, garch_models

r = portfolio_pct()
loss = -r
ew = ewma_model(r, 0.94, WINDOW)
g, f = garch_models(r, WINDOW, fit_window=1000, refit_every=20)
for k, m in [("ewma", ew), ("garch_t", g), ("fhs", f)]:
    m.table.to_csv(RES / f"forecast_{k}.csv", float_format="%.6f")

gp = g.table[["mu", "omega", "alpha", "beta", "nu"]]
pers = gp["alpha"] + gp["beta"]
half_life = np.log(0.5) / np.log(pers)
print(f"GARCH(1,1)-t parameters across the {len(gp.iloc[::20])} refits (median [5%, 95%]):")
for c, s in [*gp.items(), ("alpha+beta", pers), ("half-life days", half_life)]:
    print(f"  {c:>15}: {s.median():.4f} [{s.quantile(.05):.4f}, {s.quantile(.95):.4f}]")
uncond = np.sqrt(gp["omega"] / (1 - pers) * 252)
print(f"  implied long-run vol: median {uncond.median():.1f}% ann.")
gp.iloc[::20].to_csv(RES / "stage3_garch_params.csv", float_format="%.6f")

allf = load_forecasts()
names = {"hs": "Historical sim", "normal": "Normal", "student_t": "Student-t",
         "ewma": "EWMA (0.94)", "garch_t": "GARCH(1,1)-t", "fhs": "Filtered HS"}
rows = []
for k, t in allf.items():
    L = loss.loc[t.index]
    rows.append({"model": names[k], "avg_VaR99_pct": t["VaR99"].mean(),
                 "avg_ES975_pct": t["ES975"].mean(),
                 "breaches_99": int((L > t["VaR99"]).sum()),
                 "breach_rate_99_pct": 100 * (L > t["VaR99"]).mean(),
                 "breach_rate_975_pct": 100 * (L > t["VaR975"]).mean(),
                 "VaR99_day_to_day_change_pct": t["VaR99"].diff().abs().mean()})
summ = pd.DataFrame(rows).set_index("model").loc[list(names.values())]
summ.to_csv(RES / "stage3_summary.csv", float_format="%.4f")
print("\nAll six models, forecasts 2007-12-31 to 2026-12-14:")
print(summ.round(3).to_string())

# How fast does each model react? Breaches in the first weeks of each crisis
crises = {"Lehman, 15 Sep - 31 Oct 2008": ("2008-09-15", "2008-10-31"),
          "Covid, 20 Feb - 31 Mar 2020": ("2020-02-20", "2020-03-31"),
          "2022 rate shock, full year": ("2022-01-01", "2022-12-31")}
cr = pd.DataFrame({c: {names[k]: int((loss.loc[a:b] > t["VaR99"].loc[a:b]).sum())
                       for k, t in allf.items()} for c, (a, b) in crises.items()})
cr = cr.loc[list(names.values())]
cr.to_csv(RES / "stage3_crisis_breaches.csv")
print("\n99% VaR breaches inside each crisis window:\n", cr.to_string())

# figure: Covid zoom and 2008 zoom, HS vs EWMA vs GARCH-t vs FHS
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (a, b), ttl in zip(axes, [("2008-08-01", "2009-06-30"), ("2020-01-15", "2020-07-31")],
                           ["Autumn 2008", "Covid crash 2020"]):
    L = loss.loc[a:b]
    ax.bar(L.index, L.clip(lower=0), width=1, color="grey", alpha=0.5, label="daily loss")
    for k, c in [("hs", "tab:blue"), ("ewma", "tab:purple"), ("garch_t", "tab:red"), ("fhs", "black")]:
        s = allf[k]["VaR99"].loc[a:b]
        ax.plot(s.index, s, color=c, lw=1.3, ls="--" if k == "fhs" else "-", label=names[k])
    ax.set_title(ttl); ax.grid(alpha=0.3); ax.tick_params(axis="x", rotation=30)
axes[0].set_ylabel("loss / 99% VaR, % of portfolio"); axes[0].legend(fontsize=8)
fig.suptitle("Volatility models raise VaR within days; the 500-day historical window takes months")
fig.tight_layout(); fig.savefig(FIG / "stage3_crisis_reaction.png", dpi=150); plt.close(fig)
print("figure saved")
