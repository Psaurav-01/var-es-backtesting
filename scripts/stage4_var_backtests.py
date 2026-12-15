"""Stage 4: backtest the 99% VaR forecasts of all six models.
Kupiec (right number of breaches?), Christoffersen (do breaches cluster?),
and the Basel traffic light on rolling 250-day windows."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import FIG, RES, portfolio_pct, load_forecasts
from varbt.backtest import breaches, kupiec_pof, christoffersen, traffic_light

NAMES = {"hs": "Historical sim", "normal": "Normal", "student_t": "Student-t",
         "ewma": "EWMA (0.94)", "garch_t": "GARCH(1,1)-t", "fhs": "Filtered HS"}
P = 0.01
loss = -portfolio_pct()
allf = load_forecasts()
T = len(next(iter(allf.values())))

rows, zones = [], {}
for k, name in NAMES.items():
    t = allf[k]
    h = breaches(loss.loc[t.index], t["VaR99"])
    lr_uc, p_uc = kupiec_pof(h.to_numpy(), P)
    ch = christoffersen(h.to_numpy(), P)
    tl = traffic_light(h)
    zones[name] = tl
    zc = tl["zone"].value_counts(normalize=True) * 100
    rows.append({"model": name, "breaches": int(h.sum()), "expected": P * T,
                 "rate_pct": 100 * h.mean(),
                 "kupiec_LR": lr_uc, "kupiec_p": p_uc,
                 "back_to_back": ch["n11"],
                 "P(breach | breach yesterday)": ch["pi11"],
                 "christ_ind_p": ch["p_ind"], "christ_cc_p": ch["p_cc"],
                 "green_pct_days": zc.get("green", 0), "yellow_pct_days": zc.get("yellow", 0),
                 "red_pct_days": zc.get("red", 0), "max_250d_breaches": int(tl["count"].max())})
res = pd.DataFrame(rows).set_index("model")
res.to_csv(RES / "stage4_var_backtests.csv", float_format="%.4f")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(f"99% VaR backtests, {T} forecast days "
          f"({allf['hs'].index[0].date()} to {allf['hs'].index[-1].date()})\n")
    print(res.round(3).T.to_string())

# 95% acceptance band for the breach count under H0 (binomial)
lo, hi = stats.binom.ppf(0.025, T, P), stats.binom.ppf(0.975, T, P)
print(f"\nIf a model is right, breaches ~ Binomial({T}, 1%): 95% band {lo:.0f} to {hi:.0f}")

# Year-by-year breach counts (expected ~2.5 per year)
yearly = pd.DataFrame({n: breaches(loss.loc[allf[k].index], allf[k]["VaR99"]).groupby(
    lambda d: d.year).sum() for k, n in NAMES.items()})
yearly.to_csv(RES / "stage4_breaches_by_year.csv")
print("\nBreaches by year (expect about 2.5):\n", yearly.to_string())

# ---- figure: rolling 250-day breach count with Basel zones
fig, ax = plt.subplots(figsize=(11, 5))
ax.axhspan(0, 4.5, color="green", alpha=0.08); ax.axhspan(4.5, 9.5, color="gold", alpha=0.12)
ax.axhspan(9.5, 25, color="red", alpha=0.08)
for name, c in [("Historical sim", "tab:blue"), ("Normal", "tab:orange"),
                ("GARCH(1,1)-t", "tab:red"), ("Filtered HS", "black")]:
    z = zones[name]["count"]
    ax.plot(z.index, z, color=c, lw=1.3, ls="--" if name == "Filtered HS" else "-", label=name)
ax.set_ylim(0, 24); ax.set_ylabel("99% VaR breaches in last 250 days")
ax.text(ax.get_xlim()[0], 2, "  green", color="green"); ax.text(ax.get_xlim()[0], 7, "  yellow", color="olive")
ax.text(ax.get_xlim()[0], 12, "  red", color="red")
ax.set_title("Basel traffic light: rolling 250-day breach count (4 of the 6 models; all six in results/)")
ax.legend(ncol=3, fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage4_traffic_light.png", dpi=150); plt.close(fig)
print("figure saved")
