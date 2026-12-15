"""Stage 1: from prices to portfolio returns, and the stylised facts that
decide which VaR model can work."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from varbt.data import load_prices, asset_returns, portfolio_returns, WEIGHTS  # noqa

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

prices, log = load_prices()
log.to_csv(RES / "stage1_cleaning_log.csv", index=False)
print(log.to_string(index=False))

rets = asset_returns(prices) * 100          # in %
port = portfolio_returns(rets)
all_r = rets.assign(Portfolio=port)
all_r.to_csv(RES / "stage1_daily_returns_pct.csv")
print(f"\nReturns: {port.index[0].date()} to {port.index[-1].date()}, {len(port)} days")


def acf(x, lag):
    x = x - x.mean()
    return np.sum(x[lag:] * x[:-lag]) / np.sum(x * x)


def ljung_box(x, m=10):
    n = len(x)
    q = n * (n + 2) * sum(acf(x, k) ** 2 / (n - k) for k in range(1, m + 1))
    return q, 1 - stats.chi2.cdf(q, m)


rows = []
for c in all_r:
    x = all_r[c].to_numpy()
    sd = x.std(ddof=1)
    z = (x - x.mean()) / sd
    jb, jbp = stats.jarque_bera(x)
    _, lbp_r = ljung_box(x)
    _, lbp_r2 = ljung_box(x ** 2)
    n4 = int(np.sum(np.abs(z) > 4))
    rows.append({
        "series": c,
        "ann_return_pct": (np.prod(1 + x / 100) ** (252 / len(x)) - 1) * 100,
        "ann_vol_pct": sd * np.sqrt(252),
        "skew": stats.skew(x),
        "excess_kurtosis": stats.kurtosis(x),
        "worst_day_pct": x.min(), "worst_day": all_r[c].idxmin().date(),
        "days_beyond_4sd": n4,
        "expected_if_normal": len(x) * 2 * stats.norm.sf(4),
        "jarque_bera_p": jbp,
        "acf1_returns": acf(x, 1), "acf1_squared": acf(x ** 2, 1),
        "ljung_box_p_returns": lbp_r, "ljung_box_p_squared": lbp_r2,
    })
facts = pd.DataFrame(rows).set_index("series")
facts.to_csv(RES / "stage1_stylised_facts.csv", float_format="%.6g")
with pd.option_context("display.width", 200, "display.max_columns", 30):
    print("\n", facts.round(3).T)

# diversification
w = WEIGHTS.reindex(rets.columns)
sum_vols = float((rets.std() * w).sum() * np.sqrt(252))
port_vol = float(port.std() * np.sqrt(252))
corr = rets.corr()
corr.to_csv(RES / "stage1_correlation.csv", float_format="%.3f")
print("\nCorrelation (full sample):\n", corr.round(2))
print(f"\nWeighted sum of asset vols {sum_vols:.2f}% vs portfolio vol {port_vol:.2f}% "
      f"-> diversification cuts vol by {100 * (1 - port_vol / sum_vols):.0f}%")

# correlation by period: the stock-bond sign flip
periods = {"2006-2019": ("2006", "2019"), "2020-2021": ("2020", "2021"),
           "2022-2026": ("2022", "2026")}
pc = pd.DataFrame({k: {"SPY-TLT": rets.loc[a:b, "SPY"].corr(rets.loc[a:b, "TLT"]),
                       "SPY-GLD": rets.loc[a:b, "SPY"].corr(rets.loc[a:b, "GLD"]),
                       "SPY-EFA": rets.loc[a:b, "SPY"].corr(rets.loc[a:b, "EFA"])}
                   for k, (a, b) in periods.items()})
pc.to_csv(RES / "stage1_correlation_by_period.csv", float_format="%.3f")
print("\nCorrelation by period:\n", pc.round(2))

# stress windows
for name, (a, b) in {"GFC Sep08-Mar09": ("2008-09-01", "2009-03-31"),
                     "Covid Feb-Apr20": ("2020-02-15", "2020-04-30"),
                     "2022 rates": ("2022-01-01", "2022-12-31")}.items():
    seg = port.loc[a:b]
    print(f"{name}: worst day {seg.min():.2f}%, vol {seg.std() * np.sqrt(252):.1f}% ann, "
          f"cum {(np.prod(1 + seg / 100) - 1) * 100:.1f}%")

# ---------------- figures
roll = port.rolling(63).std() * np.sqrt(252)
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
ax[0].plot(port.index, port, lw=0.5, color="tab:blue")
ax[0].set_ylabel("daily return, %"); ax[0].set_title("Portfolio daily returns (40% SPY, 30% TLT, 15% GLD, 15% EFA)")
ax[1].plot(roll.index, roll, color="tab:red")
ax[1].set_ylabel("3-month realised vol, % ann.")
ax[1].set_title("Volatility clusters: calm years, then 2008, 2020 and 2022")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage1_returns_and_vol.png", dpi=150); plt.close(fig)

z = ((port - port.mean()) / port.std()).to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
(osm, osr), _ = stats.probplot(z, dist="norm")
ax[0].scatter(osm, osr, s=4); ax[0].plot([-5, 5], [-5, 5], "k--", lw=1)
ax[0].set_xlabel("normal quantile"); ax[0].set_ylabel("portfolio return quantile (in sd)")
ax[0].set_title("QQ plot: the tails are far fatter than normal")
xs = np.linspace(-8, 8, 400)
ax[1].hist(z, bins=200, density=True, alpha=0.6, label="portfolio")
ax[1].plot(xs, stats.norm.pdf(xs), "k", label="normal")
ax[1].set_yscale("log"); ax[1].set_ylim(1e-5, 1); ax[1].set_xlim(-8, 8)
ax[1].set_title("Histogram, log scale"); ax[1].legend()
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage1_fat_tails.png", dpi=150); plt.close(fig)

lags = np.arange(1, 61)
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(lags - 0.2, [acf(port.to_numpy(), k) for k in lags], 0.4, label="returns")
ax.bar(lags + 0.2, [acf(np.abs(port.to_numpy()), k) for k in lags], 0.4, label="|returns|")
ax.axhline(1.96 / np.sqrt(len(port)), color="k", ls="--", lw=1)
ax.axhline(-1.96 / np.sqrt(len(port)), color="k", ls="--", lw=1)
ax.set_xlabel("lag (days)"); ax.set_title("Autocorrelation: returns ~0, size of returns strongly persistent")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage1_acf.png", dpi=150); plt.close(fig)

rc = rets["SPY"].rolling(126).corr(rets["TLT"])
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(rc.index, rc, color="tab:purple"); ax.axhline(0, color="k", lw=0.8)
ax.set_title("6-month correlation SPY vs TLT: the stock-bond hedge flips sign in 2022")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage1_stock_bond_corr.png", dpi=150); plt.close(fig)
print("figures saved")
