"""Stage 5: backtest the 97.5% Expected Shortfall forecasts and rank all six
models. Acerbi-Szekely Z2 test (p-value simulated under each model), plus
scoring functions that compare models head to head."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, RES, WINDOW, portfolio_pct
from varbt.models import (historical_simulation, normal_model, student_t_model,
                          ewma_model, garch_models)
from varbt.backtest import (acerbi_szekely_z2, z2_pvalue, quantile_loss, fz0_loss,
                            kupiec_pof, christoffersen)

N_SIMS = 2000
r = portfolio_pct()
loss = -r
g, f = garch_models(r, WINDOW, fit_window=1000, refit_every=20)
models = [historical_simulation(r, WINDOW), normal_model(r, WINDOW),
          student_t_model(r, WINDOW), ewma_model(r, 0.94, WINDOW), g, f]

rows, sims = [], {}
for m in models:
    t = m.table
    L = loss.loc[t.index].to_numpy()
    z2, p, zs = z2_pvalue(m, L, n_sims=N_SIMS, seed=42)
    sims[m.name] = (z2, zs)
    hit = L > t["VaR975"].to_numpy()
    # average loss on breach days, divided by the ES forecast on those days
    ratio = np.mean(L[hit] / t["ES975"].to_numpy()[hit])
    h99 = (L > t["VaR99"].to_numpy()).astype(int)
    rows.append({"model": m.name,
                 "breaches_975": int(hit.sum()), "expected_975": 0.025 * len(L),
                 "avg_loss / ES on breach days": ratio,
                 "Z2": z2, "Z2_p": p,
                 "Z2_zone_fixed_T250": "green" if z2 > -0.70 else ("yellow" if z2 > -1.8 else "red"),
                 "kupiec_p_99": kupiec_pof(h99, 0.01)[1],
                 "christ_cc_p_99": christoffersen(h99, 0.01)["p_cc"],
                 "tick_loss_VaR99_x1000": 1000 * quantile_loss(L, t["VaR99"].to_numpy(), 0.99),
                 "FZ0_loss_VaR_ES975": fz0_loss(L, t["VaR975"].to_numpy(), t["ES975"].to_numpy()),
                 "avg_ES975_pct": t["ES975"].mean()})
card = pd.DataFrame(rows).set_index("model")
card["rank_FZ0"] = card["FZ0_loss_VaR_ES975"].rank().astype(int)
card["rank_tick"] = card["tick_loss_VaR99_x1000"].rank().astype(int)
card.to_csv(RES / "stage5_scorecard.csv", float_format="%.4f")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(f"ES 97.5% backtest and model scorecard, {len(L)} forecast days, "
          f"{N_SIMS} simulations per model for the Z2 p-value\n")
    print(card.round(3).T.to_string())

# FRTB: why 97.5% ES replaced 99% VaR. Under a normal they are almost equal;
# with fat tails ES is bigger and it "sees" the shape of the tail.
from scipy import stats
from varbt.models import t_var_es, normal_var_es
cmp = []
for nu in (3, 4, 5, 8, np.inf):
    if np.isinf(nu):
        v99 = normal_var_es(0, 1, 0.99)[0]; es = normal_var_es(0, 1, 0.975)[1]
    else:
        s = np.sqrt((nu - 2) / nu)  # unit variance
        v99 = t_var_es(0, s, nu, 0.99)[0]; es = t_var_es(0, s, nu, 0.975)[1]
    cmp.append({"tails": "normal" if np.isinf(nu) else f"Student-t nu={nu}",
                "VaR99 (in sd)": v99, "ES975 (in sd)": es, "ES975 / VaR99": es / v99})
cmp = pd.DataFrame(cmp)
cmp.to_csv(RES / "stage5_frtb_var_vs_es.csv", index=False, float_format="%.4f")
print("\nVaR 99% vs ES 97.5% for a unit-variance loss:\n", cmp.round(3).to_string(index=False))

# Sub-period Z2 (is the ES failure concentrated in crises?)
periods = {"2008-2009": ("2008", "2009"), "2010-2019": ("2010", "2019"),
           "2020-2021": ("2020", "2021"), "2022-2026": ("2022", "2026")}
sub = pd.DataFrame({
    p: {m.name: acerbi_szekely_z2(loss.loc[a:b].loc[m.table.loc[a:b].index],
                                  m.table.loc[a:b, "VaR975"], m.table.loc[a:b, "ES975"])
        for m in models} for p, (a, b) in periods.items()})
sub.to_csv(RES / "stage5_z2_by_period.csv", float_format="%.3f")
print("\nZ2 by period (0 = right on average, below -0.7 = ES too small):\n", sub.round(2).to_string())

# ---- figure 1: Z2 observed vs simulated distribution
fig, ax = plt.subplots(figsize=(10, 4.5))
for i, (name, (z2, zs)) in enumerate(sims.items()):
    parts = ax.violinplot(zs, positions=[i], showextrema=False)
    for b in parts["bodies"]: b.set_alpha(0.3)
    ax.scatter(i, z2, color="red", zorder=5)
ax.axhline(0, color="k", lw=0.8); ax.axhline(-0.7, color="orange", ls="--", lw=1, label="Acerbi-Szekely fixed 5% cut-off for T=250 (-0.70)")
ax.set_xticks(range(len(sims))); ax.set_xticklabels(sims.keys())
ax.set_ylabel("Z2"); ax.legend()
ax.set_title("ES backtest: observed Z2 (red) vs its distribution if the model were right")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage5_z2_test.png", dpi=150); plt.close(fig)

# ---- figure 2 (README headline): losses vs HS and FHS 99% VaR, full sample
hs, fh = models[0].table, models[5].table
Lf = loss.loc[hs.index]
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(Lf.index, Lf.clip(lower=0), width=2, color="grey", alpha=0.45, label="daily portfolio loss")
ax.plot(hs.index, hs["VaR99"], color="tab:blue", lw=1.2, label="Historical sim VaR 99% (500-day window)")
ax.plot(fh.index, fh["VaR99"], color="black", lw=0.9, label="Filtered HS VaR 99% (GARCH-scaled)")
for tab, c in [(hs, "tab:blue"), (fh, "black")]:
    hit = Lf > tab["VaR99"]
    ax.scatter(Lf.index[hit], Lf[hit], s=10, color=c, zorder=5)
ax.set_ylim(0, 6.2); ax.set_ylabel("loss, % of portfolio")
ax.set_title("1-day 99% VaR vs realised losses, 2008-2026 (dots = breaches)")
ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "stage5_var_vs_losses.png", dpi=150); plt.close(fig)
print("figures saved")
