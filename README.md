# VaR and Expected Shortfall backtesting on a real 20-year portfolio

Six market-risk models, forecasting the 1-day 99% VaR and 97.5% Expected Shortfall of a multi-asset portfolio every day for 19 years, then backtested the way a bank and its regulator would: Kupiec, Christoffersen, the Basel traffic light, and the Acerbi-Szekely ES test.

**Data.** Yahoo Finance adjusted daily closes for SPY, TLT, GLD and EFA, 3 Jan 2006 to 14 Dec 2026 (5,269 daily returns), fetched with `scripts/fetch_prices.py` and committed in `data/raw/`. One row removed: 15 Dec 2026, downloaded while the market was open. Nothing else filtered.

**Portfolio.** 40% SPY, 30% TLT, 15% GLD, 15% EFA, rebalanced daily. Annual return 8.3%, vol 11.1%, excess kurtosis 11.4.

**Backtest.** Every forecast uses only past data. Forecasts run 31 Dec 2007 to 14 Dec 2026: 4,769 days, including 2008, Covid, the 2022 stock-bond sell-off and April 2025.

## Results

| Model | 99% VaR breaches (expect 48) | Kupiec p | Christoffersen cc p | Days in Basel green | ES test Z2 (p) | FZ0 score rank |
|---|---|---|---|---|---|---|
| **Filtered historical sim** | **57** | **0.19** | 0.001 | **86%** | **-0.10 (0.09)** | **1** |
| GARCH(1,1)-t | 73 | 0.001 | 0.000 | 70% | -0.35 (0.00) | 2 |
| EWMA (RiskMetrics) | 90 | 0.000 | 0.000 | 46% | -0.57 (0.00) | 3 |
| Historical sim (500d) | 60 | 0.085 | 0.000 | 79% | -0.25 (0.00) | 4 |
| Normal (500d) | 91 | 0.000 | 0.000 | 57% | -0.66 (0.00) | 5 |
| Student-t (500d) | 77 | 0.000 | 0.000 | 71% | -0.56 (0.00) | 6 |

p-values below 0.05 reject the model. Z2 p-values come from 2,000 simulations under each model.

**What it shows**
- Filtered historical simulation (GARCH volatility x empirical residual tail) is the only model that passes both the breach-count test and the ES test. On its 97.5% breach days the average loss is 1.01x its ES forecast.
- Window models (HS, normal, t) had 15-23 breaches in 2008 alone. Volatility models had 2-5, because they raise VaR within days.
- Historical simulation passes Kupiec on count (60 breaches) but its breaches cluster: 13% chance of another breach the day after one.
- No model passes Christoffersen's independence test. Every back-to-back breach for FHS is an overnight shock: Aug 2015, Feb 2018, Feb-Mar 2020, Apr 2025.
- The normal model's tail losses are 31% larger than its ES forecast.

![VaR vs losses](figures/stage5_var_vs_losses.png)

![Basel traffic light](figures/stage4_traffic_light.png)

## Stages
| Stage | Topic | Note | Script |
|---|---|---|---|
| 1 | Returns, fat tails, volatility clustering, correlation shifts | [notes/01](notes/01_returns_and_stylised_facts.md) | `stage1_returns.py` |
| 2 | Historical simulation, normal and Student-t VaR/ES | [notes/02](notes/02_baseline_var_es.md) | `stage2_baseline_models.py` |
| 3 | EWMA, GARCH(1,1)-t, filtered historical simulation | [notes/03](notes/03_volatility_models.md) | `stage3_vol_models.py` |
| 4 | Kupiec, Christoffersen, Basel traffic light | [notes/04](notes/04_var_backtesting.md) | `stage4_var_backtests.py` |
| 5 | Acerbi-Szekely ES test, FRTB, scoring and ranking | [notes/05](notes/05_es_backtest_and_ranking.md) | `stage5_es_backtest.py` |

## Settings (chosen before looking at the results)
- Horizon 1 day; VaR 99%, ES 97.5%; loss = minus portfolio return, in % of value.
- Window models: last 500 days. Sensitivity for historical simulation in `results/stage2_hs_window_sensitivity.csv` (250d: 1.51% breach rate, 1,000d: 0.96%).
- EWMA lambda = 0.94. GARCH(1,1)-t: maximum likelihood on the last 1,000 days, refitted every 20 days; FHS uses the same fits and residuals.
- Student-t: refitted every 20 days on the 500-day window.

## Limitations
One portfolio with fixed weights; daily closes only; the 99% tests have few breaches (48 expected), so power is limited; one-day VaR misses slow losses such as 2022 (-18.6% over the year, worst day only -3.35%).

## Run it
```
pip install -r requirements.txt
python scripts/run_all.py      # about 2 minutes, rebuilds results/ and figures/
python -m pytest               # 12 tests
```
Code: `src/varbt/` (`data.py`, `models.py`, `backtest.py`).
