# Stage 1: Returns and stylised facts

**Data.** Yahoo Finance adjusted closes (dividends and splits included) for SPY, TLT, GLD and EFA, downloaded 15 Dec 2026 with `scripts/fetch_prices.py`. Prices 2006-01-03 to 2026-12-14; 5,269 daily returns. The only row removed is 2026-12-15, because it was downloaded at 12:50 New York time while the market was open (an intraday price, not a close). No missing values, no duplicates. Log: `results/stage1_cleaning_log.csv`.

**Portfolio.** 40% SPY (US stocks), 30% TLT (long Treasuries), 15% GLD (gold), 15% EFA (developed ex-US stocks), rebalanced to these weights every day. Portfolio return = weighted sum of simple returns. Loss = minus return. Everything is in % of portfolio value, one-day horizon.

## What the data says

| | SPY | TLT | GLD | EFA | Portfolio |
|---|---|---|---|---|---|
| Annual return | 10.5% | 2.7% | 9.2% | 5.2% | 8.3% |
| Annual vol | 19.2% | 14.7% | 18.6% | 21.3% | 11.1% |
| Excess kurtosis | 14.9 | 3.4 | 6.2 | 13.9 | 11.4 |
| Days beyond 4 sd | 38 | 15 | 22 | 49 | 38 |

1. **Fat tails.** A normal distribution expects 0.33 days beyond 4 standard deviations in 5,269 days. The portfolio had 38. Excess kurtosis is 11.4 (a normal has 0). Jarque-Bera rejects normality with p = 0. So a normal VaR model will be too low in the tail.
2. **Volatility clustering.** Returns barely predict tomorrow's return (lag-1 autocorrelation -0.07), but squared returns do (0.22), and the Ljung-Box test on squared returns has p = 0. Big days follow big days. Rolling 3-month vol moves from about 5% to over 30% (figure `stage1_returns_and_vol.png`). A model that uses a fixed 2-year window will be slow to notice a new regime.
3. **Diversification.** The weighted sum of asset vols is 18.1%, but the portfolio vol is 11.1%: correlation cuts risk by 39%. The main reason is the stock-bond correlation, -0.42 in 2006-2019.
4. **Correlations move.** The SPY-TLT correlation went from -0.42 (2006-2019) to +0.10 (2022-2026), when inflation made stocks and bonds fall together. In 2022 the portfolio lost 18.6%, more than in Sep 2008-Mar 2009 (-15.2%), even though its worst single day in 2022 was only -3.35%. VaR is a one-day number and misses slow grinding losses.

Worst portfolio day: -5.89% on 12 Mar 2020.

## Why this matters for the rest of the project
Fat tails say "do not assume normal". Clustering says "use today's volatility, not a 2-year average". Stage 2 tries simple models that ignore one or both facts; Stage 3 adds models that handle both.
