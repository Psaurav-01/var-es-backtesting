# Stage 3: Volatility-aware models

Stage 1 showed volatility clusters. These models forecast tomorrow's volatility sigma_t and scale the loss distribution by it.

- **EWMA (RiskMetrics).** sigma^2_t = 0.94 sigma^2_{t-1} + 0.06 r^2_{t-1}. Yesterday's return gets 6% weight, so a shock moves VaR the next day. Normal distribution, zero mean.
- **GARCH(1,1) with Student-t errors.** sigma^2_t = omega + alpha e^2_{t-1} + beta sigma^2_{t-1}. Unlike EWMA it pulls volatility back to a long-run level. Fitted by maximum likelihood on the last 1,000 days, refitted every 20 days (239 fits).
- **Filtered historical simulation (FHS).** Use the GARCH fit to turn past returns into standardised residuals z = e / sigma (returns "as if" volatility were constant). VaR = sigma_tomorrow x the 99th percentile of the residual losses. GARCH supplies the volatility, history supplies the tail shape. No t assumption.

**GARCH estimates (median over refits):** alpha 0.092, beta 0.889, alpha+beta 0.983 (a shock halves in about 41 days), t degrees of freedom 7.4, long-run vol 10.1% a year, close to the realised 11.1%.

## Results

| Model | Avg VaR99 | Breach rate (expect 1%) | Lehman breaches | Covid breaches |
|---|---|---|---|---|
| Historical sim | 1.77% | 1.26% | 9 | 8 |
| EWMA | 1.44% | 1.89% | 2 | 6 |
| GARCH-t | 1.52% | 1.53% | 2 | 6 |
| Filtered HS | 1.63% | 1.20% | 1 | 6 |

(Lehman = 15 Sep to 31 Oct 2008; Covid = 20 Feb to 31 Mar 2020.)

- In autumn 2008 the volatility models had 1-2 breaches against 9-12 for the window models: they raised VaR within days.
- Covid was too fast for everyone: the market went from calm to crash in a week, so every model had 6-8 breaches.
- FHS has the lowest breach rate with a lower average VaR than HS (1.63% vs 1.77%). It holds less capital in calm times and more in crises: VaR that moves with risk.
- EWMA breaches too often (1.89%): the normal tail is too thin, the same problem as Stage 2.
- GARCH-t still breaches 1.53%: the t with 7.4 degrees of freedom is fitted to the whole distribution and underestimates the far left tail. FHS avoids this by reading the tail from the data.
- The price of reacting fast: VaR99 changes on average 0.08 points a day for GARCH/FHS vs 0.003 for HS. A desk's limits move every day.
