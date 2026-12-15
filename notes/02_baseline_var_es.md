# Stage 2: Baseline VaR and ES

**VaR at 99%** is the loss we expect to exceed on only 1 day in 100. **ES at 97.5%** (expected shortfall) is the average loss on the worst 2.5% of days. VaR answers "how bad is a bad day"; ES answers "when it is bad, how bad on average". ES is always at least VaR at the same level.

Each forecast for day t uses only the 500 returns before day t (about 2 years). Forecast period: 31 Dec 2007 to 14 Dec 2026, 4,769 days, so the 2008 crash is inside the test.

## Three models
- **Historical simulation (HS).** Sort the last 500 losses. VaR99 is the 99th percentile; ES97.5 is the average of the losses at or above the 97.5th percentile. No distribution assumed.
- **Normal.** Estimate mean and standard deviation on the window; VaR = mu + 2.326 sd, ES97.5 = mu + 2.338 sd.
- **Student-t.** Fit a location-scale t by maximum likelihood (refreshed every 20 days). The degrees of freedom came out at a median of 4.9, confirming fat tails.

## Results

| Model | Avg VaR99 | Breaches (expect 48) | Breach rate |
|---|---|---|---|
| Historical sim | 1.77% | 60 | 1.26% |
| Normal | 1.52% | 91 | 1.91% |
| Student-t | 1.71% | 77 | 1.62% |

- The normal model breaches almost twice as often as it should. That is the fat tails from Stage 1.
- The t is better but still breaches too much: fat tails alone are not enough.
- All three had 15 to 23 breaches in 2008. A 2-year window is full of calm 2006-2007 data when Lehman fails, so VaR rises only after the losses have happened, and then stays high until 2010 (the step in `stage2_baseline_var.png`).
- **Ghost effect.** HS VaR jumps when a big loss enters the window and drops exactly 500 days later when it leaves, whatever the market is doing that day. The biggest drop: 3 Mar 2022, when the -3.45% day of 9 Mar 2020 left the window (VaR fell 0.62 points).

**Window length is a choice, so we show it.** HS breach rate: 1.51% with 250 days, 1.26% with 500, 0.96% with 1,000 (the last one only starts in Dec 2009, so it misses 2008). Longer windows look better here mainly because they hold on to crisis data longer, at the cost of reacting even more slowly.
