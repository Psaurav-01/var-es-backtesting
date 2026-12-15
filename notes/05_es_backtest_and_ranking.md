# Stage 5: Backtesting ES and ranking the models

**Why ES?** Basel's FRTB replaced 99% VaR with 97.5% ES for market risk capital. VaR says nothing about how big the loss is once you pass it; ES does. For a normal loss the two are almost equal (2.326 vs 2.338 sd), so the switch costs nothing if markets were normal. With fat tails ES is larger: for a unit-variance t with 4 degrees of freedom it is 2.82 vs 2.65 sd. ES also adds up sensibly across desks (it is subadditive; VaR need not be).

**Why is ES hard to backtest?** On a breach day you see one loss, not "the average loss beyond VaR". ES is not elicitable on its own: no scoring function ranks ES forecasts alone. It is jointly elicitable with VaR, which is why we test and score them together.

**Acerbi-Szekely Z2 test.** Z2 = 1 - sum(L_t x 1{L_t > VaR_t} / ES_t) / (T x 2.5%). If the model is right Z2 is 0 on average; negative means losses beyond VaR are bigger, or more frequent, than ES says. The p-value comes from simulating 2,000 loss histories from each model's own daily forecast distribution.

## Results (97.5%, 4,769 days, 119 breaches expected)

| Model | Breaches | Avg loss / ES on breach days | Z2 | Z2 p-value | FZ0 score (lower better) | Rank |
|---|---|---|---|---|---|---|
| Filtered HS | 130 | 1.01 | -0.10 | 0.094 | 0.491 | 1 |
| GARCH-t | 151 | 1.07 | -0.35 | 0.000 | 0.507 | 2 |
| EWMA | 162 | 1.15 | -0.57 | 0.000 | 0.535 | 3 |
| Historical sim | 138 | 1.08 | -0.25 | 0.003 | 0.722 | 4 |
| Normal | 151 | 1.31 | -0.66 | 0.000 | 0.804 | 5 |
| Student-t | 161 | 1.15 | -0.56 | 0.000 | 0.842 | 6 |

- **Only FHS passes the ES test** (p = 0.094). On its breach days the average loss is 1.01x its ES forecast: almost exactly right.
- The normal model's tail losses are 31% bigger than its ES.
- By period, every model's Z2 is worst in 2008-09 or 2020-21; in 2010-2019 most are close to 0. Models fail in crises, which is exactly when they are needed.
- Acerbi and Szekely give fixed cut-offs (-0.70 at 5%) calibrated for one year (250 days). Over 19 years Z2 is much less noisy, so all six look "green" by that rule while the simulated p-values reject five. Use a cut-off that matches the sample size.

**Ranking.** The FZ0 joint VaR/ES score (Patton, Ziegel and Chen 2019) and the tick loss for VaR99 give the same order: FHS, GARCH-t, EWMA, HS, normal, Student-t. Volatility-aware models win by a wide margin; within them, reading the tail from data (FHS) beats assuming it (t, normal). Student-t ranks last: it has the same slow 2-year window as HS but forces a smooth shape on the tail, and its 97.5% VaR is breached on 3.4% of days, the worst of the six, so it scores badly on both the VaR and the ES part.

**Bottom line.** Filtered historical simulation is the only model that passes Kupiec, the ES test, and spends 86% of days in the Basel green zone. It still fails Christoffersen: no one-day model here keeps up when volatility jumps overnight (Aug 2015, Feb 2018, Mar 2020, Apr 2025).
