# Stage 4: Backtesting VaR

A 99% VaR model should be breached on 1% of days, and breaches should be spread out, not clustered. Over 4,769 days that is 47.7 breaches; if the model is right the count falls between 35 and 62 with 95% probability (binomial).

**Kupiec test (unconditional coverage).** Is the breach rate 1%? Likelihood ratio of "rate = 1%" vs "rate = observed", chi-squared with 1 degree of freedom.

**Christoffersen test (independence).** Is a breach more likely the day after a breach? Compare P(breach | breach yesterday) with P(breach | no breach yesterday). The conditional coverage test adds the two (chi-squared, 2 df).

**Basel traffic light.** Count breaches in the last 250 days: 0-4 green, 5-9 yellow (capital add-on), 10+ red (model rejected).

## Results

| Model | Breaches | Kupiec p | Back-to-back | P(breach after breach) | Christoffersen cc p | Days green / yellow / red |
|---|---|---|---|---|---|---|
| Historical sim | 60 | 0.085 | 8 | 13% | 0.000 | 79 / 17 / 4% |
| Normal | 91 | 0.000 | 13 | 14% | 0.000 | 57 / 31 / 12% |
| Student-t | 77 | 0.000 | 12 | 16% | 0.000 | 71 / 21 / 8% |
| EWMA | 90 | 0.000 | 6 | 7% | 0.000 | 46 / 51 / 3% |
| GARCH-t | 73 | 0.001 | 5 | 7% | 0.000 | 70 / 28 / 3% |
| Filtered HS | 57 | 0.189 | 5 | 9% | 0.001 | 86 / 11 / 3% |

- Only HS and FHS pass Kupiec at 5%. Normal, t, EWMA and GARCH-t breach too often.
- **No model passes Christoffersen.** With independent breaches we would expect under 1 back-to-back pair; even FHS has 5, all on sudden shocks: 24 Aug 2015, 5 Feb 2018, 25 Feb and 12 Mar 2020, 4 Apr 2025. HS has 8 and a 13% chance of breaching again the day after a breach. HS passes Kupiec only because its 2008 cluster (15 breaches) is balanced by years with zero.
- Covid pushed even FHS and GARCH-t into the red zone (11 breaches in 250 days by early 2021). All models were red at some point; FHS spent the most time green (86%).
- So "right number of breaches" is not enough: HS looks fine on count but fails exactly when it matters.

Honest caveat: one-day returns from a slow-moving portfolio, 19 years, one portfolio. The test has limited power at 99%: 48 expected breaches is a small sample.
