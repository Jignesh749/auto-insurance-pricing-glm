# Auto Insurance Pricing: GLM Rating Plan vs GBM Challenger

Builds the **pure-premium model behind an auto insurance rate**: a Poisson GLM for how often drivers claim, a Gamma GLM for how much each claim costs, and a table of multiplicative **rating factors** of the kind that goes into a regulatory rate filing. A gradient-boosting challenger is tested against it the way pricing teams do it: Gini and double-lift on a holdout.

## The problem

Every Canadian auto insurer prices with rating factors (territory, driver age, experience, kilometres driven, prior claims, vehicle type) that must be justified to a regulator. In Ontario that's FSRA. GLMs dominate because each factor is a transparent multiplier with a confidence interval. Machine-learning models promise more lift, and pricing teams have to decide whether that lift is real and whether it is worth the loss of explainability.

## Approach

| Part | Detail |
|---|---|
| Portfolio | 120,000 synthetic Ontario policies across six territories, with part-year exposures; frequency and Gamma-distributed severity driven by known factors, **plus a hidden young-driver × downtown-Toronto interaction** the GLM is not told about |
| Frequency GLM | Poisson, log link, log(exposure) offset; banded factors with a base level (40–54, Ottawa, commute, 10–20k km, no priors) |
| Severity GLM | Gamma, log link, weighted by claim count; vehicle class, vehicle age, territory |
| Challenger | Histogram gradient boosting, Poisson loss, on loss per car-year weighted by exposure |
| Validation | 30% holdout: exposure-weighted **Gini**, predicted/actual balance, and a **double-lift chart** (sort by GBM/GLM ratio and see which model tracks actual losses where they disagree) |

## Results

| Holdout | Gini | Predicted ÷ actual losses |
|---|---|---|
| Flat rate | 0.00 | – |
| **GLM rating plan** | **0.283** | 0.997 |
| GBM challenger | 0.272 | 0.993 |
| True risk (ceiling) | 0.291 | – |

**The GLM wins**, reaching 97% of the best achievable risk separation. On the double-lift chart, the GBM **under-prices** the policies it thinks are safest (25% low in the bottom decile) and **over-prices** the ones it thinks riskiest (32% high in the top decile), while the GLM stays within about ±10%. That is GBM overfitting noise in low-frequency claims data. The hidden young-driver × downtown interaction was real but small, and the GLM absorbed most of it into its age and territory factors.

**Rating factors recovered** (frequency, vs base level), saved to `reports/relativities.csv` with 95% confidence intervals and p-values:

| Factor | Level | Relativity | 95% CI |
|---|---|---|---|
| Territory | Toronto core | 1.57 | 1.43–1.72 |
| Territory | Toronto suburbs | 1.35 | 1.23–1.48 |
| Driver age | 16–24 | 2.18 | 1.82–2.63 |
| Driver age | 75+ | 1.27 | 1.09–1.48 |
| Annual km | 20k+ | 1.29 | 1.21–1.37 |

Two take-aways a pricing manager would care about:
- Years licensed shows no separate effect once age is in the model (CIs straddle 1.0), so it's a candidate to drop or merge. That's an evidence-based simplification of the rate manual.
- An ML model must *beat* the GLM on holdout lift, not just score well, to justify a less explainable filing. Here it didn't.

## Run it

```bash
pip install -e ".[dev]"
auto-insurance-pricing-glm --policies 120000
pytest -q
```

## Tech

Python · statsmodels (Poisson and Gamma GLMs with offsets and weights) · scikit-learn HistGradientBoosting (Poisson loss) · Gini / double-lift validation · pytest · GitHub Actions
