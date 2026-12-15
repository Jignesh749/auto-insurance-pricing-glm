import numpy as np

from pricing.core import add_bands, fit_glms, gini, glm_pure_premium, portfolio, relativities


def test_gini_perfect_and_random():
    rng = np.random.default_rng(0)
    actual = rng.exponential(1, 5000) * (rng.random(5000) < 0.1)
    ex = np.ones(5000)
    assert gini(actual, actual, ex) > 0.8
    assert abs(gini(actual, rng.random(5000), ex)) < 0.1


def test_glm_recovers_rating_factors_and_balances():
    df = add_bands(portfolio(40_000))
    freq, sev = fit_glms(df)
    rel = relativities(freq, sev).set_index(["model", "factor", "level"]).relativity
    assert rel[("frequency", "age_band", "16-24")] > 1.5          # true young-driver loading ~1.9
    assert rel[("frequency", "annual_km", "20k+")] > 1.15          # true 1.3
    assert rel[("severity", "vehicle_class", "luxury")] > 1.4     # true severity 1.7
    pred = (glm_pure_premium(freq, sev, df) * df.exposure).sum()
    assert abs(pred / df.incurred.sum() - 1) < 0.05   # premium adequacy on the fitted data


def test_exposure_respected():
    df = portfolio(20_000)
    assert (df.exposure > 0).all() and (df.exposure <= 1).all()
    assert (df.loc[df.claim_count == 0, "incurred"] == 0).all()
