"""Synthetic Ontario-style private-passenger auto portfolio and the pricing models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor

TERRITORIES = {"T1 Toronto core": 1.45, "T2 Toronto suburbs": 1.30, "T3 GTA 905": 1.15, "T4 Ottawa": 1.0,
               "T5 SW Ontario": 0.92, "T6 Northern": 0.85}


def portfolio(n: int = 120_000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    terr = rng.choice(list(TERRITORIES), n, p=[0.18, 0.22, 0.25, 0.12, 0.15, 0.08])
    age = np.clip(rng.normal(45, 15, n), 16, 90).round()
    licensed = np.clip(age - 16 - rng.exponential(3, n), 0, None).round()
    veh_age = rng.integers(0, 20, n)
    km = rng.choice(["<10k", "10-20k", "20k+"], n, p=[0.3, 0.5, 0.2])
    prior = rng.poisson(0.12, n)
    use = rng.choice(["pleasure", "commute", "business"], n, p=[0.35, 0.55, 0.10])
    vclass = rng.choice(["compact", "sedan", "suv", "pickup", "luxury"], n, p=[0.25, 0.3, 0.3, 0.08, 0.07])
    exposure = np.round(np.where(rng.random(n) < 0.8, 1.0, rng.uniform(0.1, 1.0, n)), 3)   # 20% part-year policies

    # true frequency (claims per car-year): young drivers, little experience, city territory, high km, prior claims
    young = np.where(age < 25, 1.9, np.where(age < 30, 1.35, np.where(age > 75, 1.25, 1.0)))
    exp_ = np.exp(-0.035 * np.minimum(licensed, 15))
    freq = (0.065 * young * (0.6 + 0.6 * exp_) * pd.Series(terr).map(TERRITORIES).to_numpy()
            * pd.Series(km).map({"<10k": 0.8, "10-20k": 1.0, "20k+": 1.3}).to_numpy() * (1.35 ** prior)
            * pd.Series(use).map({"pleasure": 0.85, "commute": 1.0, "business": 1.25}).to_numpy()
            * np.where((age < 25) & (pd.Series(terr).str.startswith("T1").to_numpy()), 1.25, 1.0))  # interaction a GLM w/o it misses
    claims = rng.poisson(freq * exposure)
    # severity: vehicle class and age, territory (repair costs, injury claims)
    sev_mean = (7_500 * pd.Series(vclass).map({"compact": 0.85, "sedan": 1.0, "suv": 1.1, "pickup": 1.05, "luxury": 1.7}).to_numpy()
                * np.exp(-0.025 * veh_age) * pd.Series(terr).map(TERRITORIES).to_numpy() ** 0.6)
    shape = 1.4
    loss = np.array([rng.gamma(shape, m / shape, k).sum() if k else 0.0 for m, k in zip(sev_mean, claims)])
    return pd.DataFrame({"territory": terr, "driver_age": age, "years_licensed": licensed, "vehicle_age": veh_age,
                         "annual_km": km, "prior_claims": np.minimum(prior, 3), "use": use, "vehicle_class": vclass,
                         "exposure": exposure, "claim_count": claims, "incurred": loss.round(2),
                         "true_pure_premium": freq * sev_mean})


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Rating-plan style bands (what a filed rate manual uses)."""
    d = df.copy()
    d["age_band"] = pd.cut(d.driver_age, [0, 24, 29, 39, 54, 74, 120], labels=["16-24", "25-29", "30-39", "40-54", "55-74", "75+"]).astype(str)
    d["exp_band"] = pd.cut(d.years_licensed, [-1, 2, 5, 10, 200], labels=["0-2", "3-5", "6-10", "10+"]).astype(str)
    d["veh_age_band"] = pd.cut(d.vehicle_age, [-1, 3, 7, 12, 30], labels=["0-3", "4-7", "8-12", "13+"]).astype(str)
    d["prior_band"] = d.prior_claims.clip(upper=2).astype(str)
    return d


FREQ_FORMULA = ("claim_count ~ C(territory, Treatment('T4 Ottawa')) + C(age_band, Treatment('40-54')) + C(exp_band, Treatment('10+')) "
                "+ C(annual_km, Treatment('10-20k')) + C(prior_band, Treatment('0')) + C(use, Treatment('commute'))")
SEV_FORMULA = ("avg_severity ~ C(vehicle_class, Treatment('sedan')) + C(veh_age_band, Treatment('0-3')) "
               "+ C(territory, Treatment('T4 Ottawa'))")


def fit_glms(train: pd.DataFrame):
    freq = smf.glm(FREQ_FORMULA, data=train, family=sm.families.Poisson(), offset=np.log(train.exposure)).fit()
    claims = train[train.claim_count > 0].assign(avg_severity=lambda d: d.incurred / d.claim_count)
    sev = smf.glm(SEV_FORMULA, data=claims, family=sm.families.Gamma(sm.families.links.Log()),
                  freq_weights=claims.claim_count).fit()
    return freq, sev


def glm_pure_premium(freq, sev, df: pd.DataFrame) -> np.ndarray:
    """Expected loss per car-year = frequency x severity."""
    return freq.predict(df, offset=np.zeros(len(df))) * sev.predict(df)


GBM_FEATS = ["driver_age", "years_licensed", "vehicle_age", "prior_claims", "terr_code", "km_code", "use_code", "class_code"]


def _codes(df):
    return df.assign(terr_code=df.territory.astype("category").cat.codes, km_code=df.annual_km.map({"<10k": 0, "10-20k": 1, "20k+": 2}),
                     use_code=df.use.astype("category").cat.codes, class_code=df.vehicle_class.astype("category").cat.codes)


def fit_gbm(train: pd.DataFrame):
    """Tweedie GBM on loss per unit exposure, weighted by exposure."""
    t = _codes(train)
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=300, random_state=0)
    m.fit(t[GBM_FEATS], t.incurred / t.exposure, sample_weight=t.exposure)
    return m


def gbm_pure_premium(m, df):
    return m.predict(_codes(df)[GBM_FEATS])


def relativities(freq, sev) -> pd.DataFrame:
    """Multiplicative rating factors (exp of GLM coefficients) — the table that goes into a rate filing."""
    rows = []
    for model, part in ((freq, "frequency"), (sev, "severity")):
        for name, coef in model.params.items():
            if name == "Intercept":
                continue
            var = name.split("(")[1].split(",")[0]
            level = name.split("[T.")[1].rstrip("]")
            lo, hi = model.conf_int().loc[name]
            rows.append({"model": part, "factor": var, "level": level, "relativity": round(float(np.exp(coef)), 3),
                         "ci_low": round(float(np.exp(lo)), 3), "ci_high": round(float(np.exp(hi)), 3),
                         "p_value": round(float(model.pvalues[name]), 4)})
    return pd.DataFrame(rows)


def gini(actual: np.ndarray, pred: np.ndarray, exposure: np.ndarray) -> float:
    """Normalised Gini of losses ordered by predicted risk (exposure-weighted Lorenz curve)."""
    o = np.argsort(pred)
    cum_exp = np.cumsum(exposure[o]) / exposure.sum()
    cum_loss = np.cumsum(actual[o]) / actual.sum()
    return float(1 - 2 * np.trapezoid(cum_loss, cum_exp))


def double_lift(actual, a_pred, b_pred, exposure, bins: int = 10) -> pd.DataFrame:
    """Sort by ratio of model B to model A; in each decile compare each model's predicted loss with actual.
    The model whose predictions track actual losses better where they disagree wins."""
    df = pd.DataFrame({"actual": actual, "a": a_pred * exposure, "b": b_pred * exposure, "exp": exposure, "r": b_pred / a_pred})
    df["decile"] = pd.qcut(df.r.rank(method="first"), bins, labels=False) + 1
    g = df.groupby("decile")[["actual", "a", "b"]].sum()
    return (g.div(g.actual, axis=0)).round(3).rename(columns={"a": "glm_pred/actual", "b": "gbm_pred/actual"}).drop(columns="actual")
