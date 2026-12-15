"""Fit the GLM rating plan and a GBM challenger, compare on a holdout, and export relativities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .core import (add_bands, double_lift, fit_gbm, fit_glms, gbm_pure_premium, gini, glm_pure_premium, portfolio,
                   relativities)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policies", type=int, default=120_000)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    df = add_bands(portfolio(a.policies))
    rng = np.random.default_rng(0)
    test_mask = rng.random(len(df)) < 0.3
    train, test = df[~test_mask], df[test_mask].reset_index(drop=True)

    freq, sev = fit_glms(train)
    gbm = fit_gbm(train)
    p_glm, p_gbm = glm_pure_premium(freq, sev, test), gbm_pure_premium(gbm, test)
    flat = np.full(len(test), train.incurred.sum() / train.exposure.sum())
    act, ex = test.incurred.to_numpy(), test.exposure.to_numpy()

    report = {
        "policies": len(df), "claim_frequency": round(float(df.claim_count.sum() / df.exposure.sum()), 4),
        "avg_pure_premium": round(float(df.incurred.sum() / df.exposure.sum()), 2),
        "holdout_gini": {"flat_rate": round(gini(act, flat + rng.normal(0, 1e-6, len(flat)), ex), 3),
                         "glm": round(gini(act, p_glm, ex), 3), "gbm": round(gini(act, p_gbm, ex), 3),
                         "true_risk (ceiling)": round(gini(act, test.true_pure_premium.to_numpy(), ex), 3)},
        "holdout_predicted_over_actual": {"glm": round(float((p_glm * ex).sum() / act.sum()), 3),
                                          "gbm": round(float((p_gbm * ex).sum() / act.sum()), 3)},
        "frequency_glm_deviance_explained": round(1 - freq.deviance / freq.null_deviance, 4),
    }
    dl = double_lift(act, p_glm, p_gbm, ex)
    report["double_lift (sorted by gbm/glm)"] = dl.reset_index().to_dict(orient="records")

    # where do the models disagree most? (the young-driver-in-Toronto interaction the GLM lacks)
    t = test.assign(ratio=p_gbm / p_glm)
    seg = t[t.ratio > t.ratio.quantile(0.95)].groupby(["age_band", "territory"]).size().sort_values(ascending=False).head(3)
    report["largest_gbm_uplift_segment"] = {f"{age} / {terr}": int(n) for (age, terr), n in seg.items()}
    rel = relativities(freq, sev)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rel.to_csv(out / "relativities.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print(rel[rel.model == "frequency"].head(14).to_string(index=False))


if __name__ == "__main__":
    main()
