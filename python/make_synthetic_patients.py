"""Generate fake admission records with the 69 input columns the model expects.

The real (already synthetic) challenge data cannot be redistributed, so these
random rows exist only to show that the code runs end to end and to test the
Python port against the R code. They are not realistic patients and the
model's outputs on them mean nothing clinically.

    python python/make_synthetic_patients.py  ->  data/synthetic_patients.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rdata

ROOT = Path(__file__).resolve().parents[1]


def make_patients(n: int = 200, seed: int = 0, missing_rate: float = 0.08) -> pd.DataFrame:
    m = rdata.read_rds(str(ROOT / "model" / "Team7_S3_model.rds"))
    prep = m["fm"][0]["prep"]
    rng = np.random.default_rng(seed)
    cols = {}
    lo = np.asarray(prep["imp"]["lo"], float)
    hi = np.asarray(prep["imp"]["hi"], float)
    for j, f in enumerate(m["num_feats"]):
        x = rng.uniform(lo[j], hi[j], n).round(1)
        x[rng.random(n) < missing_rate] = np.nan
        cols[str(f)] = x
    for f in m["cat_feats"]:
        levels = [str(v) for v in prep["lv"][str(f)] if v is not None]
        x = rng.choice(levels, n).astype(object)
        x[rng.random(n) < missing_rate] = None
        cols[str(f)] = x
    return pd.DataFrame(cols)


if __name__ == "__main__":
    out = ROOT / "data" / "synthetic_patients.csv"
    make_patients().to_csv(out, index=False)
    print(f"Wrote {out.relative_to(ROOT)}")
