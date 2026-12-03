"""Python port of the Team 7 (submission 3) pediatric sepsis mortality model.

The model was built and submitted in R (see ../R/get_sepsis_score.R). This
module loads the same saved model file and reproduces the R scoring step:

1. numeric features -> ridge iterative imputation (10 rounds, clipped to the training range)
2. categorical features -> one-hot indicators, with "missing" as its own level
3. shock index = heart rate / systolic blood pressure
4. four LightGBM members (25 bagged boosters in total), averaged per member,
   standardised and blended in logit space (weights 0.5 / 0.167 / 0.167 / 0.167)
5. Platt calibration, then an alert when the probability >= 0.1175

The preprocessing matches the R code exactly on synthetic test inputs (see
tests/test_parity.py); the LightGBM boosters are loaded from the same model
strings the R package saved.

    from sepsis_score import load_sepsis_model, get_sepsis_score
    model = load_sepsis_model()
    scores = get_sepsis_score(dataframe, model)   # columns: probSepsis, label
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import rdata
from scipy.special import expit, logit

MODEL_FILE = Path(__file__).resolve().parents[1] / "model" / "Team7_S3_model.rds"


def load_sepsis_model(path: str | Path = MODEL_FILE) -> dict:
    m = rdata.read_rds(str(path))
    for fm in m["fm"]:
        fm["boosters"] = [lgb.Booster(model_str=str(np.ravel(s)[0])) for s in fm["models"]]
    m["thresh"] = float(np.ravel(m["thresh"])[0])
    return m


def _as_r_character(value):
    """Mimic R's as.character() for values read from a CSV: TRUE/FALSE, 1 not 1.0, NA stays missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _numeric(df: pd.DataFrame, feats) -> np.ndarray:
    X = np.column_stack([pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float) for f in feats])
    X[~np.isfinite(X)] = np.nan
    return X


def _impute(X: np.ndarray, imp: dict) -> np.ndarray:
    Z = X.copy()
    missing = np.isnan(X)
    med = np.asarray(imp["med"], dtype=float)
    for j in range(Z.shape[1]):
        Z[missing[:, j], j] = med[j]
    if str(np.ravel(imp["type"])[0]) == "iter":
        lo, hi = np.asarray(imp["lo"], float), np.asarray(imp["hi"], float)
        cols = [j for j, c in enumerate(imp["co"]) if c is not None]
        for _ in range(10):
            for j in cols:
                rows = missing[:, j]
                if rows.any():
                    A = np.column_stack([np.ones(rows.sum()), np.delete(Z[rows], j, axis=1)])
                    Z[rows, j] = np.clip(A @ np.ravel(np.asarray(imp["co"][j], float)), lo[j], hi[j])
    return Z


def design_matrix(df: pd.DataFrame, fm: dict, model: dict) -> np.ndarray:
    num_feats = [str(f) for f in model["num_feats"]]
    X = _impute(_numeric(df, num_feats), fm["prep"]["imp"])
    blocks = []
    for f in model["cat_feats"]:
        values = [_as_r_character(v) for v in df[str(f)].tolist()] if str(f) in df else [None] * len(df)
        for level in fm["prep"]["lv"][str(f)]:
            if level is None:
                blocks.append([1.0 if v is None else 0.0 for v in values])
            else:
                blocks.append([1.0 if v == str(level) else 0.0 for v in values])
    onehot = np.array(blocks, dtype=float).T
    shock = X[:, num_feats.index("hr_bpm_adm")] / X[:, num_feats.index("sysbp_mmhg_adm")]
    return np.column_stack([X, onehot, shock])


def get_sepsis_score(data: pd.DataFrame, model: dict) -> pd.DataFrame:
    df = pd.DataFrame(data).reset_index(drop=True)
    z = np.zeros(len(df))
    for i, fm in enumerate(model["fm"]):
        x = design_matrix(df, fm, model)
        raw = np.mean([b.predict(x, raw_score=True) for b in fm["boosters"]], axis=0)
        mu, sd = np.asarray(model["std"][i], float)
        z += float(model["weights"][i]) * (raw - mu) / sd
    p = np.clip(expit(z), 1e-6, 1 - 1e-6)
    a, b = np.asarray(model["platt"], float)
    prob = expit(a + b * logit(p))
    return pd.DataFrame({"probSepsis": prob, "label": prob >= model["thresh"]})
