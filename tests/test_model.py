import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from make_synthetic_patients import make_patients  # noqa: E402
from sepsis_score import design_matrix, get_sepsis_score, load_sepsis_model  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return load_sepsis_model()


@pytest.fixture(scope="module")
def patients():
    return make_patients(n=200, seed=1)


def test_model_structure(model):
    assert len(model["num_feats"]) == 18 and len(model["cat_feats"]) == 51  # 69 inputs
    assert [len(fm["boosters"]) for fm in model["fm"]] == [10, 5, 5, 5]  # 25 bagged boosters
    assert np.isclose(sum(model["weights"]), 1.0)


def test_scores_are_valid_probabilities(model, patients):
    out = get_sepsis_score(patients, model)
    assert len(out) == len(patients)
    assert out["probSepsis"].between(0, 1).all()
    assert (out["label"] == (out["probSepsis"] >= model["thresh"])).all()


def test_scoring_is_deterministic(model, patients):
    a = get_sepsis_score(patients, model)["probSepsis"]
    b = get_sepsis_score(patients, model)["probSepsis"]
    assert np.array_equal(a, b)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
def test_python_preprocessing_matches_r(model, patients, tmp_path):
    csv = tmp_path / "patients.csv"
    patients.to_csv(csv, index=False)
    subprocess.run(["Rscript", "tests/r_design_matrices.R", str(csv), str(tmp_path / "x")],
                   cwd=ROOT, check=True)
    # Read back through the same CSV so both languages see identical inputs
    reread = pd.read_csv(csv, keep_default_na=True)
    for i, fm in enumerate(model["fm"], start=1):
        r = pd.read_csv(tmp_path / f"x_{i}.csv").to_numpy(dtype=float)
        py = design_matrix(reread, fm, model)
        assert r.shape == py.shape == (len(patients), 173)
        assert np.allclose(r, py, rtol=1e-10, atol=1e-10)
