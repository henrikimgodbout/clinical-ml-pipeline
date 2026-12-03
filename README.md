# Pediatric Sepsis Mortality Prediction

A machine learning model that estimates, at hospital admission, which children under 5 with suspected sepsis are at highest risk of dying in hospital. It uses 69 routinely recorded variables (vital signs, coma scale, symptoms, labs and social factors).

**Ranked 1st of 8 teams** on the BMEG 423 (UBC) course leaderboard, with the **highest hidden-set AUC (0.820)** of all submissions.

<img src="figures/leaderboard.png" width="560" alt="Course leaderboard: Team 7 first with a hidden-set score of 1.49">

## The problem

Sepsis is a life-threatening response to infection, and most child deaths from it occur in low- and middle-income countries. A risk score that runs on data already collected at admission could help staff decide who needs attention first.

**Data.** The 2024 Pediatric Sepsis Data Challenge, built on the Smart Discharges study of children under 5 in Uganda. The records are synthetic, generated from real patients to protect privacy.

- Training: 1,980 children, 77 deaths (3.9%)
- Test: 906 children, 48 deaths (5.3%)
- Hidden evaluation: 1,800 children, 64 deaths (3.6%), with outcomes withheld

The data cannot be redistributed, so it is not included (see [`data/README.md`](data/README.md)).

**Constraints.** CPU only, under 10 minutes for ~2,000 patients, at most one non-standard package, three submissions. Scoring combined F1, AUPRC, net benefit (decision-curve analysis) and calibration error.

## What we learned: simpler beat "perfect"

<img src="figures/scores_by_submission.png" width="640" alt="Weighted scores of the three submissions on training, test and hidden data">

The first two submissions were heavily tuned ensembles with up to 500 trees per model. They caught every training death and scored 10.18 on training data, but only 0.79 and 0.81 on new patients. **A near-perfect training score was a warning sign, not a success.**

For the final submission the team:

- trained **226 candidate models**, from penalized logistic regression to deep tree ensembles, and combined them into **26,636 weighted blends**;
- chose a blend using three independent checks: cross-validation, the test set, and a simulation of **2,880 plausible hidden-set answer keys** consistent with the published results. On the test set, the simulation predicted real scores far better than training cross-validation did (correlation 0.85–0.92 vs 0.62);
- deliberately favoured small, low-capacity models.

Simplifying **nearly doubled the hidden-set score, from 0.81 to 1.49**.

## Final model

```mermaid
flowchart LR
    A["69 admission variables<br/>18 numeric, 51 categorical"] --> B["Ridge iterative imputation<br/>(10 rounds, clipped to training range)"]
    A --> C["One-hot encoding<br/>158 indicators, 'missing' kept as a level"]
    B --> D["Shock index<br/>heart rate / systolic BP"]
    B & C & D --> E["4 small LightGBM members<br/>12-55 boosting rounds, 25 bagged copies"]
    E --> F["Blend in logit space<br/>weights 0.5 / 0.17 / 0.17 / 0.17"]
    F --> G["Platt calibration"]
    G --> H["Alert if risk >= 11.75%"]
```

| Design choice | Reason |
|---|---|
| Gradient-boosted trees (LightGBM) | Tree models still outperform deep learning on tabular data of this size |
| Shock index as an extra feature | Predicts death in pediatric septic shock |
| Few boosting rounds, bagged copies | Limits memorization of the 77 training deaths and reduces variance |
| Platt calibration, then threshold | Boosted trees give distorted probabilities. The alert threshold was chosen on out-of-fold predictions |

## Results

| Set | Weighted score | AUC | AUPRC | F1 | Net benefit | Calibration error | Deaths caught |
|---|---|---|---|---|---|---|---|
| Test | 4.01 | 0.830 | 0.385 | 0.410 | 0.020 | 0.014 | 24 of 48 |
| Hidden | **1.49** | **0.820** | 0.159 | 0.238 | 0.005 | 0.006 | 25 of 64 |

For comparison, the course's example model scored 0.73 (test) and 0.17 (hidden). Hidden-set net benefit was positive, so acting on the alerts does slightly more good than harm.

## Run it

**R (the submitted model).** Requires the `lightgbm` R package. Run from the repository root:

```r
source("R/get_sepsis_score.R")
model  <- load_sepsis_model()
scores <- get_sepsis_score(read.csv("data/synthetic_patients.csv", na.strings = ""), model)
```

**Python port.** A Python version of the scoring step that loads the same model file:

```bash
pip install -r requirements.txt
python -m pytest                       # 4 tests, including Python vs R parity
python python/make_synthetic_patients.py
```
```python
import sys; sys.path.insert(0, "python")
import pandas as pd
from sepsis_score import load_sepsis_model, get_sepsis_score
scores = get_sepsis_score(pd.read_csv("data/synthetic_patients.csv"), load_sepsis_model())
```

The Python preprocessing produces exactly the same 173-column design matrices as the R code on test inputs ([`tests/test_model.py`](tests/test_model.py)). `data/synthetic_patients.csv` contains **random fake records** with the right columns. It exists only so the code can be run without the challenge data, and its scores mean nothing clinically.

## Limitations

- **Proof of concept.** Trained on synthetic data from one setting. It needs validation on real patients before any clinical use.
- **Some memorization remains.** Training AUC is 0.999 vs 0.82 on new patients.
- **Optimistic final scores.** The final blend was chosen using test scores and simulated hidden outcomes, a form of using evaluation feedback.
- **Missed deaths cluster in stable-looking children.** Most missed deaths had a normal coma score.
- **The 11.75% alert threshold** maximises the course score, not a clinically agreed trade-off.

## My contribution

Six-person course team. I built and optimised the prediction model with one teammate, and presented the final design and conclusions. The other four teammates covered background research, dataset preprocessing, results and next steps. The Python port, parity tests and this write-up were added afterwards.

**Team 7:** Sanad Badawi, Michelle Fong, Henri Kim Godbout, U-Ju Jang, Harjaap Parmar and Nitin Ramachandran.

**How I used AI during the project.** I used AI coding assistants (mainly Claude, also ChatGPT) throughout: to write and debug the R code, to go through the data files, and to test and compare 226 model variants faster when choosing the final blend.

## Repository layout

```
R/get_sepsis_score.R     submitted scoring code (load_sepsis_model, get_sepsis_score)
model/                   trained model (all 25 LightGBM boosters stored as text inside the .rds)
python/                  Python port, synthetic-record generator, figure script
tests/                   pytest checks and the R helper used for the parity test
figures/                 figures in this README
data/                    data notes and synthetic example records
```

## Tools

R · LightGBM · Python · pandas · NumPy · SciPy · pytest. Claude was used during the course project (see above) and again for this portfolio version (Python port, tests and documentation). All results were rerun and checked.

## References

- Huxford C. et al. (2024). *The 2024 Pediatric Sepsis Challenge: Predicting in-hospital mortality in children with suspected sepsis in Uganda.* Pediatr. Crit. Care Med.
- Ke G. et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS.
- Grinsztajn L., Oyallon E., Varoquaux G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS.
- Platt J. C. (1999). *Probabilistic outputs for support vector machines.* Advances in Large Margin Classifiers.
- Vickers A. J., Elkin E. B. (2006). *Decision curve analysis.* Med. Decis. Making.
- Rousseaux J. et al. (2013). *Prognostic value of shock index in children with septic shock.* Pediatr. Emerg. Care.
