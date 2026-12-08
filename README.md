# Find Optimal Weight

Determines non-negative feature weights (summing to 1, each above a configurable minimum weight floor) so that the weighted sum of student features approximates a normal distribution as closely as possible.

## Dataset

The student scores dataset (`input/student_scores.csv`) is sourced from Kaggle: [Student Scores](https://www.kaggle.com/datasets/markmedhat/student-scores).

## Pipeline Overview

![Optimizer Pipeline Flowchart](docs/optimizer_flowchart.png)

## Approach

### 1. Data Preprocessing

* **Excluded columns**: Drops `id`, `first_name`, `last_name`, `email`, and `career_aspiration` by default (configurable via `--drop-columns`).
* **Negatively weighted features**: Features where a higher value should *lower* the score (default: `absence_days`, configurable via `--negative-features`) have their standardized column sign-flipped before optimization, so the non-negative weight constraint applies to the flipped value. Their reported weights are negative.
* **Neutral features**: Features kept in the data but given a fixed weight of `0` so they never affect the score (default: `gender`, configurable via `--neutral-features`). They are still validated, encoded, written to the output CSV, and required when scoring a student, but students who differ only in a neutral feature receive identical scores. Neutral columns are excluded from the `min_weight` constraint.
* **Categorical-to-numeric conversion**: Automatically detects boolean (`part_time_job`, `extracurricular_activities`) and non-numeric string categorical columns (`gender`) and converts them to numeric `0`/`1` indicator columns via `OneHotEncoder(drop="first")` (e.g., `gender_male`, `part_time_job_True`, `extracurricular_activities_True`). Additional numeric-coded categorical columns can also be explicitly encoded with `--categorical-columns` (which overrides `--drop-columns` for those columns).
* **Numeric sanitization**: Cleans stray whitespace and literal escape sequences (e.g., `\t41`) and coerces all numeric feature columns to `float64` **before** missing-value handling.
* **Missing values**: Drops rows containing any missing or unparseable values across all retained columns (`dropna`).

### 2. Feature Scaling

* Standardizes all numeric and encoded feature columns using `StandardScaler` so features are optimized on a common scale.
* Reports both **standardized weights** (applied to `StandardScaler`-transformed columns, satisfying $w_i \ge w_{\min}$ and $\sum w_i = 1$) and **equivalent raw-scale weights** ($w_i^{\text{raw}} \propto s_i w_i / \sigma_i$ with sign $s_i = -1$ for negatively weighted features, normalized so $\sum |w_i^{\text{raw}}| = 1$), which yield the exact same distribution shape and KS statistic when applied directly to the numeric/encoded columns in the output CSV.

### 3. Objective Function

* Measures normality via the one-sample **Kolmogorov–Smirnov (KS) statistic** comparing the empirical CDF of the weighted sum against $\mathcal{N}(\hat{\mu}, \hat{\sigma}^2)$.
* Note: because $\hat{\mu}$ and $\hat{\sigma}$ are estimated from the sample itself (the Lilliefors setting), the KS statistic is used strictly as a distance objective rather than relying on standard KS $p$-values.

### 4. Constrained Global Optimization

* Because the KS statistic is piecewise non-smooth/non-differentiable, gradient-based methods like `SLSQP` easily stall in poor local minima.
* Optimization uses derivative-free global search (`scipy.optimize.differential_evolution`) followed by local `Nelder-Mead` polishing over a constrained simplex parameterization:
  $$w_i = w_{\min} + (1 - k \cdot w_{\min}) \cdot \frac{u_i^2}{\sum_{j=1}^k u_j^2}, \qquad u_i \ge 0$$
  This enforces $w_i \ge w_{\min}$ (default `--min-weight 0.05`) and $\sum_{i=1}^k w_i = 1$ exactly at every evaluation while preserving reachability of boundary solutions ($w_i = w_{\min}$).

### 5. Output, Student Scoring & Optional Plotting

* Saves the cleaned, numeric/encoded dataset with `optimized_scores` and empirical `percentile` (`0–100`) columns to `output/student_scores_with_optimized_data.csv`.
* Optionally evaluates a single student's features (`--student-scores` or `result.score_student(...)`), outputting their `optimized_score`, z-score, and percentile standing.
* Optionally saves a histogram overlaid with the fitted normal PDF to `output/std_dev.png` (disable with `--no-plot`). When student features are provided, the chart highlights where the student stands with a dashed reference line, marker on the fitted curve, and callout box.

## Usage

Run via the installed CLI entry point, directly via the root script, or interactively in the Jupyter notebook [notebooks/find_optimal_weight.ipynb](notebooks/find_optimal_weight.ipynb):

```bash
uv run find-optimal-weight
# or
.venv/bin/python find-optimal-weight.py
```

### Interactive Notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ah6511/find-optimal-weight/blob/main/notebooks/find_optimal_weight.ipynb)

Open `notebooks/find_optimal_weight.ipynb` in Google Colab, VS Code, or Jupyter (using the `.venv` Python kernel — `ipykernel` is included in the `dev` dependency group) to run the optimization, inspect weights and percentiles, render the fitted normal curve inline, and interactively evaluate individual students. When opened in Google Colab, Cell 1 automatically clones the repository so all code and data load with **Runtime → Run all**.

### Evaluate a Student & Highlight on the Chart

Pass student features either as `key=value` pairs or in input column order (`gender`, `part_time_job`, `absence_days`, `extracurricular_activities`, `weekly_self_study_hours`, `math_score`, `history_score`, `physics_score`, `chemistry_score`, `biology_score`, `english_score`, `geography_score`):

```bash
# Named key=value pairs
uv run find-optimal-weight --student-scores \
  gender=male part_time_job=False absence_days=3 \
  extracurricular_activities=True weekly_self_study_hours=20 \
  math_score=85 history_score=80 physics_score=88 \
  chemistry_score=84 biology_score=82 english_score=79 geography_score=86

# Positional values (space- or comma-separated)
uv run find-optimal-weight --student-scores male False 3 True 20 85 80 88 84 82 79 86
```

Or programmatically in Python:

```python
from find_optimal_weight import OptimalWeightFinder

finder = OptimalWeightFinder(min_weight=0.05)
result = finder.fit_csv("input/student_scores.csv")

student = result.score_student({
    "gender": "male",
    "part_time_job": False,
    "absence_days": 3,
    "extracurricular_activities": True,
    "weekly_self_study_hours": 20,
    "math_score": 85,
    "history_score": 80,
    "physics_score": 88,
    "chemistry_score": 84,
    "biology_score": 82,
    "english_score": 79,
    "geography_score": 86,
})
print("optimized_score:", student.optimized_score)
finder.plot_distribution(result, "output/std_dev.png", student=student)
```

### CLI Options

```bash
uv run find-optimal-weight \
  --input input/student_scores.csv \
  --output-csv output/student_scores_with_optimized_data.csv \
  --output-chart output/std_dev.png \
  --drop-columns id first_name last_name email career_aspiration \
  --negative-features absence_days \
  --neutral-features gender \
  --categorical-columns \
  --min-weight 0.05 \
  --seed 42
```

Pass `--no-plot` to skip chart generation.

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
