# Find Optimal Weight

Combines directional student features into a meaningful 1D composite score and monotonically calibrates that score onto a standard normal distribution ($\mathcal{N}(0, 1)$) so any existing or unseen entry can be placed accurately on the bell curve.

## Dataset

The student scores dataset (`input/student_scores.csv`) is sourced from Kaggle: [Student Scores](https://www.kaggle.com/datasets/markmedhat/student-scores).

## Pipeline Overview

![Optimizer Pipeline Flowchart](docs/optimizer_flowchart.png)

## Two-Stage Approach

Rather than choosing feature weights solely to flatten histogram bumps, the pipeline separates **Stage 1 (meaningful directional feature weighting)** from **Stage 2 (monotonic normal calibration)**:

### 1. Data Preprocessing & Categorical Handling

* **Excluded columns**: Drops `id`, `first_name`, `last_name`, `email`, and `career_aspiration` by default (configurable via `--drop-columns`).
* **Negatively weighted features**: Features where a higher value should *lower* the score (default: `absence_days`, configurable via `--negative-features`) have their standardized column sign-flipped (`-1`) before weighting.
* **Neutral features**: Features kept in the data with a fixed weight of `0` so they never affect the score (default: `gender`, configurable via `--neutral-features`). Missing values in neutral columns do **not** cause valid rows to be dropped during preprocessing.
* **Directional categorical encoding**:
  * **Ordinal categories (`--ordinal-categories`)**: Ordered categories (e.g., `tier=low,mid,high`) are encoded directly into a single directional ordinal column (`0, 1, ..., C-1`).
  * **Smart baseline one-hot encoding**: Boolean and nominal categorical columns are encoded with `OneHotEncoder`, automatically choosing `"False"` for booleans and the lowest-performing category (measured against directional numeric features) as the dropped baseline instead of penalizing whichever category comes first alphabetically.
  * **Per-input-feature `min_weight` budget**: When an input categorical feature expands into $m = C - 1$ dummy columns, its minimum weight floor is split as $w_{\min} / m$ per dummy column so multi-category features do not consume $(C - 1) \cdot w_{\min}$ of the weight budget.
* **Numeric sanitization & active NA filtering**: Cleans stray whitespace and literal escape sequences (e.g., `\t41`), coerces numeric columns to `float64`, and drops rows with missing values in active (non-neutral) features.

### 2. Stage 1 — Directional Feature Weighting (`--weight-strategy`)

Standardizes all active encoded columns via `StandardScaler` and determines non-negative standardized weights summing to `1`:

* **`pca` (default — Regularized Constrained 1st Principal Component)**: Maximizes shared signal variance across the matrix-free Ledoit–Wolf shrunk correlation matrix $\tilde{R}$:
  $$\max_{w \in \Delta(l)} \; \frac{w^\top \tilde{R} w}{w^\top w} - \gamma \|w - w_{\text{eq}}\|_2^2$$
  Solved via analytic projected gradient ascent in $O(N k)$ per iteration—rewarding features that co-move with overall achievement, shrinking uncorrelated features smoothly toward equal per-input weights, and scaling effortlessly to hundreds or thousands of features without derivative-free global search.
* **`equal`**: Equal weight across all active input features.
* **`custom`**: Explicit rubric weights supplied via `--feature-weights` (`feature_weights={...}`).
* **`ks` (legacy)**: Direct derivative-free Kolmogorov–Smirnov minimization via `differential_evolution` + `Nelder-Mead`.

### 3. Stage 2 — Monotonic Normal Calibration (`--normalizer`)

Applies a strictly increasing transformation $z = g(s)$ to the Stage 1 composite score $s = Z w$, preserving 100% of Stage 1 rank ordering while placing scores onto $\mathcal{N}(0, 1)$:

* **`quantile` (default — Smooth Rank-Normal + Linear Tail Extrapolation)**: Maps Blom normal quantiles via monotone cubic Hermite interpolation (`PchipInterpolator`) with positive linear tail slopes beyond historical `[min, max]`, achieving near-exact normality (`KS < 0.001`) without clipping unseen record-high or record-low entries.
* **`yeo-johnson`**: Support-aligned 1-parameter Yeo–Johnson power transform (`PowerTransformer`) for low-parameter parametric skewness correction.
* **`none`**: Keeps the raw Stage 1 linear composite score ($g(s) = s$).

## Usage

Run via the installed CLI entry point, directly via the root script, or interactively in [notebooks/find_optimal_weight.ipynb](notebooks/find_optimal_weight.ipynb):

```bash
uv run find-optimal-weight
# or
.venv/bin/python find-optimal-weight.py
```

### Evaluate a Student & Highlight on the Chart

```bash
# Named key=value pairs
uv run find-optimal-weight --student-scores \
  gender=male part_time_job=False absence_days=3 \
  extracurricular_activities=True weekly_self_study_hours=20 \
  math_score=85 history_score=80 physics_score=88 \
  chemistry_score=84 biology_score=82 english_score=79 geography_score=86

# Custom rubric weights with ordinal categorical levels and Yeo-Johnson normalizer
uv run find-optimal-weight \
  --weight-strategy custom \
  --feature-weights math_score=2 physics_score=2 absence_days=1 \
  --normalizer yeo-johnson
```

Or programmatically in Python:

```python
from find_optimal_weight import OptimalWeightFinder

finder = OptimalWeightFinder(
    min_weight=0.05,
    weight_strategy="pca",      # "pca" | "equal" | "custom" | "ks"
    normalizer="quantile",      # "quantile" | "yeo-johnson" | "none"
)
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
print("linear_score:", student.linear_score)
print("optimized_score:", student.optimized_score)
print("normal_percentile:", student.normal_percentile)
finder.plot_distribution(result, "output/std_dev.png", student=student)
```

### CLI Options

```bash
uv run find-optimal-weight \
  --input input/student_scores.csv \
  --output-csv output/student_scores_with_optimized_data.csv \
  --output-chart output/std_dev.png \
  --weight-strategy pca \
  --normalizer quantile \
  --drop-columns id first_name last_name email career_aspiration \
  --negative-features absence_days \
  --neutral-features gender \
  --ordinal-categories \
  --categorical-columns \
  --min-weight 0.05 \
  --seed 42
```

Pass `--no-plot` to skip chart generation.

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
