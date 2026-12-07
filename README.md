# Find Optimal Weight

Determines non-negative feature weights (summing to 1, each above a configurable minimum weight floor) so that the weighted sum of numeric score columns approximates a normal distribution as closely as possible.

## Approach

### 1. Data Preprocessing

* **Excluded columns**: Drops `test_preparation_course` by default (a binary `0`/`1` indicator excluded from the continuous score weighted sum; configurable via `--drop-columns`).
* **Numeric sanitization**: Cleans stray whitespace and literal escape sequences (e.g., `\t41` in `math_score`) and coerces all remaining feature columns to `float64` **before** missing-value handling.
* **Missing values**: Drops rows containing any missing or unparseable values across the selected feature columns (`dropna`).

### 2. Feature Scaling

* Standardizes all feature columns using `StandardScaler` so features are optimized on a common scale.
* Reports both **standardized weights** (applied to `StandardScaler`-transformed columns, satisfying $w_i \ge w_{\min}$ and $\sum w_i = 1$) and **equivalent raw-scale weights** ($w_i^{\text{raw}} \propto w_i / \sigma_i$, normalized to sum to 1), which yield the exact same distribution shape and KS statistic when applied directly to the raw CSV columns.

### 3. Objective Function

* Measures normality via the one-sample **Kolmogorov–Smirnov (KS) statistic** comparing the empirical CDF of the weighted sum against $\mathcal{N}(\hat{\mu}, \hat{\sigma}^2)$.
* Note: because $\hat{\mu}$ and $\hat{\sigma}$ are estimated from the sample itself (the Lilliefors setting), the KS statistic is used strictly as a distance objective rather than relying on standard KS $p$-values.

### 4. Constrained Global Optimization

* Because the KS statistic is piecewise non-smooth/non-differentiable, gradient-based methods like `SLSQP` easily stall in poor local minima.
* Optimization uses derivative-free global search (`scipy.optimize.differential_evolution`) followed by local `Nelder-Mead` polishing over a constrained simplex parameterization:
  $$w_i = w_{\min} + (1 - k \cdot w_{\min}) \cdot \frac{u_i^2}{\sum_{j=1}^k u_j^2}, \qquad u_i \ge 0$$
  This enforces $w_i \ge w_{\min}$ (default `--min-weight 0.05`) and $\sum_{i=1}^k w_i = 1$ exactly at every evaluation while preserving reachability of boundary solutions ($w_i = w_{\min}$).

### 5. Output, Student Scoring & Optional Plotting

* Saves the cleaned dataset with the `optimized_scores` column to `output/student_scores_with_optimized_data.csv`.
* Optionally evaluates a single student's scores (`--student-scores` or `result.score_student(...)`), outputting their `optimized_score`, z-score, and percentile standing.
* Optionally saves a histogram overlaid with the fitted normal PDF to `output/std_dev.png` (disable with `--no-plot`). When student scores are provided, the chart highlights where the student stands with a dashed reference line, marker on the fitted curve, and callout box.

## Usage

Run via the installed CLI entry point or directly via the root script:

```bash
uv run find-optimal-weight
# or
.venv/bin/python find-optimal-weight.py
```

### Evaluate a Student & Highlight on the Chart

Pass student scores either as `key=value` pairs or in feature column order (`math_score`, `reading_score`, `writing_score`, `science_score`):

```bash
# Named key=value pairs
uv run find-optimal-weight --student-scores math_score=85 reading_score=78 writing_score=82 science_score=90

# Positional values (space- or comma-separated)
uv run find-optimal-weight --student-scores 85 78 82 90
uv run find-optimal-weight --student-scores 85,78,82,90
```

Or programmatically in Python:

```python
from find_optimal_weight import OptimalWeightFinder

finder = OptimalWeightFinder(min_weight=0.05)
result = finder.fit_csv("input/student_scores.csv")

student = result.score_student({
    "math_score": 85,
    "reading_score": 78,
    "writing_score": 82,
    "science_score": 90,
})
print("optimized_score:", student.optimized_score)
finder.plot_distribution(result, "output/std_dev.png", student=student)
```

### CLI Options

```bash
uv run find-optimal-weight \
  --input csv/student_scores.csv \
  --output-csv output/student_scores_with_optimized_data.csv \
  --output-chart chart/std_dev.png \
  --drop-columns test_preparation_course \
  --min-weight 0.05 \
  --seed 42 \
  --student-scores math_score=85 reading_score=78 writing_score=82 science_score=90
```

Pass `--no-plot` to skip chart generation.

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
