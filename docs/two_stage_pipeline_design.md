# Design Change: Decoupled Two-Stage Directional Scoring & Normal Calibration

## 1. Motivation & Problem Statement

The goal of `find-optimal-weight` is to combine all relevant features across a population into a **1D "higher-is-better" composite score** whose distribution follows a **Normal distribution** ($\mathcal{N}(0, 1)$), enabling accurate z-score and percentile placement for any existing or newly observed entry.

### Limitations of the Previous Single-Stage KS Implementation

Previously, `OptimalWeightFinder` searched directly for linear weights $w$ on standardized features $Z$ to minimize the one-sample Kolmogorov–Smirnov (KS) statistic of $s = Z w$ via `scipy.optimize.differential_evolution` followed by `Nelder-Mead` polishing. While leak-free at inference time, this single-stage design had five structural drawbacks:

1. **Conflating feature importance with histogram shape ("noise beats signal")**:
   Minimizing KS chooses weights solely to cancel out sample skewness or histogram gaps rather than measuring shared signal. An uninformative feature that already happens to look Gaussian receives a higher weight than a genuinely important but skewed feature, while binary indicators (such as `extracurricular_activities`) can receive outsized raw-scale weights purely to smooth empirical CDF steps.
2. **Linear combinations cannot remove shared skewness**:
   If active features share the same skew direction (for example, right-skewed study hours or exam distributions with a ceiling/floor), *no* non-negative linear combination $Z w$ can eliminate that skewness.
3. **Insensitivity of KS in the distribution tails**:
   The KS objective $D(w) = \sup_z |F_n(z) - \Phi(z)|$ measures maximum vertical CDF distance. Because both $F_n(z)$ and $\Phi(z)$ converge to $0$ and $1$ in the tails, KS puts minimal pressure on the top and bottom 1–5% of the distribution—causing `normal_percentile` and `empirical_percentile` to diverge most on extreme entries.
4. **Poor high-dimensional scaling (`# of features`)**:
   * `differential_evolution` evaluates `popsize * k` candidates *per generation*, and `Nelder-Mead` maintains a $(k + 1)$-vertex derivative-free simplex whose search directions degrade beyond $k \approx 15\text{--}25$ features.
   * Gradient descent cannot be dropped directly onto the raw KS statistic because sorting and taking the outer `max` create $\mathcal{O}(N^2)$ non-differentiable rank-swap ridges and a 1-sample $\ell_\infty$ subgradient bottleneck, while the previous $u_i^2 / \sum_j u_j^2$ simplex map had vanishing gradients on every boundary face ($u_i = 0$).
5. **Categorical & missing-data biases**:
   * `OneHotEncoder(drop="first")` combined with strictly positive weights ($w_i \ge w_{\min} > 0$) forced the **alphabetically first** category to always score lowest (for example, dropping `"completed"` in `["completed", "none"]` or `"high"` in `["high", "low", "mid"]`).
   * A $C$-level categorical feature expanded into $C - 1$ dummy columns, automatically consuming $(C - 1) \cdot w_{\min}$ of the weight budget (and failing completely once active encoded columns exceeded $1 / w_{\min} = 20$).
   * `dropna` ran across *all* retained columns—including zero-weight `neutral_features`—unnecessarily discarding valid rows.

---

## 2. New Architecture: Decoupled Two-Stage Pipeline

The redesigned pipeline separates **how features are combined** (Stage 1) from **how the composite score is calibrated onto a Normal curve** (Stage 2):

![Two-Stage Optimizer Flowchart](optimizer_flowchart.png)

```mermaid
flowchart LR
    A["Raw Input Data / New Entry"] --> B["Preprocess & Directional Encoding"]
    B --> C["StandardScaler + Sign Alignment"]
    C --> D["Stage 1: Signal Weighting (s = Z w)"]
    D --> E["Stage 2: Monotonic Normalizer z = g(s)"]
    E --> F["N(0, 1) Score, z-score & Percentiles"]
```

### 2.1 Preprocessing, Categorical Fixes & Active-Only NA Filtering

1. **Active-only missing-value filtering**:
   Rows are dropped only when an **active (non-neutral)** feature is missing or unparseable. Missing values in zero-weight `neutral_features` are imputed internally with neutral baseline/mean placeholders so valid observations are preserved without triggering encoder warnings.
2. **Explicit ordinal categories (`ordinal_categories` / `--ordinal-categories`)**:
   Ordered categorical features (e.g., `{"tier": ["low", "mid", "high"]}`) map directly to a single directional column (`0.0, 1.0, ..., C - 1`), preserving exact user-defined order with one weight.
3. **Smart baseline selection for one-hot categoricals**:
   For active non-boolean one-hot columns without an explicit ordinal mapping, `OneHotEncoder` no longer drops the alphabetically first string. Instead, it computes a preliminary directional composite across active numeric/ordinal columns and drops the **lowest-performing category** (or `"False"` for boolean columns), ensuring remaining indicator columns align positively with performance.
4. **Per-input-feature `min_weight` allocation**:
   If an active input feature $f$ expands into $m_f = C - 1$ one-hot columns, its lower bound is distributed as $l_j = w_{\min} / m_f$ per dummy column. Every active *input* feature therefore has the same minimum floor $w_{\min}$ regardless of cardinality, and feasibility requires only $w_{\min} \le 1 / k_{\text{inputs}}$.

---

### 2.2 Stage 1 — Directional Feature Weighting (`weight_strategy`)

Given the standardized, sign-aligned active feature matrix $X \in \mathbb{R}^{N \times k}$ (where `negative_features` have already been multiplied by $-1$), Stage 1 computes non-negative weights on the lower-bounded simplex:

$$\Delta(l) = \left\{ w \in \mathbb{R}^k : w_j \ge l_j \;\forall j, \quad \sum_{j=1}^k w_j = 1 \right\}$$

#### Default Strategy: Regularized Constrained PCA (`weight_strategy="pca"`)

Stage 1 maximizes shared variance along the first latent achievement factor using a regularized Rayleigh quotient over $\Delta(l)$:

$$\max_{w \in \Delta(l)} \; J(w) = \frac{w^\top \tilde{R} w}{w^\top w} - \gamma \|w - w_{\text{eq}}\|_2^2$$

where $w_{\text{eq}, j} = \frac{1}{k_{\text{inputs}} \cdot m_j}$ is the equal-per-input-feature weight vector and $\tilde{R} = (1 - \alpha)\hat{R} + \alpha I_k$ is the Ledoit–Wolf shrunk correlation matrix ($\hat{R} = \frac{1}{N} X^\top X$).

Key mathematical design choices:

* **Why the Rayleigh quotient $\frac{w^\top \tilde{R} w}{w^\top w}$ instead of $w^\top \tilde{R} w$**:
  Because $\tilde{R}$ is positive semi-definite, $w^\top \tilde{R} w$ is convex; maximizing a convex quadratic over the $\ell_1$ simplex $\sum w_j = 1$ collapses all free weight onto a single vertex (1 feature). Normalizing by $w^\top w$ matches true $\ell_2$ Principal Component Analysis while optimizing directly over $\ell_1$-normalized weights $w \in \Delta(l)$.
* **Why Ledoit–Wolf shrinkage + $\gamma \|w - w_{\text{eq}}\|_2^2$ diversification**:
  When features are independent ($R = I_k$), the Rayleigh quotient is identically $1$ for every weight vector, and finite-sample correlation noise ($\pm 1 / \sqrt{N}$) would otherwise pick arbitrary subsets of features. With Ledoit–Wolf shrinkage $\alpha \in [0, 1]$ and gentle diversification ($\gamma = 0.5$), independent features converge uniquely to **exact equal per-input weights** $w_{\text{eq}}$, whereas genuine shared factors (such as correlated academic scores and study hours) dominate the objective and receive higher loadings.
* **Matrix-free $\mathcal{O}(N k)$ scalability**:
  Both the exact Ledoit–Wolf shrinkage intensity $\alpha$ and the analytic gradient
  $$\nabla_w J(w) = \frac{2(1 - \alpha)}{\|w\|_2^2} \Big(\hat{R} w - Q_{\hat{R}}(w)\, w\Big) - 2 \gamma (w - w_{\text{eq}})$$
  are evaluated via $\hat{R} w = \frac{1}{N} X^\top (X w)$ without materializing a $k \times k$ matrix when $k > N$. Each step projects onto $\Delta(l)$ in $\mathcal{O}(k \log k)$ time via `project_to_constrained_simplex`, solving 200–3,000+ feature problems in milliseconds.

#### Additional Stage 1 Strategies

* **`"equal"`**: Assigns $w_{\text{eq}}$ (equal weight per active input feature).
* **`"custom"`**: Normalizes explicit user-supplied rubric weights (`feature_weights={...}` / `--feature-weights`), splitting input-level categorical weights evenly across their encoded columns and validating against `min_weight`.
* **`"ks"`**: Retains the legacy derivative-free `differential_evolution` + `Nelder-Mead` KS search for backwards comparison.

---

### 2.3 Stage 2 — Monotonic Normal Calibration (`normalizer` / `ScoreNormalizer`)

Once Stage 1 produces raw linear composite scores $s = Z w$, Stage 2 fits a **strictly increasing** transformation $z = g(s)$ onto $\mathcal{N}(0, 1)$.

Because $g$ is strictly monotonic ($s_A > s_B \implies g(s_A) > g(s_B)$), **100% of Stage 1 rankings are preserved** while removing skewness and kurtosis.

| Normalizer | Mechanism | Best For |
| :--- | :--- | :--- |
| **`"quantile"`** *(default)* | Computes Blom normal scores $z_r = \Phi^{-1}\!\left(\frac{r - 0.375}{N + 0.25}\right)$ (averaging ties), fits a $C^1$-smooth Fritsch–Carlson monotone cubic Hermite spline (`PchipInterpolator`), extrapolates beyond `[min(s), max(s)]` with positive linear tail slopes estimated from `[1%, 10%]` and `[90%, 99%]`, and standardizes to exact `(mean=0, std=1)`. | General datasets ($N \ge 30$): guarantees near-exact $\mathcal{N}(0, 1)$ (`KS < 0.001`) across bulk and tails without hard-clipping unseen record-high/low entries. |
| **`"yeo-johnson"`** | Aligns skewed support boundaries with `0` and fits a 1-parameter `PowerTransformer(method="yeo-johnson", standardize=True)`, selecting the best fit between centered and support-aligned candidates. | Small samples or strictly parametric workflows requiring a 1-parameter smooth curve. |
| **`"none"`** | Identity mapping $g(s) = s$ (`optimized_scores == linear_scores`). | Pure linear weighted sums or pairing with legacy `weight_strategy="ks"`. |

---

### 2.4 Scoring a New Entry (`evaluate_student`)

For a new entry $x_{\text{new}}$:

1. Validate and canonicalize input features (allowing `None` / `NaN` on zero-weight `neutral_features`).
2. Apply the fitted ordinal mappings / `OneHotEncoder` and `StandardScaler.transform`, then multiply by `feature_signs`.
3. Compute Stage 1 linear composite score: $s_{\text{new}} = z_{\text{new}}^\top w$ (`StudentEvaluation.linear_score`).
4. Apply fitted `ScoreNormalizer`: $z_{\text{opt}} = g(s_{\text{new}})$ (`StudentEvaluation.optimized_score`).
5. Report `z_score`, `normal_percentile` ($100 \cdot \Phi((z_{\text{opt}} - \mu) / \sigma)$), and `empirical_percentile`.

---

## 3. Before vs. After Comparison on `input/student_scores.csv`

 Evaluated on all `2,000` students (`min_weight = 0.05`, `neutral_features = ("gender",)`, `negative_features = ("absence_days",)`):

| Metric / Behavior | Previous (`DE + Nelder-Mead` on KS) | New Default (`PCA + Quantile Normalizer`) |
| :--- | :--- | :--- |
| **Weight driver** | Accidental ECDF bump cancellation | Shared latent achievement variance ($\tilde{R}$) |
| **Top weighted features** | `math_score` (`+0.146`), `absence_days` (`-0.119`), `extracurricular` (`+0.093`) | `weekly_self_study_hours` (`+0.166`), `math_score` (`+0.126`), `absence_days` (`-0.104`), `history_score` (`+0.102`) |
| **Unrelated binary flags** (`part_time_job`, `extracurricular`) | Inflated up to `0.093` to smooth histogram steps | Pinned cleanly to `0.050` floor (or `0.000` when `min_weight=0`) |
| **Final KS statistic** | `0.004689` | **`0.000484`** (~10× closer to Normal) |
| **Final skewness / excess kurtosis** | `-0.0336` / `-0.0846` | **`-0.0000` / `-0.0297`** |
| **Sample student percentile** (empirical vs. normal fit) | Diverges in skewed/heavy tails | **`71.9%` empirical vs. `71.9%` normal fit** |
| **High-dimensional scaling** | Slows down >20 features; `min_weight=0.05` caps encoded cols at 20 | Solves 120–3,000+ features in **~15–30 ms** (`O(N k)` per step) |

---

## 4. API & CLI Summary

### Python API (`src/find_optimal_weight/optimizer.py`)

* **`OptimalWeightFinder` new parameters**:
  * `weight_strategy`: `"pca"` *(default)*, `"equal"`, `"custom"`, or `"ks"`
  * `normalizer`: `"quantile"` *(default)*, `"yeo-johnson"`, or `"none"`
  * `ordinal_categories`: `Mapping[str, Sequence[str]] | None` (ordered low-to-high levels)
  * `feature_weights`: `Mapping[str, float] | None` (used when `weight_strategy="custom"`)
  * `pca_diversification`: `float = 0.5` (L2 diversification weight $\gamma$)
* **`OptimizationResult` new fields**:
  * `linear_scores: np.ndarray` and `linear_ks_statistic: float` (Stage 1 pre-normalizer metrics)
  * `weight_strategy`, `normalizer`, `ordinal_mappings`, `score_normalizer`
* **`StudentEvaluation` new field**:
  * `linear_score: float` alongside `optimized_score`, `z_score`, `empirical_percentile`, and `normal_percentile`
* **New exported helpers**:
  * `ScoreNormalizer`, `project_to_constrained_simplex`, `parse_ordinal_categories`, `parse_feature_weights`, `VALID_WEIGHT_STRATEGIES`, `VALID_NORMALIZERS`

### CLI (`src/find_optimal_weight/cli.py`)

* `--weight-strategy {pca,equal,custom,ks}` (default: `pca`)
* `--normalizer {quantile,yeo-johnson,none}` (default: `quantile`)
* `--ordinal-categories col=low,mid,high ...`
* `--feature-weights col=weight ...`
* Legacy single-stage behavior remains accessible via:
  ```bash
  uv run find-optimal-weight --weight-strategy ks --normalizer none
  ```
