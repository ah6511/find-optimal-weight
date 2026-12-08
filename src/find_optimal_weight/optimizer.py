from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.special import ndtr
from scipy.stats import kstest, kurtosis, norm, skew
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_ZERO_TOL = 1e-12
_ESCAPED_WS_RE = re.compile(r"\\[trn]")
_INT_LIKE_FLOAT_RE = re.compile(r"^[-+]?\d+\.0+$")

DEFAULT_DROP_COLUMNS: tuple[str, ...] = (
    "id",
    "first_name",
    "last_name",
    "email",
    "career_aspiration",
)

# Input features where a higher value should LOWER the optimized score. Their
# standardized columns are sign-flipped before optimization so that the
# non-negative weight constraint applies to the flipped ("lower is better") value.
DEFAULT_NEGATIVE_FEATURES: tuple[str, ...] = ("absence_days",)

# Input features kept in the data (validated, encoded, required when scoring a
# student) but with weight fixed at 0, so they never influence the optimized score.
DEFAULT_NEUTRAL_FEATURES: tuple[str, ...] = ("gender",)


@dataclass(frozen=True)
class StudentEvaluation:
    """Evaluation of a single student's scores against the fitted distribution."""

    student_scores: dict[str, float | str]
    optimized_score: float
    z_score: float
    empirical_percentile: float
    normal_percentile: float


@dataclass(frozen=True)
class OptimizationResult:
    """Results of optimizing feature weights for normality."""

    features: list[str]
    input_features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    negative_features: list[str]
    # Input features whose encoded columns have weight fixed at 0.
    neutral_features: list[str]
    # +1/-1 per encoded feature; -1 means higher values lower the optimized score.
    feature_signs: np.ndarray
    # Weight magnitudes on standardized features (summing to 1; each >= min_weight,
    # except neutral features, which are exactly 0).
    # The effective contribution of feature i is feature_signs[i] * standardized_weights[i].
    standardized_weights: np.ndarray
    # Signed equivalent weights for the unscaled (encoded) columns, normalized so
    # sum(abs(raw_weights)) == 1.
    raw_weights: np.ndarray
    scaler: StandardScaler
    categorical_encoder: OneHotEncoder | None
    initial_ks_statistic: float
    optimal_ks_statistic: float
    skewness: float
    excess_kurtosis: float
    n_rows_input: int
    n_rows_used: int
    success: bool
    message: str
    df_with_scores: pd.DataFrame
    optimized_scores: np.ndarray

    def score_student(
        self,
        student_scores: Mapping[str, Any] | Sequence[Any],
    ) -> StudentEvaluation:
        """Compute ``optimized_score`` and distribution standing for a single student."""
        return evaluate_student(self, student_scores)


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Sanitize a numeric column and coerce values to float64, turning invalid entries into NaN."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)

    cleaned = (
        series.astype("string")
        .str.replace(r"\\[trn]", "", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def normalize_categorical_value(value: Any) -> str | None:
    """Normalize a single categorical value to a canonical string, or None if missing."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        if float(value).is_integer():
            return str(int(value))
        return str(float(value))
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = _ESCAPED_WS_RE.sub("", str(value)).strip()
    if not text:
        return None
    if _INT_LIKE_FLOAT_RE.match(text):
        return str(int(float(text)))
    return text


def clean_categorical_series(series: pd.Series) -> pd.Series:
    """Sanitize a categorical column into canonical strings, preserving missing values as NA."""
    normalized = [normalize_categorical_value(val) for val in series]
    return pd.Series(normalized, index=series.index, dtype="string")


def is_auto_categorical_series(series: pd.Series) -> bool:
    """Return True if ``series`` should be auto-encoded as a categorical feature.

    Detects boolean columns, pandas Categorical columns, and non-numeric string/object
    columns that contain no numeric values (leaving dirty numeric columns such as
    ``["\\t41", "55", "N/A"]`` to numeric sanitization).
    """
    if pd.api.types.is_bool_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False
    numeric_attempt = clean_numeric_series(non_null)
    return bool(numeric_attempt.isna().all())


def _encode_features(
    cleaned_df: pd.DataFrame,
    input_features: Sequence[str],
    categorical_features: Sequence[str],
    encoder: OneHotEncoder | None,
) -> pd.DataFrame:
    """Build the numeric/one-hot-encoded feature matrix preserving original column order."""
    if not categorical_features or encoder is None:
        return cleaned_df[list(input_features)].astype(float)

    cat_list = list(categorical_features)
    encoded_values = encoder.transform(cleaned_df[cat_list].astype(str))
    encoded_names = list(encoder.get_feature_names_out(cat_list))

    # Map each categorical column to its slice of one-hot-encoded columns.
    cat_blocks: dict[str, pd.DataFrame] = {}
    offset = 0
    for col, categories in zip(cat_list, encoder.categories_, strict=True):
        width = len(categories) - 1  # drop="first"
        block_names = encoded_names[offset : offset + width]
        cat_blocks[col] = pd.DataFrame(
            encoded_values[:, offset : offset + width],
            columns=block_names,
            index=cleaned_df.index,
            dtype=float,
        )
        offset += width

    ordered_parts: list[pd.DataFrame] = []
    for col in input_features:
        if col in cat_blocks:
            ordered_parts.append(cat_blocks[col])
        else:
            ordered_parts.append(cleaned_df[[col]].astype(float))

    return pd.concat(ordered_parts, axis=1)


def _encoded_column_owners(
    input_features: Sequence[str],
    categorical_features: Sequence[str],
    encoder: OneHotEncoder | None,
) -> list[str]:
    """Return the originating input feature for each encoded column, in encoded order."""
    widths: dict[str, int] = {}
    if encoder is not None:
        for col, categories in zip(categorical_features, encoder.categories_, strict=True):
            widths[col] = len(categories) - 1  # drop="first"
    owners: list[str] = []
    for col in input_features:
        owners.extend([col] * widths.get(col, 1))
    return owners


def map_to_constrained_simplex(
    raw_params: np.ndarray,
    min_weight: float = 0.0,
    power: float = 2.0,
) -> np.ndarray:
    """Map non-negative parameters onto {w : w_i >= min_weight, sum(w) == 1}.

    Raising raw parameters to ``power > 1`` increases sampling density near
    simplex faces and edges during global search while still allowing exact
    boundary values (``w_i == min_weight`` when ``raw_params[i] == 0``).
    """
    params = np.asarray(raw_params, dtype=float)
    n_features = params.size
    if n_features == 0:
        raise ValueError("raw_params must not be empty.")
    if min_weight < 0.0 or min_weight > (1.0 / n_features) + _ZERO_TOL:
        raise ValueError(
            f"min_weight must be in [0, {1.0 / n_features:.6f}] for {n_features} features; "
            f"got {min_weight}."
        )

    clamped_min = min(min_weight, 1.0 / n_features)
    remaining = max(0.0, 1.0 - n_features * clamped_min)
    if remaining <= _ZERO_TOL:
        return np.full(n_features, 1.0 / n_features, dtype=float)

    powered = np.maximum(params, 0.0) ** power
    total = float(np.sum(powered))
    if total <= _ZERO_TOL:
        proportions = np.full(n_features, 1.0 / n_features, dtype=float)
    else:
        proportions = powered / total

    weights = clamped_min + remaining * proportions
    # Enforce exact unit sum without violating min_weight.
    return weights / float(np.sum(weights))


def ks_normal_statistic(
    values: np.ndarray,
    ecdf_hi: np.ndarray | None = None,
    ecdf_lo: np.ndarray | None = None,
) -> float:
    """Compute the one-sample KS statistic against N(mean(values), std(values)^2).

    Bit-for-bit equivalent to ``kstest(values, norm.cdf, args=(mean, std)).statistic``
    while avoiding per-call decorator overhead inside optimization loops.
    Returns 1.0 for empty or zero-variance inputs.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return 1.0

    std = float(np.std(arr))
    if not np.isfinite(std) or std <= _ZERO_TOL:
        return 1.0

    mean = float(np.mean(arr))
    z = np.sort((arr - mean) / std)
    cdf = ndtr(z)

    if ecdf_hi is None or ecdf_lo is None:
        ecdf_hi = np.arange(1, n + 1, dtype=float) / n
        ecdf_lo = np.arange(0, n, dtype=float) / n

    return float(max(np.max(ecdf_hi - cdf), np.max(cdf - ecdf_lo)))


def evaluate_student(
    result: OptimizationResult,
    student_scores: Mapping[str, Any] | Sequence[Any],
) -> StudentEvaluation:
    """Score a single student using the fitted encoder, scaler, and optimal weights.

    Accepts either a mapping keyed by input feature name (e.g.
    ``{"test_preparation_course": 1, "math_score": 85, ...}``) or a sequence of
    values ordered to match ``result.input_features``.
    """
    input_features = result.input_features
    cat_set = set(result.categorical_features)

    if isinstance(student_scores, Mapping):
        missing = [col for col in input_features if col not in student_scores]
        if missing:
            raise ValueError(f"Missing required student feature(s): {missing}")
        unexpected = [col for col in student_scores if col not in input_features]
        if unexpected:
            raise ValueError(
                f"Unexpected student feature column(s): {unexpected}. "
                f"Expected features: {input_features}"
            )
        raw_values = {col: student_scores[col] for col in input_features}
    elif isinstance(student_scores, Sequence) and not isinstance(student_scores, (str, bytes)):
        if len(student_scores) != len(input_features):
            raise ValueError(
                f"Expected {len(input_features)} student values matching {input_features}; "
                f"got {len(student_scores)}."
            )
        raw_values = {
            col: val for col, val in zip(input_features, student_scores, strict=True)
        }
    else:
        raise TypeError(
            "student_scores must be a mapping of feature names to values "
            "or a sequence of feature values."
        )

    cleaned_row: dict[str, float | str] = {}
    for col in input_features:
        val = raw_values[col]
        if col in cat_set:
            norm_cat = normalize_categorical_value(val)
            if norm_cat is None:
                raise ValueError(
                    f"Missing or invalid categorical value for {col!r}: {val!r}"
                )
            cleaned_row[col] = norm_cat
        else:
            try:
                num_val = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value for {col!r}: {val!r}"
                ) from exc
            if not np.isfinite(num_val):
                raise ValueError(
                    f"Student score(s) must be finite numbers; got invalid value for {col!r}"
                )
            cleaned_row[col] = num_val

    if result.categorical_features and result.categorical_encoder is not None:
        for col, allowed in zip(
            result.categorical_features,
            result.categorical_encoder.categories_,
            strict=True,
        ):
            allowed_list = list(allowed)
            allowed_set = set(allowed_list)
            current = str(cleaned_row[col])
            if current not in allowed_set:
                # Allow friendly boolean aliases (0/1, true/false) for boolean categories
                # and unique case-insensitive matches for string categories.
                if allowed_set == {"False", "True"}:
                    lowered = current.lower()
                    if lowered in {"true", "1"}:
                        cleaned_row[col] = "True"
                        continue
                    if lowered in {"false", "0"}:
                        cleaned_row[col] = "False"
                        continue

                ci_matches = [c for c in allowed_list if c.lower() == current.lower()]
                if len(ci_matches) == 1:
                    cleaned_row[col] = ci_matches[0]
                    continue

                raise ValueError(
                    f"Unknown category {current!r} for {col!r}. "
                    f"Expected one of: {allowed_list}"
                )

    student_df = pd.DataFrame([cleaned_row], columns=input_features)
    encoded_student_df = _encode_features(
        student_df,
        input_features=input_features,
        categorical_features=result.categorical_features,
        encoder=result.categorical_encoder,
    )
    scaled_student = result.scaler.transform(encoded_student_df)[0] * result.feature_signs
    optimized_score = float(np.dot(scaled_student, result.standardized_weights))

    population = result.optimized_scores
    mu = float(np.mean(population))
    sigma = float(np.std(population))
    if sigma > _ZERO_TOL:
        z_score = (optimized_score - mu) / sigma
        normal_percentile = float(norm.cdf(optimized_score, loc=mu, scale=sigma) * 100.0)
    else:
        z_score = 0.0
        normal_percentile = 50.0

    empirical_percentile = float(np.mean(population <= optimized_score) * 100.0)

    return StudentEvaluation(
        student_scores=cleaned_row,
        optimized_score=optimized_score,
        z_score=z_score,
        empirical_percentile=empirical_percentile,
        normal_percentile=normal_percentile,
    )


class OptimalWeightFinder:
    """Find feature weights whose weighted sum best approximates a normal distribution."""

    def __init__(
        self,
        drop_columns: Sequence[str] = DEFAULT_DROP_COLUMNS,
        categorical_columns: Sequence[str] = (),
        negative_features: Sequence[str] = DEFAULT_NEGATIVE_FEATURES,
        neutral_features: Sequence[str] = DEFAULT_NEUTRAL_FEATURES,
        auto_encode_categorical: bool = True,
        min_weight: float = 0.05,
        seed: int = 42,
        de_popsize: int = 12,
        de_tol: float = 1e-2,
        de_atol: float = 1e-4,
    ) -> None:
        if min_weight < 0.0:
            raise ValueError(f"min_weight must be non-negative; got {min_weight}.")
        self.categorical_columns = tuple(dict.fromkeys(categorical_columns))
        # Negative features absent from the input (or dropped) are ignored, mirroring drop_columns.
        self.negative_features = tuple(dict.fromkeys(negative_features))
        self.neutral_features = tuple(dict.fromkeys(neutral_features))
        self.auto_encode_categorical = bool(auto_encode_categorical)
        cat_set = set(self.categorical_columns)
        # Explicitly requested categorical columns take precedence over default drop_columns.
        self.drop_columns = tuple(col for col in drop_columns if col not in cat_set)
        self.min_weight = float(min_weight)
        self.seed = seed
        self.de_popsize = de_popsize
        self.de_tol = de_tol
        self.de_atol = de_atol

    def preprocess(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, StandardScaler, OneHotEncoder | None]:
        """Drop excluded columns, sanitize numeric/categorical columns, drop NAs, encode & scale."""
        missing_cats = [col for col in self.categorical_columns if col not in df.columns]
        if missing_cats:
            raise ValueError(
                f"Categorical column(s) not found in input data: {missing_cats}"
            )

        cols_to_drop = [col for col in self.drop_columns if col in df.columns]
        working = df.drop(columns=cols_to_drop).copy()

        input_features = working.columns.tolist()
        if not input_features:
            raise ValueError("No feature columns remain after dropping excluded columns.")

        cat_set = set(self.categorical_columns)
        if self.auto_encode_categorical:
            for col in input_features:
                if col not in cat_set and is_auto_categorical_series(working[col]):
                    cat_set.add(col)

        categorical_features = [col for col in input_features if col in cat_set]

        # Clean and coerce all feature columns BEFORE dropna so malformed values
        # coerced to NA/NaN are dropped cleanly prior to encoding and scaling.
        for col in input_features:
            if col in cat_set:
                working[col] = clean_categorical_series(working[col])
            else:
                working[col] = clean_numeric_series(working[col])

        cleaned = working.dropna(subset=input_features).copy()
        if cleaned.empty:
            raise ValueError("No valid rows remain after dropping missing values.")

        encoder: OneHotEncoder | None = None
        if categorical_features:
            low_card_cols = [
                col for col in categorical_features if cleaned[col].nunique() < 2
            ]
            if low_card_cols:
                raise ValueError(
                    "Categorical feature(s) must have at least 2 unique values after "
                    f"dropping missing rows: {low_card_cols}"
                )
            encoder = OneHotEncoder(drop="first", sparse_output=False, dtype=float)
            encoder.fit(cleaned[categorical_features].astype(str))

        encoded_df = _encode_features(
            cleaned,
            input_features=input_features,
            categorical_features=categorical_features,
            encoder=encoder,
        )

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(encoded_df)

        encoded_features = encoded_df.columns.tolist()
        zero_var_cols = [
            col
            for col, var in zip(encoded_features, scaler.var_, strict=True)
            if var <= _ZERO_TOL
        ]
        if zero_var_cols:
            raise ValueError(
                f"Cannot optimize with constant (zero-variance) feature(s): {zero_var_cols}"
            )

        return cleaned, encoded_df, scaled_data, scaler, encoder

    def fit(self, df: pd.DataFrame) -> OptimizationResult:
        """Preprocess ``df`` and optimize feature weights via constrained global search."""
        n_rows_input = len(df)
        cleaned, encoded_df, scaled_data, scaler, encoder = self.preprocess(df)
        input_features = cleaned.columns.tolist()
        categorical_features = (
            list(encoder.feature_names_in_) if encoder is not None else []
        )
        cat_set = set(categorical_features)
        numeric_features = [col for col in input_features if col not in cat_set]
        features = encoded_df.columns.tolist()
        n_rows_used, n_features = scaled_data.shape

        # Flip standardized columns of "higher is worse" features so that, under the
        # non-negative weight constraint, a higher raw value always lowers the score.
        # Neutral features stay in the data (validated, encoded, required for scoring)
        # but have their weight fixed at 0, so they never affect the optimized score.
        neutral_set = set(self.neutral_features)
        neutral_features = [col for col in input_features if col in neutral_set]
        negative_set = set(self.negative_features) - neutral_set
        negative_features = [col for col in input_features if col in negative_set]
        owners = _encoded_column_owners(input_features, categorical_features, encoder)
        feature_signs = np.array(
            [-1.0 if owner in negative_set else 1.0 for owner in owners], dtype=float
        )
        active_mask = np.array([owner not in neutral_set for owner in owners], dtype=bool)
        scaled_data = scaled_data * feature_signs
        active_data = scaled_data[:, active_mask]
        n_active = int(active_mask.sum())
        if n_active == 0:
            raise ValueError(
                "No weighted features remain: every feature is marked neutral."
            )

        max_min_weight = 1.0 / n_active
        if self.min_weight > max_min_weight + _ZERO_TOL:
            raise ValueError(
                f"min_weight={self.min_weight} is infeasible for {n_active} weighted features "
                f"(maximum allowed is {max_min_weight:.6f})."
            )

        ecdf_hi = np.arange(1, n_rows_used + 1, dtype=float) / n_rows_used
        ecdf_lo = np.arange(0, n_rows_used, dtype=float) / n_rows_used

        equal_active = np.full(n_active, 1.0 / n_active, dtype=float)
        initial_ks = ks_normal_statistic(active_data @ equal_active, ecdf_hi, ecdf_lo)

        if n_active == 1 or np.isclose(self.min_weight, max_min_weight, atol=_ZERO_TOL):
            best_active = equal_active
            success = True
            message = "Trivial feasible set (weights uniquely determined by min_weight)."
        else:
            def objective(raw_params: np.ndarray) -> float:
                weights = map_to_constrained_simplex(raw_params, self.min_weight)
                return ks_normal_statistic(active_data @ weights, ecdf_hi, ecdf_lo)

            de_res = differential_evolution(
                objective,
                bounds=[(0.0, 1.0)] * n_active,
                seed=self.seed,
                tol=self.de_tol,
                atol=self.de_atol,
                popsize=self.de_popsize,
                polish=False,
            )

            best_u = np.clip(de_res.x, 0.0, None)
            best_ks = float(de_res.fun)

            # Local derivative-free polish on the non-smooth KS objective.
            nm_res = minimize(
                lambda u: objective(np.clip(u, 0.0, None)),
                best_u,
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-5},
            )
            if float(nm_res.fun) < best_ks:
                best_u = np.clip(nm_res.x, 0.0, None)
                best_ks = float(nm_res.fun)

            candidate_weights = map_to_constrained_simplex(best_u, self.min_weight)
            if best_ks <= initial_ks:
                best_active = candidate_weights
            else:
                best_active = equal_active

            success = bool(de_res.success)
            message = str(de_res.message)

        best_weights = np.zeros(n_features, dtype=float)
        best_weights[active_mask] = best_active

        optimized_scores = scaled_data @ best_weights
        mean_score = float(np.mean(optimized_scores))
        std_score = float(np.std(optimized_scores))
        # Cross-verify final KS statistic using SciPy's kstest with norm.cdf
        # (avoiding the string 'norm' which maps to standard-normal ndtr in SciPy 1.18).
        ks_res = kstest(optimized_scores, norm.cdf, args=(mean_score, std_score))
        optimal_ks = float(ks_res.statistic)

        # Equivalent signed weights for the unscaled (encoded) feature columns:
        # sum_i s_i * w_i * (X_i - mu_i) / sigma_i is a positive affine transform of
        # sum_i (s_i * w_i / sigma_i) * X_i, so it yields the exact same KS statistic.
        unnormalized_raw = feature_signs * best_weights / scaler.scale_
        raw_weights = unnormalized_raw / float(np.sum(np.abs(unnormalized_raw)))

        percentiles = (
            np.searchsorted(np.sort(optimized_scores), optimized_scores, side="right")
            / n_rows_used
            * 100.0
        )

        # Save numeric/encoded feature values so categorical columns are numeric in the output CSV.
        df_with_scores = encoded_df.copy()
        df_with_scores["optimized_scores"] = optimized_scores
        df_with_scores["percentile"] = percentiles

        return OptimizationResult(
            features=features,
            input_features=input_features,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            negative_features=negative_features,
            neutral_features=neutral_features,
            feature_signs=feature_signs,
            standardized_weights=best_weights,
            raw_weights=raw_weights,
            scaler=scaler,
            categorical_encoder=encoder,
            initial_ks_statistic=initial_ks,
            optimal_ks_statistic=optimal_ks,
            skewness=float(skew(optimized_scores)),
            excess_kurtosis=float(kurtosis(optimized_scores)),
            n_rows_input=n_rows_input,
            n_rows_used=n_rows_used,
            success=success,
            message=message,
            df_with_scores=df_with_scores,
            optimized_scores=optimized_scores,
        )

    def fit_csv(self, input_csv: str | Path) -> OptimizationResult:
        """Load a CSV file and optimize feature weights."""
        df = pd.read_csv(Path(input_csv))
        return self.fit(df)

    @staticmethod
    def score_student(
        result: OptimizationResult,
        student_scores: Mapping[str, Any] | Sequence[Any],
    ) -> StudentEvaluation:
        """Compute ``optimized_score`` and distribution standing for a single student."""
        return evaluate_student(result, student_scores)

    @staticmethod
    def save_csv(result: OptimizationResult, output_csv: str | Path) -> Path:
        """Save the cleaned dataset with ``optimized_scores`` and ``percentile`` to CSV."""
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.df_with_scores.to_csv(out_path, index=False)
        return out_path

    @staticmethod
    def create_distribution_figure(
        result: OptimizationResult,
        student: StudentEvaluation | None = None,
    ) -> tuple[Figure, Axes]:
        """Build the matplotlib Figure/Axes showing histogram, normal PDF fit, and optional student."""
        scores = result.optimized_scores
        mu = float(np.mean(scores))
        if abs(mu) < _ZERO_TOL:
            mu = 0.0
        sigma = float(np.std(scores))

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(
            scores,
            bins=30,
            density=True,
            alpha=0.6,
            color="g",
            label="Optimized scores",
        )
        xmin, xmax = ax.get_xlim()
        if student is not None:
            pad = max(0.3 * sigma, 0.25)
            xmin = min(xmin, student.optimized_score - pad)
            xmax = max(xmax, student.optimized_score + pad)
            ax.set_xlim(xmin, xmax)

        x = np.linspace(xmin, xmax, 200)
        ax.plot(x, norm.pdf(x, mu, sigma), "k", linewidth=2, label="Normal PDF fit")

        legend_loc = "best"
        if student is not None:
            s_score = student.optimized_score
            s_pdf = float(norm.pdf(s_score, mu, sigma))
            ax.axvline(
                s_score,
                color="#d62728",
                linestyle="--",
                linewidth=2.2,
                label=f"Student (score={s_score:.2f}, {student.empirical_percentile:.1f}th pct)",
            )
            ax.scatter([s_score], [s_pdf], color="#d62728", s=60, zorder=5)

            _, ymax = ax.get_ylim()
            ax.set_ylim(0.0, ymax * 1.12)
            _, ymax = ax.get_ylim()

            # Keep callout on the student's side (short arrow, never crossing the peak)
            # and place the legend in the opposite upper corner.
            if s_score >= mu:
                text_x = xmax - 0.03 * (xmax - xmin)
                ha = "right"
                legend_loc = "upper left"
                rad = -0.15
            else:
                text_x = xmin + 0.03 * (xmax - xmin)
                ha = "left"
                legend_loc = "upper right"
                rad = 0.15

            annotation_text = (
                f"Student\n"
                f"optimized_score = {s_score:.3f}\n"
                f"z = {student.z_score:+.2f}σ\n"
                f"percentile = {student.empirical_percentile:.1f}%"
            )
            ax.annotate(
                annotation_text,
                xy=(s_score, s_pdf),
                xytext=(text_x, ymax * 0.94),
                ha=ha,
                va="top",
                multialignment="left",
                fontsize=9,
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.4",
                    "facecolor": "#fff5f5",
                    "edgecolor": "#d62728",
                    "alpha": 0.98,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#d62728",
                    "linewidth": 1.5,
                    "connectionstyle": f"arc3,rad={rad}",
                },
            )

        ax.set_xlabel("Optimized Score (standardized weighted sum)")
        ax.set_ylabel("Density")
        ax.set_title(
            f"Normal Fit: mu = {mu:.2f}, std = {sigma:.2f}, "
            f"KS = {result.optimal_ks_statistic:.4f}"
        )
        ax.legend(loc=legend_loc)
        fig.tight_layout()
        return fig, ax

    @staticmethod
    def plot_distribution(
        result: OptimizationResult,
        output_chart: str | Path,
        student: StudentEvaluation | None = None,
    ) -> Path:
        """Plot the empirical histogram, fitted normal PDF, and optional student marker to disk."""
        out_path = Path(output_chart)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fig, _ax = OptimalWeightFinder.create_distribution_figure(result, student=student)
        try:
            fig.savefig(out_path, dpi=150)
        finally:
            plt.close(fig)

        return out_path


# Backwards-compatible alias for the original class name.
FindOptimalWeightsForStdDevChart = OptimalWeightFinder
