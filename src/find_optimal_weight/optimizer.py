from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import differential_evolution, minimize
from scipy.special import ndtr, ndtri
from scipy.stats import kstest, kurtosis, norm, skew
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

_ZERO_TOL = 1e-12
_ESCAPED_WS_RE = re.compile(r"\\[trn]")
_INT_LIKE_FLOAT_RE = re.compile(r"^[-+]?\d+\.0+$")

WeightStrategy = Literal["pca", "equal", "custom", "ks"]
NormalizerKind = Literal["quantile", "yeo-johnson", "none"]

VALID_WEIGHT_STRATEGIES: tuple[WeightStrategy, ...] = ("pca", "equal", "custom", "ks")
VALID_NORMALIZERS: tuple[NormalizerKind, ...] = ("quantile", "yeo-johnson", "none")

DEFAULT_DROP_COLUMNS: tuple[str, ...] = (
    "id",
    "first_name",
    "last_name",
    "email",
    "career_aspiration",
)

# Input features where a higher value should LOWER the composite score. Their
# standardized columns are sign-flipped before weighting so that the non-negative
# weight constraint applies to the flipped ("lower is better") value.
DEFAULT_NEGATIVE_FEATURES: tuple[str, ...] = ("absence_days",)

# Input features kept in the data (validated, encoded, required as keys when scoring a
# student) but with weight fixed at 0, so they never influence the score.
DEFAULT_NEUTRAL_FEATURES: tuple[str, ...] = ("gender",)


@dataclass(frozen=True)
class ScoreNormalizer:
    """Strictly monotonic 1D normalizer mapping Stage 1 composite scores onto N(0, 1)."""

    kind: NormalizerKind = "none"
    # Fitted attributes for kind == "quantile" (Blom normal scores + monotone PCHIP + linear tails)
    knots_x: np.ndarray | None = None
    knots_y: np.ndarray | None = None
    interpolator: PchipInterpolator | None = None
    slope_low: float = 1.0
    slope_high: float = 1.0
    post_mean: float = 0.0
    post_std: float = 1.0
    # Fitted attributes for kind == "yeo-johnson"
    power_transformer: PowerTransformer | None = None
    yj_shift: float = 0.0
    yj_scale: float = 1.0

    @classmethod
    def fit(cls, scores: np.ndarray, kind: NormalizerKind = "quantile") -> ScoreNormalizer:
        """Fit a monotonic normalizer ``g(s)`` on 1D training composite scores."""
        if kind not in VALID_NORMALIZERS:
            raise ValueError(
                f"Invalid normalizer {kind!r}. Expected one of: {list(VALID_NORMALIZERS)}"
            )

        arr = np.asarray(scores, dtype=float).ravel()
        if arr.size == 0:
            raise ValueError("Cannot fit ScoreNormalizer on empty scores.")

        if kind == "none":
            return cls(kind="none")

        std = float(np.std(arr))
        if not np.isfinite(std) or std <= _ZERO_TOL:
            return cls(kind="none")

        if kind == "yeo-johnson":
            # Because Stage 1 linear_scores are zero-mean with std ~ 1, shifting skewed
            # distributions to align their support boundary with 0 (and scaling so +1 in
            # Yeo-Johnson does not wash out near-boundary curvature) significantly improves
            # Gaussian fit while remaining C^1-smooth and strictly monotonic on (-inf, +inf).
            candidates: list[tuple[float, float]] = [(0.0, 1.0)]
            sk = float(skew(arr))
            if sk > 0.1:
                candidates.append((float(np.min(arr)), max(0.1 * std, _ZERO_TOL)))
            elif sk < -0.1:
                candidates.append((float(np.max(arr)), max(0.1 * std, _ZERO_TOL)))

            best_norm: ScoreNormalizer | None = None
            best_ks = float("inf")
            for shift_val, scale_val in candidates:
                pt = PowerTransformer(method="yeo-johnson", standardize=True)
                u = (arr - shift_val) / scale_val
                transformed = pt.fit_transform(u.reshape(-1, 1)).ravel()
                cand_ks = ks_normal_statistic(transformed)
                if cand_ks < best_ks:
                    best_ks = cand_ks
                    best_norm = cls(
                        kind="yeo-johnson",
                        power_transformer=pt,
                        yj_shift=shift_val,
                        yj_scale=scale_val,
                    )
            assert best_norm is not None
            return best_norm

        # kind == "quantile": Blom normal scores + Fritsch-Carlson monotone PCHIP + linear tails
        n = arr.size
        order = np.argsort(arr, kind="mergesort")
        s_sorted = arr[order]
        blom_probs = (np.arange(1, n + 1, dtype=float) - 0.375) / (n + 0.25)
        blom_z = ndtri(blom_probs)

        uniq_s, inv, counts = np.unique(s_sorted, return_inverse=True, return_counts=True)
        if uniq_s.size < 2:
            return cls(kind="none")

        uniq_z = np.bincount(inv, weights=blom_z) / counts
        interp = PchipInterpolator(uniq_s, uniq_z, extrapolate=False)

        global_slope = float((uniq_z[-1] - uniq_z[0]) / max(uniq_s[-1] - uniq_s[0], _ZERO_TOL))
        slope_low = global_slope
        slope_high = global_slope
        if uniq_s.size >= 10:
            q_lo1, q_lo2 = np.quantile(s_sorted, [0.01, 0.10])
            if q_lo2 - q_lo1 > _ZERO_TOL:
                cand_lo = (float(interp(q_lo2)) - float(interp(q_lo1))) / float(q_lo2 - q_lo1)
                slope_low = max(cand_lo, 0.1 * global_slope)

            q_hi1, q_hi2 = np.quantile(s_sorted, [0.90, 0.99])
            if q_hi2 - q_hi1 > _ZERO_TOL:
                cand_hi = (float(interp(q_hi2)) - float(interp(q_hi1))) / float(q_hi2 - q_hi1)
                slope_high = max(cand_hi, 0.1 * global_slope)

        proto = cls(
            kind="quantile",
            knots_x=uniq_s,
            knots_y=uniq_z,
            interpolator=interp,
            slope_low=float(slope_low),
            slope_high=float(slope_high),
            post_mean=0.0,
            post_std=1.0,
        )
        raw_train = proto._transform_unstandardized(arr)
        post_mean = float(np.mean(raw_train))
        post_std = float(np.std(raw_train))
        if not np.isfinite(post_std) or post_std <= _ZERO_TOL:
            post_std = 1.0

        return cls(
            kind="quantile",
            knots_x=uniq_s,
            knots_y=uniq_z,
            interpolator=interp,
            slope_low=float(slope_low),
            slope_high=float(slope_high),
            post_mean=post_mean,
            post_std=post_std,
        )

    def _transform_unstandardized(self, values: np.ndarray) -> np.ndarray:
        assert self.interpolator is not None
        assert self.knots_x is not None
        assert self.knots_y is not None

        out = np.asarray(self.interpolator(values), dtype=float)
        lo_mask = values < self.knots_x[0]
        hi_mask = values > self.knots_x[-1]
        if np.any(lo_mask):
            out[lo_mask] = self.knots_y[0] + self.slope_low * (
                values[lo_mask] - self.knots_x[0]
            )
        if np.any(hi_mask):
            out[hi_mask] = self.knots_y[-1] + self.slope_high * (
                values[hi_mask] - self.knots_x[-1]
            )
        return out

    def transform(self, values: np.ndarray | float) -> np.ndarray:
        """Transform 1D composite score(s) monotonically onto the fitted normal scale."""
        arr = np.asarray(values, dtype=float)
        scalar_input = arr.ndim == 0
        flat = arr.ravel()

        if self.kind == "none":
            res = flat.copy()
        elif self.kind == "yeo-johnson":
            assert self.power_transformer is not None
            u = (flat - self.yj_shift) / self.yj_scale
            res = self.power_transformer.transform(u.reshape(-1, 1)).ravel()
        elif self.kind == "quantile":
            raw = self._transform_unstandardized(flat)
            res = (raw - self.post_mean) / self.post_std
        else:
            raise ValueError(f"Unsupported normalizer kind: {self.kind!r}")

        return res.reshape(()) if scalar_input else res.reshape(arr.shape)

    def transform_scalar(self, value: float) -> float:
        """Transform a single scalar composite score."""
        return float(self.transform(np.asarray([value], dtype=float))[0])


@dataclass(frozen=True)
class StudentEvaluation:
    """Evaluation of a single student's scores against the fitted distribution."""

    student_scores: dict[str, float | str | None]
    optimized_score: float
    z_score: float
    empirical_percentile: float
    normal_percentile: float
    linear_score: float = 0.0


@dataclass(frozen=True)
class OptimizationResult:
    """Results of Stage 1 directional feature weighting and Stage 2 normal calibration."""

    features: list[str]
    input_features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    negative_features: list[str]
    # Input features whose encoded columns have weight fixed at 0.
    neutral_features: list[str]
    # +1/-1 per encoded feature; -1 means higher values lower the composite score.
    feature_signs: np.ndarray
    # Weight magnitudes on standardized features (summing to 1; each active input feature's
    # total weight >= min_weight, and neutral features are exactly 0).
    # The effective linear contribution of feature i is feature_signs[i] * standardized_weights[i].
    standardized_weights: np.ndarray
    # Signed equivalent weights for the unscaled (encoded) columns, normalized so
    # sum(abs(raw_weights)) == 1. Reproduces linear_scores up to a positive affine transform.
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
    linear_scores: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    linear_ks_statistic: float = 0.0
    weight_strategy: WeightStrategy = "pca"
    normalizer: NormalizerKind = "quantile"
    ordinal_mappings: dict[str, list[str]] = field(default_factory=dict)
    categorical_fill_values: dict[str, str] = field(default_factory=dict)
    numeric_fill_values: dict[str, float] = field(default_factory=dict)
    score_normalizer: ScoreNormalizer = field(default_factory=ScoreNormalizer)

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


def _match_allowed_category(value: str, allowed_list: Sequence[str]) -> str | None:
    """Match ``value`` against ``allowed_list`` supporting boolean aliases and unique CI match."""
    allowed_set = set(allowed_list)
    if value in allowed_set:
        return value

    if allowed_set == {"False", "True"}:
        lowered = value.lower()
        if lowered in {"true", "1"}:
            return "True"
        if lowered in {"false", "0"}:
            return "False"

    ci_matches = [c for c in allowed_list if c.lower() == value.lower()]
    if len(ci_matches) == 1:
        return ci_matches[0]
    return None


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
    ordinal_mappings: Mapping[str, Sequence[str]] | None = None,
    categorical_fill_values: Mapping[str, str] | None = None,
    numeric_fill_values: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Build the numeric/ordinal/one-hot feature matrix preserving original column order."""
    ord_map = dict(ordinal_mappings or {})
    cat_fills = dict(categorical_fill_values or {})
    num_fills = dict(numeric_fill_values or {})

    onehot_cols = (
        list(encoder.feature_names_in_)
        if encoder is not None
        else [col for col in categorical_features if col not in ord_map]
    )

    cat_blocks: dict[str, pd.DataFrame] = {}
    if onehot_cols and encoder is not None:
        cat_input = cleaned_df[onehot_cols].copy()
        for col in onehot_cols:
            if col in cat_fills:
                cat_input[col] = cat_input[col].fillna(cat_fills[col])
        encoded_values = encoder.transform(cat_input.astype(str))
        encoded_names = list(encoder.get_feature_names_out(onehot_cols))

        offset = 0
        for col, categories in zip(onehot_cols, encoder.categories_, strict=True):
            width = max(len(categories) - 1, 1)
            block_names = encoded_names[offset : offset + width]
            cat_blocks[col] = pd.DataFrame(
                encoded_values[:, offset : offset + width],
                columns=block_names,
                index=cleaned_df.index,
                dtype=float,
            )
            offset += width

    for col, levels in ord_map.items():
        if col in cleaned_df.columns:
            level_to_code = {lvl: float(idx) for idx, lvl in enumerate(levels)}
            series = cleaned_df[col]
            if col in cat_fills:
                series = series.fillna(cat_fills[col])
            mapped = series.map(level_to_code).astype(float)
            cat_blocks[col] = pd.DataFrame({col: mapped}, index=cleaned_df.index, dtype=float)

    ordered_parts: list[pd.DataFrame] = []
    for col in input_features:
        if col in cat_blocks:
            ordered_parts.append(cat_blocks[col])
        else:
            col_series = cleaned_df[col].astype(float)
            if col in num_fills:
                col_series = col_series.fillna(num_fills[col])
            ordered_parts.append(pd.DataFrame({col: col_series}, index=cleaned_df.index, dtype=float))

    return pd.concat(ordered_parts, axis=1)


def _encoded_column_owners(
    input_features: Sequence[str],
    categorical_features: Sequence[str],
    encoder: OneHotEncoder | None,
    ordinal_mappings: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    """Return the originating input feature for each encoded column, in encoded order."""
    ord_map = dict(ordinal_mappings or {})
    widths: dict[str, int] = {col: 1 for col in ord_map}
    if encoder is not None:
        onehot_cols = list(encoder.feature_names_in_)
        for col, categories in zip(onehot_cols, encoder.categories_, strict=True):
            widths[col] = max(len(categories) - 1, 1)
    else:
        for col in categorical_features:
            widths.setdefault(col, 1)

    owners: list[str] = []
    for col in input_features:
        owners.extend([col] * widths.get(col, 1))
    return owners


def _resolve_min_weight_bounds(
    n_features: int,
    min_weight: float | np.ndarray,
) -> np.ndarray:
    """Validate and broadcast scalar or per-column lower bounds onto ``n_features``."""
    if n_features == 0:
        raise ValueError("n_features must be positive.")

    arr = np.asarray(min_weight, dtype=float)
    if arr.ndim == 0:
        scalar = float(arr)
        if scalar < 0.0 or scalar > (1.0 / n_features) + _ZERO_TOL:
            raise ValueError(
                f"min_weight must be in [0, {1.0 / n_features:.6f}] for {n_features} features; "
                f"got {scalar}."
            )
        clamped = min(scalar, 1.0 / n_features)
        return np.full(n_features, clamped, dtype=float)

    bounds = arr.ravel().astype(float)
    if bounds.size != n_features:
        raise ValueError(
            f"min_weight array length ({bounds.size}) must match n_features ({n_features})."
        )
    if np.any(bounds < -_ZERO_TOL):
        raise ValueError("min_weight bounds must be non-negative.")
    bounds = np.maximum(bounds, 0.0)
    total_min = float(np.sum(bounds))
    if total_min > 1.0 + _ZERO_TOL:
        raise ValueError(
            f"Sum of min_weight bounds ({total_min:.6f}) exceeds 1.0 and is infeasible."
        )
    if total_min > 1.0:
        bounds = bounds / total_min
    return bounds


def project_to_constrained_simplex(
    values: np.ndarray,
    min_weight: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Euclidean projection of ``values`` onto ``{w : w_i >= min_weight_i, sum(w) == 1}``."""
    v = np.asarray(values, dtype=float).ravel()
    bounds = _resolve_min_weight_bounds(v.size, min_weight)
    remaining = 1.0 - float(np.sum(bounds))
    if remaining <= _ZERO_TOL:
        return bounds / float(np.sum(bounds))

    shifted = v - bounds
    sorted_u = np.sort(shifted)[::-1]
    cssv = np.cumsum(sorted_u) - remaining
    indices = np.arange(1, v.size + 1, dtype=float)
    valid = sorted_u - cssv / indices > 0.0
    if not np.any(valid):
        return bounds + np.full(v.size, remaining / v.size, dtype=float)

    rho = int(indices[valid][-1])
    theta = float(cssv[rho - 1]) / rho
    weights = bounds + np.maximum(shifted - theta, 0.0)
    return weights / float(np.sum(weights))


def map_to_constrained_simplex(
    raw_params: np.ndarray,
    min_weight: float | np.ndarray = 0.0,
    power: float = 2.0,
) -> np.ndarray:
    """Map non-negative parameters onto ``{w : w_i >= min_weight_i, sum(w) == 1}``.

    Raising raw parameters to ``power > 1`` increases sampling density near
    simplex faces and edges during global search while still allowing exact
    boundary values (``w_i == min_weight_i`` when ``raw_params[i] == 0``).
    """
    params = np.asarray(raw_params, dtype=float).ravel()
    n_features = params.size
    if n_features == 0:
        raise ValueError("raw_params must not be empty.")

    bounds = _resolve_min_weight_bounds(n_features, min_weight)
    remaining = max(0.0, 1.0 - float(np.sum(bounds)))
    if remaining <= _ZERO_TOL:
        return bounds / float(np.sum(bounds))

    powered = np.maximum(params, 0.0) ** power
    total = float(np.sum(powered))
    if total <= _ZERO_TOL:
        proportions = np.full(n_features, 1.0 / n_features, dtype=float)
    else:
        proportions = powered / total

    weights = bounds + remaining * proportions
    return weights / float(np.sum(weights))


def _matrix_free_ledoit_wolf_shrinkage(active_data: np.ndarray) -> float:
    """Compute exact Ledoit-Wolf shrinkage intensity toward I_k for centered unit-var X.

    Runs in O(min(n^2 * k, k^2 * n)) without materializing a k x k matrix when k > n.
    """
    n, k = active_data.shape
    if k <= 1 or n <= 1:
        return 1.0

    if k <= n:
        gram = active_data.T @ active_data
    else:
        gram = active_data @ active_data.T

    norm_s2 = float(np.sum(gram * gram)) / float(n * n)
    delta2 = (norm_s2 - float(k)) / float(k)
    if delta2 <= 1e-15:
        return 1.0

    row_sq_norms = np.sum(active_data * active_data, axis=1)
    beta2 = (float(np.sum(row_sq_norms * row_sq_norms)) / float(n * n) - norm_s2 / float(n)) / float(k)
    return float(np.clip(beta2 / delta2, 0.0, 1.0))


def _fit_constrained_pca_weights(
    active_data: np.ndarray,
    min_bounds: np.ndarray,
    equal_weights: np.ndarray,
    gamma: float = 0.5,
    max_iter: int = 500,
    tol: float = 1e-11,
) -> tuple[np.ndarray, float]:
    """Learn directional weights via regularized Constrained 1st Principal Component.

    Maximizes the shrunk Rayleigh quotient ``w^T R_shrunk w / (w^T w) - gamma * ||w - w_eq||^2``
    over ``{w >= min_bounds, sum(w) == 1}`` using matrix-free projected gradient ascent.
    """
    n, k = active_data.shape
    if k == 1:
        return np.ones(1, dtype=float), 1.0

    remaining = 1.0 - float(np.sum(min_bounds))
    if remaining <= _ZERO_TOL:
        fixed = min_bounds / float(np.sum(min_bounds))
        return fixed, 1.0

    alpha = _matrix_free_ledoit_wolf_shrinkage(active_data)
    if 1.0 - alpha <= 1e-12:
        proj_eq = project_to_constrained_simplex(equal_weights, min_bounds)
        return proj_eq, 1.0

    def evaluate(w: np.ndarray) -> tuple[float, float, np.ndarray]:
        xw = active_data @ w
        rw_hat = (active_data.T @ xw) / float(n)
        ww = float(np.dot(w, w))
        q_hat = float(np.dot(w, rw_hat)) / ww
        q_shrunk = (1.0 - alpha) * q_hat + alpha
        diff = w - equal_weights
        obj_val = q_shrunk - gamma * float(np.dot(diff, diff))
        grad = (2.0 * (1.0 - alpha) / ww) * (rw_hat - q_hat * w) - 2.0 * gamma * diff
        return obj_val, q_shrunk, grad

    # Matrix-free top singular direction initialization (handles both k <= n and k >> n)
    if k <= n:
        _, eigvecs = np.linalg.eigh((active_data.T @ active_data) / float(n))
        v_top = eigvecs[:, -1]
    else:
        _, eigvecs_u = np.linalg.eigh((active_data @ active_data.T) / float(n))
        v_top = active_data.T @ eigvecs_u[:, -1]

    candidates = [project_to_constrained_simplex(equal_weights, min_bounds)]
    for sign in (1.0, -1.0):
        pos = np.maximum(sign * v_top, 1e-8)
        candidates.append(project_to_constrained_simplex(pos / float(np.sum(pos)), min_bounds))

    best_w = candidates[0]
    best_obj, best_q, best_grad = evaluate(best_w)
    for cand in candidates[1:]:
        c_obj, c_q, c_grad = evaluate(cand)
        if c_obj > best_obj:
            best_w, best_obj, best_q, best_grad = cand, c_obj, c_q, c_grad

    w = best_w
    obj_val, q_shrunk, grad = best_obj, best_q, best_grad
    for _ in range(max_iter):
        step = 0.5
        improved = False
        w_next = w
        obj_next, q_next, grad_next = obj_val, q_shrunk, grad

        for _ in range(30):
            trial = project_to_constrained_simplex(w + step * grad, min_bounds)
            delta = trial - w
            if float(np.linalg.norm(delta)) <= tol:
                break
            t_obj, t_q, t_grad = evaluate(trial)
            if t_obj >= obj_val + 1e-4 * float(np.dot(grad, delta)):
                w_next, obj_next, q_next, grad_next = trial, t_obj, t_q, t_grad
                improved = True
                break
            step *= 0.5

        if not improved or float(np.linalg.norm(w_next - w)) <= tol:
            w, obj_val, q_shrunk, grad = w_next, obj_next, q_next, grad_next
            break
        w, obj_val, q_shrunk, grad = w_next, obj_next, q_next, grad_next

    return w / float(np.sum(w)), q_shrunk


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
    """Score a single student using the fitted encoder, scaler, weights, and normalizer.

    Accepts either a mapping keyed by input feature name (e.g.
    ``{"test_preparation_course": 1, "math_score": 85, ...}``) or a sequence of
    values ordered to match ``result.input_features``.
    """
    input_features = result.input_features
    cat_set = set(result.categorical_features)
    neutral_set = set(result.neutral_features)
    ord_map = result.ordinal_mappings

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

    cleaned_row: dict[str, float | str | None] = {}
    encode_row: dict[str, float | str] = {}

    allowed_by_col: dict[str, list[str]] = {
        col: list(levels) for col, levels in ord_map.items()
    }
    if result.categorical_encoder is not None:
        for col, allowed in zip(
            result.categorical_encoder.feature_names_in_,
            result.categorical_encoder.categories_,
            strict=True,
        ):
            allowed_by_col[str(col)] = [str(c) for c in allowed]

    for col in input_features:
        val = raw_values[col]
        is_neutral = col in neutral_set

        if col in cat_set:
            norm_cat = normalize_categorical_value(val)
            if norm_cat is None:
                if is_neutral and col in result.categorical_fill_values:
                    cleaned_row[col] = None
                    encode_row[col] = result.categorical_fill_values[col]
                    continue
                raise ValueError(
                    f"Missing or invalid categorical value for {col!r}: {val!r}"
                )

            allowed_list = allowed_by_col.get(col, [])
            matched = _match_allowed_category(norm_cat, allowed_list) if allowed_list else norm_cat
            if matched is None:
                raise ValueError(
                    f"Unknown category {norm_cat!r} for {col!r}. "
                    f"Expected one of: {allowed_list}"
                )
            cleaned_row[col] = matched
            encode_row[col] = matched
        else:
            if is_neutral and (val is None or (isinstance(val, float) and np.isnan(val))):
                cleaned_row[col] = None
                encode_row[col] = result.numeric_fill_values.get(col, 0.0)
                continue
            try:
                num_val = float(val)
            except (TypeError, ValueError) as exc:
                if is_neutral and normalize_categorical_value(val) is None:
                    cleaned_row[col] = None
                    encode_row[col] = result.numeric_fill_values.get(col, 0.0)
                    continue
                raise ValueError(
                    f"Invalid numeric value for {col!r}: {val!r}"
                ) from exc
            if not np.isfinite(num_val):
                if is_neutral and np.isnan(num_val):
                    cleaned_row[col] = None
                    encode_row[col] = result.numeric_fill_values.get(col, 0.0)
                    continue
                raise ValueError(
                    f"Student score(s) must be finite numbers; got invalid value for {col!r}"
                )
            cleaned_row[col] = num_val
            encode_row[col] = num_val

    student_df = pd.DataFrame([encode_row], columns=input_features)
    encoded_student_df = _encode_features(
        student_df,
        input_features=input_features,
        categorical_features=result.categorical_features,
        encoder=result.categorical_encoder,
        ordinal_mappings=result.ordinal_mappings,
        categorical_fill_values=result.categorical_fill_values,
        numeric_fill_values=result.numeric_fill_values,
    )
    scaled_student = result.scaler.transform(encoded_student_df)[0] * result.feature_signs
    linear_score = float(np.dot(scaled_student, result.standardized_weights))
    optimized_score = result.score_normalizer.transform_scalar(linear_score)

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
        linear_score=linear_score,
    )


class OptimalWeightFinder:
    """Two-stage directional composite scorer and normal distribution calibrator.

    Stage 1 combines standardized directional features into a meaningful composite score
    (default ``weight_strategy="pca"``: regularized Constrained 1st Principal Component;
    also supports ``"equal"``, ``"custom"``, and legacy ``"ks"``).
    Stage 2 monotonically maps the 1D composite score onto ``N(0, 1)`` while preserving
    100% of entry rankings (default ``normalizer="quantile"``; also supports
    ``"yeo-johnson"`` and ``"none"``).
    """

    def __init__(
        self,
        drop_columns: Sequence[str] = DEFAULT_DROP_COLUMNS,
        categorical_columns: Sequence[str] = (),
        ordinal_categories: Mapping[str, Sequence[str]] | None = None,
        negative_features: Sequence[str] = DEFAULT_NEGATIVE_FEATURES,
        neutral_features: Sequence[str] = DEFAULT_NEUTRAL_FEATURES,
        auto_encode_categorical: bool = True,
        min_weight: float = 0.05,
        weight_strategy: WeightStrategy = "pca",
        normalizer: NormalizerKind = "quantile",
        feature_weights: Mapping[str, float] | None = None,
        pca_diversification: float = 0.5,
        seed: int = 42,
        de_popsize: int = 12,
        de_tol: float = 1e-2,
        de_atol: float = 1e-4,
    ) -> None:
        if min_weight < 0.0:
            raise ValueError(f"min_weight must be non-negative; got {min_weight}.")
        if weight_strategy not in VALID_WEIGHT_STRATEGIES:
            raise ValueError(
                f"weight_strategy must be one of {list(VALID_WEIGHT_STRATEGIES)}; "
                f"got {weight_strategy!r}."
            )
        if normalizer not in VALID_NORMALIZERS:
            raise ValueError(
                f"normalizer must be one of {list(VALID_NORMALIZERS)}; got {normalizer!r}."
            )
        if pca_diversification < 0.0:
            raise ValueError(
                f"pca_diversification must be non-negative; got {pca_diversification}."
            )
        if weight_strategy == "custom" and not feature_weights:
            raise ValueError(
                "feature_weights must be provided when weight_strategy='custom'."
            )

        parsed_ordinals: dict[str, tuple[str, ...]] = {}
        if ordinal_categories is not None:
            for col, levels in ordinal_categories.items():
                norm_levels: list[str] = []
                for lvl in levels:
                    norm_lvl = normalize_categorical_value(lvl)
                    if norm_lvl is None:
                        raise ValueError(
                            f"Ordinal category levels for {col!r} must not be empty/null."
                        )
                    if norm_lvl not in norm_levels:
                        norm_levels.append(norm_lvl)
                if len(norm_levels) < 2:
                    raise ValueError(
                        f"Ordinal feature {col!r} must specify at least 2 distinct levels; "
                        f"got {norm_levels}."
                    )
                parsed_ordinals[col] = tuple(norm_levels)

        self.ordinal_categories = parsed_ordinals
        self.categorical_columns = tuple(
            dict.fromkeys([*categorical_columns, *parsed_ordinals.keys()])
        )
        self.negative_features = tuple(dict.fromkeys(negative_features))
        self.neutral_features = tuple(dict.fromkeys(neutral_features))
        self.auto_encode_categorical = bool(auto_encode_categorical)
        cat_set = set(self.categorical_columns)
        # Explicitly requested categorical/ordinal columns take precedence over default drop_columns.
        self.drop_columns = tuple(col for col in drop_columns if col not in cat_set)
        self.min_weight = float(min_weight)
        self.weight_strategy: WeightStrategy = weight_strategy
        self.normalizer: NormalizerKind = normalizer
        self.feature_weights = dict(feature_weights) if feature_weights is not None else None
        self.pca_diversification = float(pca_diversification)
        self.seed = seed
        self.de_popsize = de_popsize
        self.de_tol = de_tol
        self.de_atol = de_atol

    def _preprocess_internal(
        self,
        df: pd.DataFrame,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        np.ndarray,
        StandardScaler,
        OneHotEncoder | None,
        list[str],
        dict[str, list[str]],
        dict[str, str],
        dict[str, float],
    ]:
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

        neutral_set = set(self.neutral_features)
        negative_set = set(self.negative_features) - neutral_set
        active_input_features = [col for col in input_features if col not in neutral_set]
        if not active_input_features:
            raise ValueError(
                "No weighted features remain: every feature is marked neutral."
            )

        cat_set = set(self.categorical_columns)
        if self.auto_encode_categorical:
            for col in input_features:
                if col not in cat_set and is_auto_categorical_series(working[col]):
                    cat_set.add(col)

        categorical_features = [col for col in input_features if col in cat_set]

        # Clean and coerce all feature columns BEFORE dropna so malformed values
        # coerced to NA/NaN are handled cleanly prior to encoding and scaling.
        for col in input_features:
            if col in cat_set:
                working[col] = clean_categorical_series(working[col])
            else:
                working[col] = clean_numeric_series(working[col])

        # Only drop rows missing active (weighted) features; missing values in zero-weight
        # neutral features do not discard otherwise valid observations.
        cleaned = working.dropna(subset=active_input_features).copy()
        if cleaned.empty:
            raise ValueError("No valid rows remain after dropping missing values.")

        ordinal_mappings: dict[str, list[str]] = {}
        categorical_fill_values: dict[str, str] = {}
        numeric_fill_values: dict[str, float] = {}

        for col in categorical_features:
            is_neutral = col in neutral_set
            if col in self.ordinal_categories:
                levels = list(self.ordinal_categories[col])
                canonical_col: list[str | None] = []
                for raw_v in cleaned[col]:
                    if pd.isna(raw_v):
                        canonical_col.append(None)
                        continue
                    matched = _match_allowed_category(str(raw_v), levels)
                    if matched is None:
                        raise ValueError(
                            f"Unknown category {str(raw_v)!r} in ordinal column {col!r}. "
                            f"Expected one of: {levels}"
                        )
                    canonical_col.append(matched)
                cleaned[col] = pd.Series(canonical_col, index=cleaned.index, dtype="string")
                if not is_neutral and cleaned[col].nunique(dropna=True) < 2:
                    raise ValueError(
                        "Categorical feature(s) must have at least 2 unique values after "
                        f"dropping missing rows: {[col]}"
                    )
                ordinal_mappings[col] = levels
                if is_neutral:
                    categorical_fill_values[col] = levels[0]

        onehot_features = [col for col in categorical_features if col not in ordinal_mappings]
        low_card_cols = [
            col
            for col in onehot_features
            if col not in neutral_set and cleaned[col].nunique(dropna=True) < 2
        ]
        if low_card_cols:
            raise ValueError(
                "Categorical feature(s) must have at least 2 unique values after "
                f"dropping missing rows: {low_card_cols}"
            )

        # Build a directional numeric composite (if active numeric/ordinal columns exist) so
        # active non-boolean one-hot columns drop the lowest-performing baseline category
        # instead of blindly penalizing whichever category comes first alphabetically.
        directional_cols: list[np.ndarray] = []
        for col in active_input_features:
            sign = -1.0 if col in negative_set else 1.0
            if col not in cat_set:
                vals = cleaned[col].to_numpy(dtype=float)
                sd = float(np.std(vals))
                if sd > _ZERO_TOL:
                    directional_cols.append(sign * (vals - float(np.mean(vals))) / sd)
            elif col in ordinal_mappings:
                level_to_code = {lvl: float(i) for i, lvl in enumerate(ordinal_mappings[col])}
                vals = cleaned[col].map(level_to_code).to_numpy(dtype=float)
                sd = float(np.std(vals))
                if sd > _ZERO_TOL:
                    directional_cols.append(sign * (vals - float(np.mean(vals))) / sd)

        y_ref = (
            np.mean(np.column_stack(directional_cols), axis=1)
            if directional_cols
            else None
        )

        encoder: OneHotEncoder | None = None
        if onehot_features:
            categories_per_col: list[list[str]] = []
            drop_per_col: list[str] = []
            for col in onehot_features:
                observed = sorted(str(v) for v in cleaned[col].dropna().unique())
                if not observed:
                    observed = ["<MISSING>", "<PRESENT>"]
                elif len(observed) == 1:
                    # Only possible for neutral columns (active columns validated >= 2 above).
                    observed = [observed[0], f"{observed[0]}__alt"]

                if col in neutral_set or self.weight_strategy == "ks":
                    baseline = observed[0]
                elif set(observed) == {"False", "True"}:
                    baseline = "False"
                elif y_ref is not None:
                    col_vals = cleaned[col].to_numpy()
                    means = {
                        cat: float(np.mean(y_ref[col_vals == cat]))
                        for cat in observed
                    }
                    if col in negative_set:
                        baseline = max(observed, key=lambda c: (means[c], -observed.index(c)))
                    else:
                        baseline = min(observed, key=lambda c: (means[c], observed.index(c)))
                else:
                    baseline = observed[0]

                categories_per_col.append(observed)
                drop_per_col.append(baseline)
                if col in neutral_set:
                    categorical_fill_values[col] = baseline

            encoder = OneHotEncoder(
                categories=categories_per_col,
                drop=drop_per_col,
                sparse_output=False,
                dtype=float,
            )
            fit_cat_df = cleaned[onehot_features].copy()
            for col in onehot_features:
                if col in categorical_fill_values:
                    fit_cat_df[col] = fit_cat_df[col].fillna(categorical_fill_values[col])
            encoder.fit(fit_cat_df.astype(str))

        for col in input_features:
            if col not in cat_set and col in neutral_set:
                non_null = cleaned[col].dropna()
                numeric_fill_values[col] = float(non_null.mean()) if not non_null.empty else 0.0

        encoded_df = _encode_features(
            cleaned,
            input_features=input_features,
            categorical_features=categorical_features,
            encoder=encoder,
            ordinal_mappings=ordinal_mappings,
            categorical_fill_values=categorical_fill_values,
            numeric_fill_values=numeric_fill_values,
        )

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(encoded_df)

        owners = _encoded_column_owners(
            input_features, categorical_features, encoder, ordinal_mappings
        )
        encoded_features = encoded_df.columns.tolist()
        zero_var_cols = [
            col
            for col, owner, var in zip(encoded_features, owners, scaler.var_, strict=True)
            if owner not in neutral_set and var <= _ZERO_TOL
        ]
        if zero_var_cols:
            raise ValueError(
                f"Cannot optimize with constant (zero-variance) feature(s): {zero_var_cols}"
            )

        return (
            cleaned,
            encoded_df,
            scaled_data,
            scaler,
            encoder,
            categorical_features,
            ordinal_mappings,
            categorical_fill_values,
            numeric_fill_values,
        )

    def preprocess(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, StandardScaler, OneHotEncoder | None]:
        """Drop excluded columns, sanitize numeric/categorical columns, drop active NAs, encode & scale."""
        (
            cleaned,
            encoded_df,
            scaled_data,
            scaler,
            encoder,
            _cat_features,
            _ord_mappings,
            _cat_fills,
            _num_fills,
        ) = self._preprocess_internal(df)
        return cleaned, encoded_df, scaled_data, scaler, encoder

    def _resolve_custom_active_weights(
        self,
        active_features: Sequence[str],
        active_owners: Sequence[str],
        active_input_features: Sequence[str],
        neutral_set: set[str],
    ) -> np.ndarray:
        assert self.feature_weights is not None
        allowed_keys = set(active_features) | set(active_input_features) | neutral_set
        unknown = [k for k in self.feature_weights if k not in allowed_keys]
        if unknown:
            raise ValueError(
                f"Unknown feature(s) in feature_weights: {unknown}. "
                f"Expected active input or encoded features: {list(active_input_features)}"
            )

        owner_counts: dict[str, int] = {}
        for owner in active_owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

        weights = np.zeros(len(active_features), dtype=float)
        missing: list[str] = []
        for idx, (feat, owner) in enumerate(zip(active_features, active_owners, strict=True)):
            if feat in self.feature_weights:
                raw_w = float(self.feature_weights[feat])
            elif owner in self.feature_weights:
                raw_w = float(self.feature_weights[owner]) / owner_counts[owner]
            else:
                missing.append(owner if owner not in missing else feat)
                continue

            if not np.isfinite(raw_w) or raw_w < 0.0:
                raise ValueError(
                    f"Custom weight for {feat!r} must be finite and non-negative "
                    f"(use negative_features for 'higher is worse'); got {raw_w!r}."
                )
            weights[idx] = raw_w

        if missing:
            dedup_missing = list(dict.fromkeys(missing))
            raise ValueError(
                f"Missing custom weight(s) for active feature(s): {dedup_missing}"
            )

        total = float(np.sum(weights))
        if total <= _ZERO_TOL:
            raise ValueError("Custom feature_weights for active features must sum to > 0.")
        return weights / total

    def fit(self, df: pd.DataFrame) -> OptimizationResult:
        """Fit Stage 1 directional weights and Stage 2 monotonic normal calibration on ``df``."""
        n_rows_input = len(df)
        (
            cleaned,
            encoded_df,
            scaled_data,
            scaler,
            encoder,
            categorical_features,
            ordinal_mappings,
            categorical_fill_values,
            numeric_fill_values,
        ) = self._preprocess_internal(df)

        input_features = cleaned.columns.tolist()
        cat_set = set(categorical_features)
        numeric_features = [col for col in input_features if col not in cat_set]
        features = encoded_df.columns.tolist()
        n_rows_used, n_features = scaled_data.shape

        neutral_set = set(self.neutral_features)
        neutral_features = [col for col in input_features if col in neutral_set]
        negative_set = set(self.negative_features) - neutral_set
        negative_features = [col for col in input_features if col in negative_set]
        active_input_features = [col for col in input_features if col not in neutral_set]

        owners = _encoded_column_owners(
            input_features, categorical_features, encoder, ordinal_mappings
        )
        feature_signs = np.array(
            [-1.0 if owner in negative_set else 1.0 for owner in owners], dtype=float
        )
        active_mask = np.array([owner not in neutral_set for owner in owners], dtype=bool)
        scaled_data = scaled_data * feature_signs
        active_data = scaled_data[:, active_mask]
        n_active = int(active_mask.sum())
        n_active_inputs = len(active_input_features)
        if n_active == 0 or n_active_inputs == 0:
            raise ValueError(
                "No weighted features remain: every feature is marked neutral."
            )

        # Allocate min_weight per active INPUT feature so multi-category one-hot features
        # do not consume (C - 1) * min_weight of the weight budget.
        max_min_weight = 1.0 / n_active_inputs
        if self.min_weight > max_min_weight + _ZERO_TOL:
            raise ValueError(
                f"min_weight={self.min_weight} is infeasible for {n_active_inputs} weighted "
                f"input features (maximum allowed is {max_min_weight:.6f})."
            )
        clamped_min_input = min(self.min_weight, max_min_weight)

        active_owners = [owner for owner, is_act in zip(owners, active_mask, strict=True) if is_act]
        active_features = [feat for feat, is_act in zip(features, active_mask, strict=True) if is_act]
        owner_widths: dict[str, int] = {}
        for owner in active_owners:
            owner_widths[owner] = owner_widths.get(owner, 0) + 1

        min_bounds = np.array(
            [clamped_min_input / owner_widths[owner] for owner in active_owners],
            dtype=float,
        )
        equal_active = np.array(
            [1.0 / (n_active_inputs * owner_widths[owner]) for owner in active_owners],
            dtype=float,
        )

        ecdf_hi = np.arange(1, n_rows_used + 1, dtype=float) / n_rows_used
        ecdf_lo = np.arange(0, n_rows_used, dtype=float) / n_rows_used
        initial_ks = ks_normal_statistic(active_data @ equal_active, ecdf_hi, ecdf_lo)

        if self.weight_strategy == "custom":
            best_active = self._resolve_custom_active_weights(
                active_features=active_features,
                active_owners=active_owners,
                active_input_features=active_input_features,
                neutral_set=neutral_set,
            )
            if np.any(best_active < min_bounds - _ZERO_TOL):
                raise ValueError(
                    f"Normalized custom feature_weights violate min_weight={self.min_weight}."
                )
            success = True
            message = "Applied custom directional feature weights."
        elif self.weight_strategy == "equal":
            best_active = equal_active
            success = True
            message = "Applied equal weights across active input features."
        elif n_active == 1 or np.isclose(clamped_min_input, max_min_weight, atol=_ZERO_TOL):
            best_active = min_bounds / float(np.sum(min_bounds))
            success = True
            message = "Trivial feasible set (weights uniquely determined by min_weight)."
        elif self.weight_strategy == "pca":
            best_active, q_val = _fit_constrained_pca_weights(
                active_data=active_data,
                min_bounds=min_bounds,
                equal_weights=equal_active,
                gamma=self.pca_diversification,
            )
            success = True
            message = (
                "Converged via regularized Constrained PCA "
                f"(shrunk Rayleigh quotient = {q_val:.4f})."
            )
        elif self.weight_strategy == "ks":
            def objective(raw_params: np.ndarray) -> float:
                weights = map_to_constrained_simplex(raw_params, min_bounds)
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

            nm_res = minimize(
                lambda u: objective(np.clip(u, 0.0, None)),
                best_u,
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-5},
            )
            if float(nm_res.fun) < best_ks:
                best_u = np.clip(nm_res.x, 0.0, None)
                best_ks = float(nm_res.fun)

            candidate_weights = map_to_constrained_simplex(best_u, min_bounds)
            best_active = candidate_weights if best_ks <= initial_ks else equal_active
            success = bool(de_res.success)
            message = str(de_res.message)
        else:
            raise ValueError(f"Unsupported weight_strategy: {self.weight_strategy!r}")

        best_weights = np.zeros(n_features, dtype=float)
        best_weights[active_mask] = best_active

        linear_scores = scaled_data @ best_weights
        linear_ks = ks_normal_statistic(linear_scores, ecdf_hi, ecdf_lo)

        score_normalizer = ScoreNormalizer.fit(linear_scores, kind=self.normalizer)
        optimized_scores = score_normalizer.transform(linear_scores)

        mean_score = float(np.mean(optimized_scores))
        std_score = float(np.std(optimized_scores))
        ks_res = kstest(optimized_scores, norm.cdf, args=(mean_score, std_score))
        optimal_ks = float(ks_res.statistic)

        # Equivalent signed weights for the unscaled (encoded) feature columns:
        # sum_i s_i * w_i * (X_i - mu_i) / sigma_i is a positive affine transform of
        # sum_i (s_i * w_i / sigma_i) * X_i, reproducing linear_scores' exact ranking & KS.
        safe_scale = np.where(scaler.scale_ > _ZERO_TOL, scaler.scale_, 1.0)
        unnormalized_raw = feature_signs * best_weights / safe_scale
        raw_weights = unnormalized_raw / float(np.sum(np.abs(unnormalized_raw)))

        percentiles = (
            np.searchsorted(np.sort(optimized_scores), optimized_scores, side="right")
            / n_rows_used
            * 100.0
        )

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
            linear_scores=linear_scores,
            linear_ks_statistic=linear_ks,
            weight_strategy=self.weight_strategy,
            normalizer=score_normalizer.kind,
            ordinal_mappings=ordinal_mappings,
            categorical_fill_values=categorical_fill_values,
            numeric_fill_values=numeric_fill_values,
            score_normalizer=score_normalizer,
        )

    def fit_csv(self, input_csv: str | Path) -> OptimizationResult:
        """Load a CSV file and fit feature weights and normal calibration."""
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
                label=f"Student (score={s_score:.2f}, {student.normal_percentile:.1f}th pct)",
            )
            ax.scatter([s_score], [s_pdf], color="#d62728", s=60, zorder=5)

            _, ymax = ax.get_ylim()
            ax.set_ylim(0.0, ymax * 1.12)
            _, ymax = ax.get_ylim()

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
                f"percentile = {student.normal_percentile:.1f}%"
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

        xlabel = (
            "Optimized Score (standardized weighted sum)"
            if result.normalizer == "none"
            else f"Optimized Score ({result.weight_strategy} weights + {result.normalizer} normalizer)"
        )
        ax.set_xlabel(xlabel)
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
