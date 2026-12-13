from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from find_optimal_weight.optimizer import (
    DEFAULT_DROP_COLUMNS,
    DEFAULT_NEGATIVE_FEATURES,
    DEFAULT_NEUTRAL_FEATURES,
    VALID_NORMALIZERS,
    VALID_WEIGHT_STRATEGIES,
    OptimalWeightFinder,
)


def _default_project_root() -> Path:
    """Resolve the repository root when running from source, else fall back to CWD."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "input" / "student_scores.csv").exists():
        return candidate
    return Path.cwd()


def parse_ordinal_categories(tokens: Sequence[str]) -> dict[str, list[str]]:
    """Parse ``--ordinal-categories`` tokens of the form ``col=low,mid,high``."""
    parsed: dict[str, list[str]] = {}
    for token in tokens:
        stripped = token.strip()
        if not stripped:
            continue
        if "=" not in stripped:
            raise ValueError(
                f"Invalid --ordinal-categories entry {stripped!r}; expected col=level1,level2,..."
            )
        col, raw_levels = stripped.split("=", 1)
        col = col.strip()
        if not col:
            raise ValueError(f"Empty column name in --ordinal-categories: {stripped!r}")
        if col in parsed:
            raise ValueError(f"Duplicate column name in --ordinal-categories: {col!r}")
        levels = [lvl.strip() for lvl in raw_levels.split(",") if lvl.strip()]
        if len(levels) < 2:
            raise ValueError(
                f"Ordinal column {col!r} requires at least 2 comma-separated levels; got {levels}."
            )
        parsed[col] = levels
    return parsed


def parse_feature_weights(tokens: Sequence[str]) -> dict[str, float]:
    """Parse ``--feature-weights`` tokens of the form ``col=weight`` (space- or comma-separated)."""
    parsed: dict[str, float] = {}
    for token in tokens:
        for part in token.split(","):
            stripped = part.strip()
            if not stripped:
                continue
            if "=" not in stripped:
                raise ValueError(
                    f"Invalid --feature-weights entry {stripped!r}; expected feature=weight."
                )
            col, raw_val = stripped.split("=", 1)
            col = col.strip()
            raw_val = raw_val.strip()
            if not col:
                raise ValueError(f"Empty feature name in --feature-weights: {stripped!r}")
            if col in parsed:
                raise ValueError(f"Duplicate feature name in --feature-weights: {col!r}")
            try:
                weight = float(raw_val)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid numeric weight for {col!r} in --feature-weights: {raw_val!r}"
                ) from exc
            if weight < 0.0:
                raise ValueError(
                    f"Weight for {col!r} must be non-negative (use --negative-features to flip sign)."
                )
            parsed[col] = weight
    if not parsed:
        raise ValueError("--feature-weights requires at least one feature=weight pair.")
    return parsed


def parse_student_scores(
    tokens: Sequence[str],
    categorical_columns: Sequence[str] = (),
    allow_strings: bool = False,
) -> dict[str, float | str] | list[float | str]:
    """Parse ``--student-scores`` CLI tokens into either a feature dict or a value list.

    Supported formats:
      - Named pairs: ``gender=male part_time_job=False math_score=85 ...``
      - Comma-separated named pairs: ``gender=male,part_time_job=False,math_score=85,...``
      - Positional values (in input feature order): ``male False 3 False 20 85 ...``
    """
    items: list[str] = []
    for token in tokens:
        for part in token.split(","):
            stripped = part.strip()
            if stripped:
                items.append(stripped)

    if not items:
        raise ValueError("--student-scores requires at least one score value.")

    cat_set = set(categorical_columns)
    has_equals = ["=" in item for item in items]
    if any(has_equals):
        if not all(has_equals):
            raise ValueError(
                "Cannot mix key=value pairs and positional values in --student-scores."
            )
        parsed: dict[str, float | str] = {}
        for item in items:
            key, raw_val = item.split("=", 1)
            key = key.strip()
            raw_val = raw_val.strip()
            if not key:
                raise ValueError(f"Empty feature name in --student-scores entry: {item!r}")
            if key in parsed:
                raise ValueError(f"Duplicate feature name in --student-scores: {key!r}")
            if not raw_val:
                raise ValueError(f"Empty value for {key!r} in --student-scores.")
            if key in cat_set:
                parsed[key] = raw_val
            else:
                try:
                    parsed[key] = float(raw_val)
                except ValueError as exc:
                    if allow_strings:
                        parsed[key] = raw_val
                    else:
                        raise ValueError(
                            f"Invalid numeric value for {key!r} in --student-scores: {raw_val!r}"
                        ) from exc
        return parsed

    values: list[float | str] = []
    for item in items:
        try:
            values.append(float(item))
        except ValueError as exc:
            if cat_set or allow_strings:
                values.append(item)
            else:
                raise ValueError(
                    f"Invalid numeric value in --student-scores: {item!r}"
                ) from exc
    return values


def build_parser() -> argparse.ArgumentParser:
    root = _default_project_root()
    parser = argparse.ArgumentParser(
        prog="find-optimal-weight",
        description=(
            "Two-stage directional composite scorer and normal calibrator: combines features "
            "by shared signal (Constrained PCA, equal, custom, or legacy KS) and monotonically "
            "maps scores onto N(0, 1) to evaluate where entries sit on the normal distribution."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "input" / "student_scores.csv",
        help="Path to the input CSV file.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "output" / "student_scores_with_optimized_data.csv",
        help="Path to save the cleaned dataset with optimized_scores and percentile.",
    )
    parser.add_argument(
        "--output-chart",
        type=Path,
        default=root / "output" / "std_dev.png",
        help="Path to save the distribution histogram and normal fit chart.",
    )
    parser.add_argument(
        "--drop-columns",
        nargs="*",
        default=list(DEFAULT_DROP_COLUMNS),
        help=(
            "Column name(s) to drop before optimization "
            f"(default: {' '.join(DEFAULT_DROP_COLUMNS)}; pass empty to drop none)."
        ),
    )
    parser.add_argument(
        "--categorical-columns",
        nargs="*",
        default=[],
        help=(
            "Additional categorical column name(s) to one-hot encode into numeric values "
            "(boolean and non-numeric string columns are auto-detected and encoded "
            "automatically; columns specified here also override --drop-columns)."
        ),
    )
    parser.add_argument(
        "--ordinal-categories",
        nargs="*",
        default=[],
        help=(
            "Ordered categorical column specification(s) as col=low,mid,high (low-to-high "
            "order), encoded into a single directional ordinal column."
        ),
    )
    parser.add_argument(
        "--negative-features",
        nargs="*",
        default=list(DEFAULT_NEGATIVE_FEATURES),
        help=(
            "Input feature(s) where a higher value should lower the composite score "
            f"(default: {' '.join(DEFAULT_NEGATIVE_FEATURES)}; pass empty for none). "
            "Features not present in the input are ignored."
        ),
    )
    parser.add_argument(
        "--neutral-features",
        nargs="*",
        default=list(DEFAULT_NEUTRAL_FEATURES),
        help=(
            "Input feature(s) kept in the data but given a fixed weight of 0, so they "
            f"never affect the score (default: {' '.join(DEFAULT_NEUTRAL_FEATURES)}; "
            "pass empty for none). Features not present in the input are ignored."
        ),
    )
    parser.add_argument(
        "--weight-strategy",
        choices=list(VALID_WEIGHT_STRATEGIES),
        default="pca",
        help=(
            "Stage 1 directional feature weighting strategy: 'pca' (regularized Constrained "
            "PCA, default), 'equal', 'custom' (requires --feature-weights), or 'ks' (legacy)."
        ),
    )
    parser.add_argument(
        "--normalizer",
        choices=list(VALID_NORMALIZERS),
        default="quantile",
        help=(
            "Stage 2 monotonic normalizer mapping scores onto N(0, 1): 'quantile' (smooth "
            "Blom rank-normal with linear tail extrapolation, default), 'yeo-johnson', or 'none'."
        ),
    )
    parser.add_argument(
        "--feature-weights",
        nargs="*",
        default=None,
        help="Explicit feature=weight pairs when --weight-strategy custom is selected.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.05,
        help="Minimum weight bound per active input feature on standardized scale (default: 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible optimization (default: 42).",
    )
    parser.add_argument(
        "--student-scores",
        nargs="+",
        default=None,
        help=(
            "Optional student feature values to evaluate and highlight on the chart. "
            "Provide either key=value pairs (e.g. math_score=85 reading_score=78 ...) "
            "or values in input feature order."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the output distribution plot.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        ordinal_categories = parse_ordinal_categories(args.ordinal_categories)
        custom_weights = (
            parse_feature_weights(args.feature_weights)
            if args.feature_weights is not None
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))

    parsed_student_scores: dict[str, float | str] | list[float | str] | None = None
    if args.student_scores is not None:
        try:
            parsed_student_scores = parse_student_scores(
                args.student_scores,
                categorical_columns=[*args.categorical_columns, *ordinal_categories.keys()],
                allow_strings=True,
            )
        except ValueError as exc:
            parser.error(str(exc))

    try:
        finder = OptimalWeightFinder(
            drop_columns=args.drop_columns,
            categorical_columns=args.categorical_columns,
            ordinal_categories=ordinal_categories or None,
            negative_features=args.negative_features,
            neutral_features=args.neutral_features,
            min_weight=args.min_weight,
            weight_strategy=args.weight_strategy,
            normalizer=args.normalizer,
            feature_weights=custom_weights,
            seed=args.seed,
        )
        result = finder.fit_csv(args.input)
    except ValueError as exc:
        parser.error(str(exc))

    if not result.success:
        print(f"Optimization did not converge: {result.message}", file=sys.stderr)
        return 1

    student_eval = None
    if parsed_student_scores is not None:
        try:
            student_eval = result.score_student(parsed_student_scores)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))

    csv_path = finder.save_csv(result, args.output_csv)
    chart_path = (
        None
        if args.no_plot
        else finder.plot_distribution(result, args.output_chart, student=student_eval)
    )

    print(
        f"Pipeline: weight_strategy = {result.weight_strategy}, "
        f"normalizer = {result.normalizer}"
    )
    print(
        f"Rows used: {result.n_rows_used} / {result.n_rows_input} "
        f"(dropped {result.n_rows_input - result.n_rows_used} rows with missing/invalid active values)"
    )
    if result.categorical_features:
        print(f"Encoded categorical columns: {', '.join(result.categorical_features)}")
    if result.neutral_features:
        print(
            "Neutral features (weight fixed at 0): "
            f"{', '.join(result.neutral_features)}"
        )
    if result.negative_features:
        print(
            "Negatively weighted features (higher value lowers score): "
            f"{', '.join(result.negative_features)}"
        )
    if result.normalizer == "none":
        print(
            f"KS statistic: {result.initial_ks_statistic:.6f} (equal weights) -> "
            f"{result.optimal_ks_statistic:.6f} (optimized)"
        )
    else:
        print(
            f"KS statistic: {result.initial_ks_statistic:.6f} (equal linear) -> "
            f"{result.linear_ks_statistic:.6f} ({result.weight_strategy} linear) -> "
            f"{result.optimal_ks_statistic:.6f} ({result.normalizer} normalized)"
        )
    print(
        f"Distribution shape: skewness = {result.skewness:.4f}, "
        f"excess kurtosis = {result.excess_kurtosis:.4f}"
    )
    print(
        f"\nOptimal Weights (standardized features, per-input |weight| >= {args.min_weight:.4f} unless neutral):"
    )
    name_width = max((len(f) for f in result.features), default=18)
    for feature, sign, w_std, w_raw in zip(
        result.features,
        result.feature_signs,
        result.standardized_weights,
        result.raw_weights,
        strict=True,
    ):
        print(
            f"  {feature:{name_width}s}  standardized = {sign * w_std:+.6f}  |  "
            f"raw-scale equiv = {w_raw:+.6f}"
        )

    if student_eval is not None:
        formatted_inputs = ", ".join(
            f"{col}={val:g}" if isinstance(val, (int, float)) else f"{col}={val}"
            for col, val in student_eval.student_scores.items()
        )
        print("\nStudent Evaluation:")
        print(f"  Input features:  {formatted_inputs}")
        if result.normalizer != "none":
            print(f"  linear_score:    {student_eval.linear_score:+.6f}")
        print(f"  optimized_score: {student_eval.optimized_score:.6f}")
        print(f"  z-score:         {student_eval.z_score:+.2f}σ")
        print(
            f"  Percentile:      {student_eval.empirical_percentile:.1f}% (empirical) | "
            f"{student_eval.normal_percentile:.1f}% (normal fit)"
        )

    print(f"\nSaved CSV:   {csv_path}")
    if chart_path is not None:
        print(f"Saved chart: {chart_path}")

    return 0
