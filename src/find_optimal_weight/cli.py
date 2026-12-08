from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from find_optimal_weight.optimizer import (
    DEFAULT_DROP_COLUMNS,
    DEFAULT_NEGATIVE_FEATURES,
    DEFAULT_NEUTRAL_FEATURES,
    OptimalWeightFinder,
)


def _default_project_root() -> Path:
    """Resolve the repository root when running from source, else fall back to CWD."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "input" / "student_scores.csv").exists():
        return candidate
    return Path.cwd()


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
            "Find non-negative feature weights (summing to 1, each >= min-weight) "
            "whose weighted sum best approximates a normal distribution, optionally "
            "encoding categorical features and evaluating where a specific student stands."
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
        "--negative-features",
        nargs="*",
        default=list(DEFAULT_NEGATIVE_FEATURES),
        help=(
            "Input feature(s) where a higher value should lower the optimized score "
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
        "--min-weight",
        type=float,
        default=0.05,
        help="Minimum weight bound per feature on standardized scale (default: 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible global optimization (default: 42).",
    )
    parser.add_argument(
        "--student-scores",
        nargs="+",
        default=None,
        help=(
            "Optional student feature values to evaluate and highlight on the chart. "
            "Provide either key=value pairs (e.g. math_score=85 reading_score=78 "
            "writing_score=82 science_score=90, plus any included categorical columns) "
            "or values in input feature order (e.g. 85 78 82 90 or 85,78,82,90)."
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

    parsed_student_scores: dict[str, float | str] | list[float | str] | None = None
    if args.student_scores is not None:
        try:
            parsed_student_scores = parse_student_scores(
                args.student_scores,
                categorical_columns=args.categorical_columns,
                allow_strings=True,
            )
        except ValueError as exc:
            parser.error(str(exc))

    finder = OptimalWeightFinder(
        drop_columns=args.drop_columns,
        categorical_columns=args.categorical_columns,
        negative_features=args.negative_features,
        neutral_features=args.neutral_features,
        min_weight=args.min_weight,
        seed=args.seed,
    )
    try:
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
        f"Rows used: {result.n_rows_used} / {result.n_rows_input} "
        f"(dropped {result.n_rows_input - result.n_rows_used} rows with missing/invalid values)"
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
    print(
        f"KS statistic: {result.initial_ks_statistic:.6f} (equal weights) -> "
        f"{result.optimal_ks_statistic:.6f} (optimized)"
    )
    print(
        f"Distribution shape: skewness = {result.skewness:.4f}, "
        f"excess kurtosis = {result.excess_kurtosis:.4f}"
    )
    print(
        f"\nOptimal Weights (standardized features, |weight| >= {args.min_weight:.4f} unless neutral):"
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
