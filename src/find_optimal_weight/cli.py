from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from find_optimal_weight.optimizer import OptimalWeightFinder


def _default_project_root() -> Path:
    """Resolve the repository root when running from source, else fall back to CWD."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "input" / "student_scores.csv").exists():
        return candidate
    return Path.cwd()


def parse_student_scores(tokens: Sequence[str]) -> dict[str, float] | list[float]:
    """Parse ``--student-scores`` CLI tokens into either a feature dict or a float list.

    Supported formats:
      - Named pairs: ``math_score=85 reading_score=78 writing_score=82 science_score=90``
      - Comma-separated named pairs: ``math_score=85,reading_score=78,...``
      - Positional values (in feature order): ``85 78 82 90`` or ``85,78,82,90``
    """
    items: list[str] = []
    for token in tokens:
        for part in token.split(","):
            stripped = part.strip()
            if stripped:
                items.append(stripped)

    if not items:
        raise ValueError("--student-scores requires at least one score value.")

    has_equals = ["=" in item for item in items]
    if any(has_equals):
        if not all(has_equals):
            raise ValueError(
                "Cannot mix key=value pairs and positional values in --student-scores."
            )
        parsed: dict[str, float] = {}
        for item in items:
            key, raw_val = item.split("=", 1)
            key = key.strip()
            raw_val = raw_val.strip()
            if not key:
                raise ValueError(f"Empty feature name in --student-scores entry: {item!r}")
            if key in parsed:
                raise ValueError(f"Duplicate feature name in --student-scores: {key!r}")
            try:
                parsed[key] = float(raw_val)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid numeric value for {key!r} in --student-scores: {raw_val!r}"
                ) from exc
        return parsed

    values: list[float] = []
    for item in items:
        try:
            values.append(float(item))
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value in --student-scores: {item!r}") from exc
    return values


def build_parser() -> argparse.ArgumentParser:
    root = _default_project_root()
    parser = argparse.ArgumentParser(
        prog="find-optimal-weight",
        description=(
            "Find non-negative feature weights (summing to 1, each >= min-weight) "
            "whose weighted sum best approximates a normal distribution, and optionally "
            "evaluate where a specific student stands."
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
        help="Path to save the cleaned dataset with optimized_scores.",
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
        default=["test_preparation_course"],
        help="Column name(s) to drop before optimization (pass empty to drop none).",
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
            "Optional student scores to evaluate and highlight on the chart. "
            "Provide either key=value pairs (e.g. math_score=85 reading_score=78 "
            "writing_score=82 science_score=90) or values in feature order "
            "(e.g. 85 78 82 90 or 85,78,82,90)."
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

    parsed_student_scores: dict[str, float] | list[float] | None = None
    if args.student_scores is not None:
        try:
            parsed_student_scores = parse_student_scores(args.student_scores)
        except ValueError as exc:
            parser.error(str(exc))

    finder = OptimalWeightFinder(
        drop_columns=args.drop_columns,
        min_weight=args.min_weight,
        seed=args.seed,
    )
    result = finder.fit_csv(args.input)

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
    print(
        f"KS statistic: {result.initial_ks_statistic:.6f} (equal weights) -> "
        f"{result.optimal_ks_statistic:.6f} (optimized)"
    )
    print(
        f"Distribution shape: skewness = {result.skewness:.4f}, "
        f"excess kurtosis = {result.excess_kurtosis:.4f}"
    )
    print(
        f"\nOptimal Weights (standardized features, min_weight >= {args.min_weight:.4f}):"
    )
    for feature, w_std, w_raw in zip(
        result.features, result.standardized_weights, result.raw_weights, strict=True
    ):
        print(f"  {feature:18s}  standardized = {w_std:.6f}  |  raw-scale equiv = {w_raw:.6f}")

    if student_eval is not None:
        formatted_inputs = ", ".join(
            f"{col}={val:g}" for col, val in student_eval.student_scores.items()
        )
        print("\nStudent Evaluation:")
        print(f"  Input scores:    {formatted_inputs}")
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
