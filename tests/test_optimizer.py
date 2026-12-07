from __future__ import annotations

import io
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest, norm

from find_optimal_weight import (
    OptimalWeightFinder,
    clean_numeric_series,
    evaluate_student,
    ks_normal_statistic,
    main,
    map_to_constrained_simplex,
    parse_student_scores,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDENT_SCORES_CSV = REPO_ROOT / "input" / "student_scores.csv"


class TestOptimizerHelpers(unittest.TestCase):
    def test_clean_numeric_series_sanitizes_strings_and_preserves_floats(self) -> None:
        raw = pd.Series(["\\t41", "\t42", " 43.5 ", "-7.25", "N/A", "12abc", None, np.nan])
        cleaned = clean_numeric_series(raw)

        self.assertEqual(cleaned.dtype, np.dtype("float64"))
        self.assertEqual(cleaned.iloc[0], 41.0)
        self.assertEqual(cleaned.iloc[1], 42.0)
        self.assertEqual(cleaned.iloc[2], 43.5)
        self.assertEqual(cleaned.iloc[3], -7.25)
        self.assertTrue(np.isnan(cleaned.iloc[4]))
        self.assertTrue(np.isnan(cleaned.iloc[5]))
        self.assertTrue(np.isnan(cleaned.iloc[6]))
        self.assertTrue(np.isnan(cleaned.iloc[7]))

    def test_map_to_constrained_simplex_constraints(self) -> None:
        cases = [
            (np.array([1.0, 0.0, 0.0, 0.0]), 0.05),
            (np.array([0.0, 0.0, 0.0, 0.0]), 0.05),
            (np.array([0.2, 0.8, 0.1, 0.5]), 0.10),
            (np.array([0.3, 0.7, 0.9, 0.1]), 0.25),
            (np.array([0.3, 0.7, 0.9, 0.1]), 0.0),
        ]
        for raw_params, min_w in cases:
            w = map_to_constrained_simplex(raw_params, min_weight=min_w)
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=12)
            self.assertTrue(np.all(w >= min_w - 1e-12), f"weights {w} violated min_weight={min_w}")
            self.assertTrue(np.all(w <= 1.0 + 1e-12))

        # Exact boundary hit when raw_params has zeros.
        w_edge = map_to_constrained_simplex(np.array([1.0, 0.0, 0.0, 0.0]), min_weight=0.05)
        self.assertAlmostEqual(float(w_edge[0]), 0.85, places=12)
        for idx in (1, 2, 3):
            self.assertAlmostEqual(float(w_edge[idx]), 0.05, places=12)

    def test_map_to_constrained_simplex_rejects_invalid_min_weight(self) -> None:
        with self.assertRaises(ValueError):
            map_to_constrained_simplex(np.array([0.5, 0.5, 0.5, 0.5]), min_weight=-0.01)
        with self.assertRaises(ValueError):
            map_to_constrained_simplex(np.array([0.5, 0.5, 0.5, 0.5]), min_weight=0.26)

    def test_ks_normal_statistic_matches_scipy_and_handles_edge_cases(self) -> None:
        rng = np.random.default_rng(123)
        sample = rng.normal(loc=5.0, scale=2.5, size=500)
        expected = float(kstest(sample, norm.cdf, args=(sample.mean(), sample.std())).statistic)
        actual = ks_normal_statistic(sample)
        self.assertAlmostEqual(actual, expected, places=14)

        self.assertEqual(ks_normal_statistic(np.array([])), 1.0)
        self.assertEqual(ks_normal_statistic(np.ones(50)), 1.0)

    def test_parse_student_scores_formats_and_errors(self) -> None:
        self.assertEqual(
            parse_student_scores(["85", "78", "82", "90"]),
            [85.0, 78.0, 82.0, 90.0],
        )
        self.assertEqual(
            parse_student_scores(["85,78,82,90"]),
            [85.0, 78.0, 82.0, 90.0],
        )
        self.assertEqual(
            parse_student_scores(["math_score=85", "reading_score=78"]),
            {"math_score": 85.0, "reading_score": 78.0},
        )
        self.assertEqual(
            parse_student_scores(["math_score=85,reading_score=78.5"]),
            {"math_score": 85.0, "reading_score": 78.5},
        )

        with self.assertRaises(ValueError):
            parse_student_scores(["math_score=85", "78"])
        with self.assertRaises(ValueError):
            parse_student_scores(["math_score=85", "math_score=90"])
        with self.assertRaises(ValueError):
            parse_student_scores(["math_score=abc"])
        with self.assertRaises(ValueError):
            parse_student_scores(["abc"])
        with self.assertRaises(ValueError):
            parse_student_scores(["=85"])


class TestOptimalWeightFinder(unittest.TestCase):
    def test_preprocess_cleans_before_dropna_without_warnings(self) -> None:
        df = pd.DataFrame(
            {
                "test_preparation_course": [0, 1, 0, 1, 0],
                "math_score": ["\\t41", "55", "not_a_number", "70", "85"],
                "reading_score": [60.0, np.nan, 75.0, 80.0, 90.0],
            }
        )
        finder = OptimalWeightFinder(drop_columns=("test_preparation_course",), min_weight=0.1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cleaned, scaled, _scaler = finder.preprocess(df)

        self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")
        self.assertEqual(list(cleaned.columns), ["math_score", "reading_score"])
        # Rows 1 (NaN reading) and 2 ("not_a_number" math) dropped; rows 0, 3, 4 kept.
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned["math_score"].tolist(), [41.0, 70.0, 85.0])
        self.assertEqual(scaled.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(scaled)))

    def test_preprocess_rejects_constant_column(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "const": [5.0, 5.0, 5.0]})
        finder = OptimalWeightFinder(drop_columns=(), min_weight=0.1)
        with self.assertRaises(ValueError):
            finder.preprocess(df)

    def test_fit_improves_normality_and_preserves_raw_weight_equivalence(self) -> None:
        rng = np.random.default_rng(7)
        n = 1500
        # Two Gaussian features + two heavily skewed exponential features on very different scales.
        df = pd.DataFrame(
            {
                "normal_a": rng.normal(loc=50.0, scale=10.0, size=n),
                "normal_b": rng.normal(loc=500.0, scale=100.0, size=n),
                "skewed_c": rng.exponential(scale=2.0, size=n),
                "skewed_d": rng.exponential(scale=20.0, size=n),
            }
        )
        finder = OptimalWeightFinder(drop_columns=(), min_weight=0.05, seed=42, de_popsize=10)
        result = finder.fit(df)

        self.assertTrue(result.success)
        self.assertLess(result.optimal_ks_statistic, result.initial_ks_statistic)
        self.assertAlmostEqual(float(np.sum(result.standardized_weights)), 1.0, places=12)
        self.assertTrue(np.all(result.standardized_weights >= 0.05 - 1e-12))
        self.assertAlmostEqual(float(np.sum(result.raw_weights)), 1.0, places=12)

        # Raw-scale weighted sum must have identical KS normality statistic.
        raw_weighted_sum = df[result.features].to_numpy(dtype=float) @ result.raw_weights
        raw_ks = ks_normal_statistic(raw_weighted_sum)
        self.assertAlmostEqual(raw_ks, result.optimal_ks_statistic, places=12)

        # Gaussian columns should receive much higher standardized weights than skewed ones.
        self.assertGreater(
            result.standardized_weights[0] + result.standardized_weights[1],
            result.standardized_weights[2] + result.standardized_weights[3],
        )

    def test_fit_min_weight_boundary_and_infeasible(self) -> None:
        rng = np.random.default_rng(99)
        df = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})

        exact = OptimalWeightFinder(drop_columns=(), min_weight=0.5).fit(df)
        self.assertTrue(exact.success)
        np.testing.assert_allclose(exact.standardized_weights, [0.5, 0.5], atol=1e-12)

        with self.assertRaises(ValueError):
            OptimalWeightFinder(drop_columns=(), min_weight=0.55).fit(df)

    def test_cli_outputs_csv_and_optional_chart(self) -> None:
        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {
                "test_preparation_course": rng.integers(0, 2, size=200),
                "f1": rng.normal(size=200),
                "f2": rng.exponential(size=200),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_csv = tmp_path / "in.csv"
            out_csv = tmp_path / "out" / "scores.csv"
            out_png = tmp_path / "charts" / "dist.png"
            df.to_csv(in_csv, index=False)

            exit_code = main(
                [
                    "--input",
                    str(in_csv),
                    "--output-csv",
                    str(out_csv),
                    "--output-chart",
                    str(out_png),
                    "--min-weight",
                    "0.1",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_png.exists())

            saved = pd.read_csv(out_csv)
            self.assertEqual(list(saved.columns), ["f1", "f2", "optimized_scores"])
            self.assertEqual(len(saved), 200)

            # Verify --no-plot skips chart creation.
            out_png_2 = tmp_path / "charts" / "skipped.png"
            exit_code_2 = main(
                [
                    "--input",
                    str(in_csv),
                    "--output-csv",
                    str(out_csv),
                    "--output-chart",
                    str(out_png_2),
                    "--no-plot",
                ]
            )
            self.assertEqual(exit_code_2, 0)
            self.assertFalse(out_png_2.exists())

    def test_score_student_and_chart_indicator(self) -> None:
        rng = np.random.default_rng(11)
        df = pd.DataFrame(
            {
                "math_score": rng.normal(60.0, 15.0, size=300),
                "reading_score": rng.normal(70.0, 12.0, size=300),
                "writing_score": rng.normal(72.0, 10.0, size=300),
                "science_score": rng.normal(65.0, 14.0, size=300),
            }
        )
        finder = OptimalWeightFinder(drop_columns=(), min_weight=0.05, seed=42, de_popsize=8)
        result = finder.fit(df)

        # Scoring an existing row must match its optimized_scores entry exactly, with no warnings.
        row0 = df.iloc[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            eval_dict = result.score_student(row0.to_dict())
            eval_seq = evaluate_student(result, row0.tolist())

        self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")
        expected_score = float(result.df_with_scores["optimized_scores"].iloc[0])
        self.assertAlmostEqual(eval_dict.optimized_score, expected_score, places=12)
        self.assertAlmostEqual(eval_seq.optimized_score, expected_score, places=12)

        # Scoring the dataset mean yields optimized_score ~ 0, z_score ~ 0, normal_percentile ~ 50%.
        mean_eval = result.score_student(df.mean().to_dict())
        self.assertAlmostEqual(mean_eval.optimized_score, 0.0, places=12)
        self.assertAlmostEqual(mean_eval.z_score, 0.0, places=12)
        self.assertAlmostEqual(mean_eval.normal_percentile, 50.0, places=6)

        # Validation errors.
        with self.assertRaises(ValueError):
            result.score_student({"math_score": 80.0})
        with self.assertRaises(ValueError):
            result.score_student(
                {
                    "math_score": 80.0,
                    "reading_score": 80.0,
                    "writing_score": 80.0,
                    "science_score": 80.0,
                    "extra_col": 10.0,
                }
            )
        with self.assertRaises(ValueError):
            result.score_student([80.0, 80.0])
        with self.assertRaises(ValueError):
            result.score_student([80.0, float("nan"), 80.0, 80.0])

        # Plotting works for both high/low and extreme outlier students.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for label, scores in [
                ("high", [95.0, 92.0, 90.0, 94.0]),
                ("low", [25.0, 30.0, 28.0, 20.0]),
                ("outlier", [150.0, 150.0, 150.0, 150.0]),
            ]:
                student_eval = result.score_student(scores)
                out_png = finder.plot_distribution(
                    result, tmp_path / f"{label}.png", student=student_eval
                )
                self.assertTrue(out_png.exists())
                self.assertGreater(out_png.stat().st_size, 0)

    def test_cli_with_student_scores_outputs_optimized_score(self) -> None:
        rng = np.random.default_rng(19)
        df = pd.DataFrame(
            {
                "test_preparation_course": rng.integers(0, 2, size=150),
                "math_score": rng.normal(60.0, 15.0, size=150),
                "reading_score": rng.normal(70.0, 12.0, size=150),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_csv = tmp_path / "in.csv"
            out_csv = tmp_path / "out.csv"
            out_png = tmp_path / "chart.png"
            df.to_csv(in_csv, index=False)

            buf = io.StringIO()
            with redirect_stdout(buf):
                exit_code = main(
                    [
                        "--input",
                        str(in_csv),
                        "--output-csv",
                        str(out_csv),
                        "--output-chart",
                        str(out_png),
                        "--student-scores",
                        "math_score=85",
                        "reading_score=90",
                    ]
                )

            output = buf.getvalue()
            self.assertEqual(exit_code, 0)
            self.assertIn("optimized_score:", output)
            self.assertIn("Percentile:", output)
            self.assertTrue(out_png.exists())

    @unittest.skipUnless(STUDENT_SCORES_CSV.exists(), "student_scores.csv not present")
    def test_student_scores_dataset(self) -> None:
        finder = OptimalWeightFinder(
            drop_columns=("test_preparation_course",),
            min_weight=0.05,
            seed=42,
        )
        result = finder.fit_csv(STUDENT_SCORES_CSV)

        self.assertTrue(result.success)
        self.assertEqual(result.n_rows_input, 10000)
        self.assertEqual(result.n_rows_used, 9911)
        self.assertAlmostEqual(float(np.sum(result.standardized_weights)), 1.0, places=12)
        self.assertTrue(np.all(result.standardized_weights >= 0.05 - 1e-12))
        self.assertLess(result.optimal_ks_statistic, 0.020)
        self.assertLess(result.optimal_ks_statistic, result.initial_ks_statistic)


if __name__ == "__main__":
    unittest.main()
