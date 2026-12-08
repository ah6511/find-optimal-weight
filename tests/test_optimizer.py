from __future__ import annotations

import io
import json
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kstest, norm

from find_optimal_weight import (
    DEFAULT_DROP_COLUMNS,
    OptimalWeightFinder,
    clean_categorical_series,
    clean_numeric_series,
    evaluate_student,
    is_auto_categorical_series,
    ks_normal_statistic,
    main,
    map_to_constrained_simplex,
    normalize_categorical_value,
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

        # String categorical values allowed when categorical_columns is specified.
        self.assertEqual(
            parse_student_scores(
                ["prep=completed", "math_score=85"],
                categorical_columns=["prep"],
            ),
            {"prep": "completed", "math_score": 85.0},
        )
        self.assertEqual(
            parse_student_scores(
                ["completed", "85"],
                categorical_columns=["prep"],
            ),
            ["completed", 85.0],
        )

    def test_clean_categorical_series_normalizes_values(self) -> None:
        raw = pd.Series([0.0, 1.0, "\\t1", " completed ", "", None, np.nan])
        cleaned = clean_categorical_series(raw)

        self.assertEqual(cleaned.iloc[0], "0")
        self.assertEqual(cleaned.iloc[1], "1")
        self.assertEqual(cleaned.iloc[2], "1")
        self.assertEqual(cleaned.iloc[3], "completed")
        self.assertTrue(pd.isna(cleaned.iloc[4]))
        self.assertTrue(pd.isna(cleaned.iloc[5]))
        self.assertTrue(pd.isna(cleaned.iloc[6]))
        self.assertEqual(normalize_categorical_value("1.0"), "1")
        self.assertEqual(normalize_categorical_value(True), "True")

        # Auto-detection distinguishes bool & pure strings from dirty numeric columns.
        self.assertTrue(is_auto_categorical_series(pd.Series([True, False, True])))
        self.assertTrue(is_auto_categorical_series(pd.Series(["male", "female", "male"])))
        self.assertFalse(is_auto_categorical_series(pd.Series(["\\t41", "55", "N/A", "70"])))
        self.assertFalse(is_auto_categorical_series(pd.Series([10, 20, 30])))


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
            cleaned, encoded_df, scaled, _scaler, encoder = finder.preprocess(df)

        self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")
        self.assertIsNone(encoder)
        self.assertEqual(list(cleaned.columns), ["math_score", "reading_score"])
        self.assertEqual(list(encoded_df.columns), ["math_score", "reading_score"])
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
        np.testing.assert_array_equal(result.feature_signs, np.ones(4))
        self.assertEqual(result.negative_features, [])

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
                "id": np.arange(1, 201),
                "email": [f"u{i}@example.com" for i in range(200)],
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
            self.assertEqual(list(saved.columns), ["f1", "f2", "optimized_scores", "percentile"])
            self.assertEqual(len(saved), 200)
            self.assertTrue((saved["percentile"] > 0.0).all() and (saved["percentile"] <= 100.0).all())
            self.assertAlmostEqual(float(saved["percentile"].max()), 100.0, places=12)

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
        expected_pct = float(result.df_with_scores["percentile"].iloc[0])
        self.assertAlmostEqual(eval_dict.optimized_score, expected_score, places=12)
        self.assertAlmostEqual(eval_seq.optimized_score, expected_score, places=12)
        self.assertAlmostEqual(eval_dict.empirical_percentile, expected_pct, places=12)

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

        # create_distribution_figure returns (Figure, Axes) for inline notebook rendering.
        fig, ax = finder.create_distribution_figure(result, student=mean_eval)
        try:
            self.assertIn("Normal Fit:", ax.get_title())
            self.assertGreaterEqual(len(ax.lines), 2)
        finally:
            plt.close(fig)

    def test_cli_with_student_scores_outputs_optimized_score(self) -> None:
        rng = np.random.default_rng(19)
        df = pd.DataFrame(
            {
                "id": np.arange(1, 151),
                "first_name": [f"First{i}" for i in range(150)],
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

    def test_categorical_features_multiclass_encoding_and_student_scoring(self) -> None:
        rng = np.random.default_rng(23)
        n = 300
        df = pd.DataFrame(
            {
                "prep": rng.choice(["none", "completed"], size=n),
                "tier": rng.choice(["low", "mid", "high"], size=n),
                "math_score": rng.normal(65.0, 15.0, size=n),
                "reading_score": rng.normal(70.0, 12.0, size=n),
            }
        )
        # Inject missing categorical value to verify dropna cleans it before encoding.
        df.loc[0, "prep"] = None

        finder = OptimalWeightFinder(
            drop_columns=(),
            categorical_columns=("prep", "tier"),
            min_weight=0.05,
            seed=42,
            de_popsize=8,
        )
        result = finder.fit(df)

        self.assertTrue(result.success)
        self.assertEqual(result.n_rows_used, n - 1)
        self.assertEqual(result.input_features, ["prep", "tier", "math_score", "reading_score"])
        self.assertEqual(result.categorical_features, ["prep", "tier"])
        self.assertEqual(result.numeric_features, ["math_score", "reading_score"])
        # prep -> 1 dummy, tier -> 2 dummies, plus 2 numeric = 5 encoded features.
        self.assertEqual(len(result.features), 5)
        self.assertAlmostEqual(float(np.sum(result.standardized_weights)), 1.0, places=12)
        self.assertTrue(np.all(result.standardized_weights >= 0.05 - 1e-12))

        # Score an existing retained row via both dict and positional sequence.
        row1 = df.iloc[1]
        eval_dict = result.score_student(row1.to_dict())
        eval_seq = result.score_student(row1.tolist())
        expected = float(result.df_with_scores["optimized_scores"].iloc[0])
        self.assertAlmostEqual(eval_dict.optimized_score, expected, places=12)
        self.assertAlmostEqual(eval_seq.optimized_score, expected, places=12)

        # Reject unknown category values.
        with self.assertRaises(ValueError):
            result.score_student(
                {"prep": "unknown", "tier": "mid", "math_score": 70, "reading_score": 75}
            )

        # Reject missing or single-value categorical columns.
        with self.assertRaises(ValueError):
            OptimalWeightFinder(categorical_columns=("does_not_exist",)).fit(df)
        const_cat_df = df.copy()
        const_cat_df["prep"] = "completed"
        with self.assertRaises(ValueError):
            OptimalWeightFinder(categorical_columns=("prep",)).fit(const_cat_df)

    def test_cli_with_categorical_column_and_student_scores(self) -> None:
        rng = np.random.default_rng(31)
        n = 150
        df = pd.DataFrame(
            {
                "test_preparation_course": rng.choice(["none", "completed"], size=n),
                "math_score": rng.normal(60.0, 15.0, size=n),
                "reading_score": rng.normal(70.0, 12.0, size=n),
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
                        "--categorical-columns",
                        "test_preparation_course",
                        "--student-scores",
                        "test_preparation_course=completed",
                        "math_score=85",
                        "reading_score=90",
                    ]
                )

            output = buf.getvalue()
            self.assertEqual(exit_code, 0)
            self.assertIn("Encoded categorical columns: test_preparation_course", output)
            self.assertIn("test_preparation_course_", output)
            self.assertIn("optimized_score:", output)
            self.assertTrue(out_png.exists())

            # Encoded categorical column is written as numeric 0/1 in the output CSV.
            saved = pd.read_csv(out_csv)
            self.assertTrue(all(pd.api.types.is_numeric_dtype(saved[c]) for c in saved.columns))

    def test_negative_features_lower_score_and_preserve_raw_equivalence(self) -> None:
        rng = np.random.default_rng(41)
        n = 600
        ability = rng.normal(size=n)
        df = pd.DataFrame(
            {
                "gender": rng.choice(["female", "male"], size=n),
                "absence_days": np.clip(5.0 - 2.0 * ability + rng.normal(size=n), 0, None),
                "math_score": 70.0 + 10.0 * ability + rng.normal(scale=5.0, size=n),
                "reading_score": 72.0 + 8.0 * ability + rng.normal(scale=5.0, size=n),
            }
        )
        result = OptimalWeightFinder(
            drop_columns=(), neutral_features=(), min_weight=0.05, de_popsize=8
        ).fit(df)

        # Default negative feature applies; gender is retained (not dropped by default).
        self.assertEqual(result.negative_features, ["absence_days"])
        self.assertIn("gender", result.input_features)
        idx = result.features.index("absence_days")
        self.assertEqual(result.feature_signs[idx], -1.0)
        self.assertEqual(int(np.sum(result.feature_signs < 0)), 1)
        self.assertTrue(np.all(result.standardized_weights >= 0.05 - 1e-12))
        self.assertAlmostEqual(float(np.sum(result.standardized_weights)), 1.0, places=12)
        self.assertLess(result.raw_weights[idx], 0.0)
        self.assertAlmostEqual(float(np.sum(np.abs(result.raw_weights))), 1.0, places=12)

        # Signed raw-scale weighted sum reproduces the optimized scores' KS statistic.
        encoded = result.df_with_scores[result.features].to_numpy(dtype=float)
        raw_ks = ks_normal_statistic(encoded @ result.raw_weights)
        self.assertAlmostEqual(raw_ks, result.optimal_ks_statistic, places=12)

        # More absences strictly lowers the optimized score, all else equal.
        student = {"gender": "male", "absence_days": 0, "math_score": 80, "reading_score": 80}
        low_abs = result.score_student(student)
        high_abs = result.score_student({**student, "absence_days": 20})
        self.assertLess(high_abs.optimized_score, low_abs.optimized_score)
        self.assertLessEqual(high_abs.empirical_percentile, low_abs.empirical_percentile)

        # Scoring an existing row still matches its optimized_scores entry exactly.
        row0 = result.score_student(df.iloc[0].to_dict())
        self.assertAlmostEqual(
            row0.optimized_score, float(result.df_with_scores["optimized_scores"].iloc[0]), places=12
        )

        # Disabling negative features restores all-positive signs.
        no_neg = OptimalWeightFinder(
            drop_columns=(), negative_features=(), min_weight=0.05, de_popsize=8
        ).fit(df)
        self.assertEqual(no_neg.negative_features, [])
        self.assertTrue(np.all(no_neg.feature_signs == 1.0))

    def test_cli_negative_features_flag(self) -> None:
        rng = np.random.default_rng(43)
        df = pd.DataFrame(
            {
                "absence_days": rng.poisson(4, size=150).astype(float),
                "math_score": rng.normal(60.0, 15.0, size=150),
                "reading_score": rng.normal(70.0, 12.0, size=150),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_csv = tmp_path / "in.csv"
            df.to_csv(in_csv, index=False)
            common = ["--input", str(in_csv), "--output-csv", str(tmp_path / "o.csv"), "--no-plot"]

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(common), 0)
            self.assertIn("Negatively weighted features (higher value lowers score): absence_days", buf.getvalue())
            self.assertRegex(buf.getvalue(), r"absence_days\s+standardized = -")

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main([*common, "--negative-features"]), 0)
            self.assertNotIn("Negatively weighted features", buf.getvalue())

    @unittest.skipUnless(STUDENT_SCORES_CSV.exists(), "student_scores.csv not present")
    def test_student_scores_dataset(self) -> None:
        finder = OptimalWeightFinder(min_weight=0.05, seed=42)
        result = finder.fit_csv(STUDENT_SCORES_CSV)

        self.assertTrue(result.success)
        self.assertEqual(result.n_rows_input, 2000)
        self.assertEqual(result.n_rows_used, 2000)
        for dropped in DEFAULT_DROP_COLUMNS:
            self.assertNotIn(dropped, result.input_features)
            self.assertNotIn(dropped, result.df_with_scores.columns)

        self.assertEqual(
            result.categorical_features,
            ["gender", "part_time_job", "extracurricular_activities"],
        )
        self.assertEqual(
            result.features,
            [
                "gender_male",
                "part_time_job_True",
                "absence_days",
                "extracurricular_activities_True",
                "weekly_self_study_hours",
                "math_score",
                "history_score",
                "physics_score",
                "chemistry_score",
                "biology_score",
                "english_score",
                "geography_score",
            ],
        )
        # All columns in df_with_scores (including converted categoricals) must be numeric.
        self.assertTrue(
            all(
                pd.api.types.is_numeric_dtype(result.df_with_scores[col])
                for col in result.df_with_scores.columns
            )
        )
        self.assertAlmostEqual(float(np.sum(result.standardized_weights)), 1.0, places=12)
        # gender is neutral by default: weight exactly 0; all other weights >= min_weight.
        self.assertEqual(result.neutral_features, ["gender"])
        g_idx = result.features.index("gender_male")
        self.assertEqual(result.standardized_weights[g_idx], 0.0)
        self.assertEqual(result.raw_weights[g_idx], 0.0)
        others = np.delete(result.standardized_weights, g_idx)
        self.assertTrue(np.all(others >= 0.05 - 1e-12))
        self.assertLess(result.optimal_ks_statistic, 0.010)
        self.assertLess(result.optimal_ks_statistic, result.initial_ks_statistic)

        # absence_days is negatively weighted by default: more absences lower the score.
        self.assertEqual(result.negative_features, ["absence_days"])
        abs_idx = result.features.index("absence_days")
        self.assertEqual(result.feature_signs[abs_idx], -1.0)
        self.assertLess(result.raw_weights[abs_idx], 0.0)

        # Student evaluation works with bools, strings, case-insensitive values, and 0/1 aliases.
        student_a = result.score_student(
            {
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
            }
        )
        student_b = result.score_student(
            ["Male", "false", 3, 1, 20, 85, 80, 88, 84, 82, 79, 86]
        )
        self.assertAlmostEqual(student_a.optimized_score, student_b.optimized_score, places=12)
        self.assertAlmostEqual(
            student_a.empirical_percentile, student_b.empirical_percentile, places=12
        )
        student_absent = result.score_student(
            ["male", False, 30, True, 20, 85, 80, 88, 84, 82, 79, 86]
        )
        self.assertLess(student_absent.optimized_score, student_a.optimized_score)
        # Same student, different gender: identical score and percentile.
        student_female = result.score_student(
            ["female", False, 3, True, 20, 85, 80, 88, 84, 82, 79, 86]
        )
        self.assertEqual(student_female.optimized_score, student_a.optimized_score)
        self.assertEqual(student_female.empirical_percentile, student_a.empirical_percentile)

    def test_neutral_features_have_zero_weight_and_no_effect(self) -> None:
        rng = np.random.default_rng(47)
        n = 400
        df = pd.DataFrame(
            {
                "gender": rng.choice(["female", "male"], size=n),
                "tier": rng.choice(["low", "mid", "high"], size=n),
                "a": rng.normal(size=n),
                "b": rng.exponential(size=n),
            }
        )
        # min_weight=0.5 is feasible only because neutral columns are excluded from the constraint.
        result = OptimalWeightFinder(
            drop_columns=(), neutral_features=("gender", "tier"), min_weight=0.5
        ).fit(df)
        self.assertEqual(result.neutral_features, ["gender", "tier"])
        self.assertIn("gender", result.input_features)  # still required for scoring
        weights = dict(zip(result.features, result.standardized_weights, strict=True))
        for col in ("gender_male", "tier_low", "tier_mid"):
            self.assertEqual(weights[col], 0.0)
        np.testing.assert_allclose([weights["a"], weights["b"]], [0.5, 0.5], atol=1e-12)

        base = {"gender": "male", "tier": "low", "a": 0.3, "b": 1.2}
        s1 = result.score_student(base)
        s2 = result.score_student({**base, "gender": "female", "tier": "high"})
        self.assertEqual(s1.optimized_score, s2.optimized_score)
        with self.assertRaises(ValueError):
            result.score_student({"tier": "low", "a": 0.3, "b": 1.2})  # gender still required

        # A neutral feature also listed as negative stays neutral.
        both = OptimalWeightFinder(
            drop_columns=(), neutral_features=("a",), negative_features=("a",), min_weight=0.05,
            de_popsize=6,
        ).fit(df[["a", "b", "gender"]])
        self.assertEqual(both.negative_features, [])
        self.assertEqual(both.standardized_weights[both.features.index("a")], 0.0)

        with self.assertRaises(ValueError):
            OptimalWeightFinder(drop_columns=(), neutral_features=("a", "b", "gender", "tier")).fit(df)

    def test_notebook_structure_and_inline_charts(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "find_optimal_weight.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        png_outputs = [
            out
            for cell in code_cells
            for out in cell.get("outputs", [])
            if "image/png" in out.get("data", {})
        ]
        self.assertGreaterEqual(len(png_outputs), 2)


if __name__ == "__main__":
    unittest.main()
