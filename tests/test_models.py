"""Feature contract, train-only preprocessing, models, calibration and the pilot replay."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hotel_cancellation.audit import TEST_START
from hotel_cancellation.baselines import MIN_SUPPORT, evaluate
from hotel_cancellation.features import (
    FEATURE_SETS,
    FORBIDDEN,
    MISSING,
    OTHER,
    Preprocessor,
    add_features,
    check_contract,
    model_frame,
)
from hotel_cancellation.final_test import check_guards, write_readme
from hotel_cancellation.metrics import (
    expected_top_k_hits,
    paired_block_bootstrap,
    top_k_weights,
)
from hotel_cancellation.models import (
    B2Model,
    CatBoostModel,
    PlattCalibrator,
    _linear_inputs,
    export_linear,
    fit_b2_pipeline,
    linear_features,
    linear_raw,
    sigmoid,
)
from hotel_cancellation.pilot import (
    design_effect,
    minimal_detectable_difference,
    power_by_duration,
    replay_policy,
    required_n,
    success_probability,
    two_proportion_n,
)
from hotel_cancellation.train import B1T, CATBOOST, gate


def synthetic_snapshots(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Snapshots with every allowed feature; the loss depends on days to arrival and segment."""
    rng = np.random.default_rng(seed)
    days_to_arrival = rng.integers(1, 15, n)
    segment = rng.choice(["Online TA", "Groups", "Direct"], n)
    risk = -3 + 0.15 * days_to_arrival + np.where(segment == "Online TA", 1.0, 0.0)
    frame = pd.DataFrame(
        {
            "booking_idx": np.arange(n) // 3,
            "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
            "snapshot_date": pd.Timestamp("2016-06-01") + pd.to_timedelta(np.arange(n) % 20, "D"),
            "market_segment": segment,
            "distribution_channel": rng.choice(["TA/TO", "Direct"], n),
            "customer_type": rng.choice(["Transient", "Contract"], n),
            "reserved_room_type": rng.choice(["A", "D"], n),
            "meal": rng.choice(["BB", "HB"], n),
            "agent": rng.choice(["9", "240", MISSING], n),
            "company": MISSING,
            "deposit_type": rng.choice(["No Deposit", "Non Refund"], n),
            "adults": rng.integers(1, 4, n),
            "children": np.where(rng.random(n) < 0.05, np.nan, rng.integers(0, 2, n)),
            "babies": 0,
            "stays_in_weekend_nights": rng.integers(0, 3, n),
            "stays_in_week_nights": rng.integers(0, 6, n),
            "is_repeated_guest": rng.integers(0, 2, n),
            "previous_bookings_not_canceled": rng.integers(0, 3, n),
            "previous_cancellations": rng.integers(0, 2, n),
            "adr": rng.uniform(40, 200, n),
            "days_to_arrival": days_to_arrival,
            "days_since_booking": rng.integers(1, 200, n),
            "arrival_month": rng.integers(1, 13, n),
            "arrival_weekday": rng.integers(0, 7, n),
            "snapshot_weekday": rng.integers(0, 7, n),
            "label": (rng.random(n) < sigmoid(risk.astype(np.float64))).astype(int),
        }
    )
    frame["lead_time"] = frame["days_to_arrival"] + frame["days_since_booking"]
    return frame


class FeatureContractTests(unittest.TestCase):
    def test_every_feature_set_passes_the_contract(self) -> None:
        for features in FEATURE_SETS.values():
            check_contract(features)
            check_contract(linear_features(features))
            self.assertFalse(set(features) & FORBIDDEN)

    def test_outcome_and_unrestorable_fields_are_rejected(self) -> None:
        for name in ("is_canceled", "reservation_status_date", "country", "booking_changes"):
            with self.assertRaises(ValueError):
                check_contract([*FEATURE_SETS["full"], name])

    def test_row_index_and_undeclared_columns_are_rejected(self) -> None:
        for name in ("booking_idx", "duplicate", "arrival_date_year", "nights"):
            with self.assertRaises(ValueError):
                check_contract(["hotel", name])

    def test_linear_model_drops_lead_time_only(self) -> None:
        full = FEATURE_SETS["full"]
        self.assertEqual(set(full) - set(linear_features(full)), {"lead_time"})

    def test_models_refuse_test_period_snapshots(self) -> None:
        with self.assertRaises(ValueError):
            model_frame(pd.DataFrame(), TEST_START)

    def test_add_features_follows_the_data_dictionary(self) -> None:
        bookings = pd.DataFrame(
            {
                "hotel": "City Hotel",
                "arrival_date": pd.to_datetime(["2016-05-10"] * 3),
                "booking_date": pd.to_datetime(["2016-04-01", "2016-04-01", "2016-04-02"]),
                "agent": [9.0, 9.0, np.nan],
                "company": np.nan,
                "market_segment": "Groups",
                "distribution_channel": "TA/TO",
                "reserved_room_type": "A",
                "meal": ["Undefined", "BB", "SC"],
                "adults": 2,
                "children": [0.0, np.nan, 1.0],
                "babies": 0,
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2,
                "is_repeated_guest": 0,
                "previous_bookings_not_canceled": 0,
                "previous_cancellations": 0,
                "adr": [-6.38, 0.0, 95.0],
                "lead_time": [39, 39, 38],
            },
            index=[10, 11, 12],
        )
        snaps = pd.DataFrame(
            {
                "booking_idx": [10, 11, 12],
                "snapshot_date": pd.to_datetime(["2016-05-03"] * 3),
            }
        )
        result = add_features(snaps, bookings)
        self.assertEqual(result["meal"].tolist(), ["SC", "BB", "SC"])
        self.assertEqual(result["agent"].tolist(), ["9", "9", MISSING])
        self.assertTrue(np.isnan(result["adr"].iloc[0]))
        self.assertEqual(result["adr"].iloc[1], 0.0)
        self.assertTrue(np.isnan(result["children"].iloc[1]))
        self.assertEqual(result["batch"].iloc[0], result["batch"].iloc[1])
        self.assertNotEqual(result["batch"].iloc[0], result["batch"].iloc[2])
        self.assertEqual(result["snapshot_weekday"].iloc[0], 1)


class PreprocessorTests(unittest.TestCase):
    def test_support_is_counted_in_bookings_and_unseen_values_become_other(self) -> None:
        train = pd.DataFrame(
            {
                "booking_idx": [*range(MIN_SUPPORT), *[999] * MIN_SUPPORT],
                "agent": ["9"] * MIN_SUPPORT + ["240"] * MIN_SUPPORT,
                "adr": np.linspace(0, 100, 2 * MIN_SUPPORT),
            }
        )
        preprocessor = Preprocessor.fit(train, ["agent", "adr"])
        self.assertEqual(preprocessor.vocabulary["agent"], ("9",))
        scored = preprocessor.transform(
            pd.DataFrame({"agent": ["9", "240", "77"], "adr": [10.0, 5000.0, np.nan]})
        )
        self.assertEqual(scored["agent"].tolist(), ["9", OTHER, OTHER])
        self.assertLessEqual(scored["adr"].iloc[1], 100.0)
        self.assertTrue(np.isnan(scored["adr"].iloc[2]))

    def test_json_round_trip_keeps_the_contract(self) -> None:
        frame = synthetic_snapshots()
        preprocessor = Preprocessor.fit(frame, FEATURE_SETS["full"])
        restored = Preprocessor.from_dict(preprocessor.to_dict())
        self.assertEqual(restored, preprocessor)
        broken = preprocessor.to_dict() | {"features": ["hotel", "country"]}
        with self.assertRaises(ValueError):
            Preprocessor.from_dict(broken)


class ModelTests(unittest.TestCase):
    def test_b2_handles_unseen_categories_and_missing_values(self) -> None:
        frame = synthetic_snapshots()
        model = B2Model.fit(frame, FEATURE_SETS["full"], c=1.0)
        new = frame.head(5).assign(market_segment="Aviation", children=np.nan)
        self.assertTrue(np.isfinite(model.raw(new)).all())
        self.assertNotIn("lead_time", model.preprocessor.features)

    def test_exported_b2_reproduces_sklearn_and_survives_save_and_load(self) -> None:
        frame = synthetic_snapshots()
        frame.loc[:20, "adr"] = np.nan
        preprocessor, pipeline = fit_b2_pipeline(frame, FEATURE_SETS["full"], c=1.0)
        new = frame.copy()
        new.loc[:30, "market_segment"] = "Aviation"
        new.loc[:30, "children"] = np.nan
        inputs = _linear_inputs(preprocessor.transform(new))
        np.testing.assert_allclose(
            linear_raw(export_linear(pipeline), inputs), pipeline.decision_function(inputs)
        )
        model = B2Model.fit(frame, FEATURE_SETS["full"], c=1.0)
        with tempfile.TemporaryDirectory() as folder:
            model.save(Path(folder))
            restored = B2Model.load(Path(folder))
        np.testing.assert_array_equal(restored.raw(new), model.raw(new))
        self.assertEqual(model.coefficients()["weight"].abs().idxmax(), 0)

    def test_catboost_is_deterministic_and_survives_save_and_load(self) -> None:
        frame = synthetic_snapshots()
        params = {"depth": 3.0, "learning_rate": 0.1, "l2_leaf_reg": 3.0}
        first = CatBoostModel.fit(frame, FEATURE_SETS["full"], params, trees=20)
        second = CatBoostModel.fit(frame, FEATURE_SETS["full"], params, trees=20, thread_count=1)
        np.testing.assert_array_equal(first.raw(frame), second.raw(frame))
        with tempfile.TemporaryDirectory() as folder:
            first.save(Path(folder))
            restored = CatBoostModel.load(Path(folder))
        np.testing.assert_allclose(restored.raw(frame), first.raw(frame))
        self.assertEqual(restored.preprocessor, first.preprocessor)
        self.assertFalse(set(first.booster.feature_names_) & FORBIDDEN)

    def test_fixed_size_refit_reproduces_the_early_stopped_model(self) -> None:
        frame = synthetic_snapshots(1200)
        train, tune = frame[frame["booking_idx"] < 300], frame[frame["booking_idx"] >= 300]
        params = {"depth": 3.0, "learning_rate": 0.1, "l2_leaf_reg": 3.0}
        stopped = CatBoostModel.fit(train, FEATURE_SETS["full"], params, tune=tune)
        refit = CatBoostModel.fit(train, FEATURE_SETS["full"], params, trees=stopped.iterations)
        self.assertEqual(refit.iterations, stopped.iterations)
        np.testing.assert_array_equal(refit.raw(tune), stopped.raw(tune))
        other_seed = CatBoostModel.fit(train, FEATURE_SETS["full"], params, trees=5, seed=7)
        self.assertEqual(other_seed.booster.get_params()["random_seed"], 7)

    def test_platt_is_monotone_per_hotel_and_bounded(self) -> None:
        rng = np.random.default_rng(42)
        raw = rng.normal(-2, 1, 2000)
        hotel = pd.Series(np.where(np.arange(2000) % 2 == 0, "City Hotel", "Resort Hotel"))
        shift = np.where(hotel == "City Hotel", 0.0, -1.0)
        label = (rng.random(2000) < sigmoid(raw + shift)).astype(np.float64)
        calibrator = PlattCalibrator.fit(raw, label, hotel)
        probability = calibrator.predict(raw, hotel)
        self.assertTrue(((probability > 0) & (probability < 1)).all())
        for name in ("City Hotel", "Resort Hotel"):
            mask = (hotel == name).to_numpy()
            order = np.argsort(raw[mask])
            self.assertTrue((np.diff(probability[mask][order]) >= 0).all())
        city, resort = (
            calibrator.coefficients["City Hotel"],
            calibrator.coefficients["Resort Hotel"],
        )
        self.assertGreater(city[1], resort[1])
        restored = PlattCalibrator.from_dict(calibrator.to_dict())
        np.testing.assert_allclose(restored.predict(raw, hotel), probability)
        with self.assertRaises(ValueError):
            calibrator.predict(raw[:1], pd.Series(["Unknown Hotel"]))


class EvaluationTests(unittest.TestCase):
    def test_top_k_weights_share_ties_and_match_expected_hits(self) -> None:
        score = np.array([3.0, 2.0, 2.0, 2.0, 1.0])
        label = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
        weights = top_k_weights(score, 2)
        np.testing.assert_allclose(weights, [1, 1 / 3, 1 / 3, 1 / 3, 0])
        self.assertAlmostEqual(weights.sum(), 2.0)
        self.assertAlmostEqual(float(weights @ label), expected_top_k_hits(score, label, 2))

    def test_bootstrap_of_a_model_against_itself_has_zero_gain(self) -> None:
        frame = synthetic_snapshots().assign(score=lambda f: f["days_to_arrival"] * 1.0)
        frame["copy"] = frame["score"]
        result = paired_block_bootstrap(frame, "score", "copy", 5, 7, 200, 42)
        self.assertEqual(result["precision_gain_at_5_low"], 0.0)
        self.assertEqual(result["average_precision_gain_high"], 0.0)
        again = paired_block_bootstrap(frame, "score", "copy", 5, 7, 200, 42)
        self.assertEqual(result, again)
        self.assertLessEqual(result["lift_at_5_low"], result["lift_at_5_high"])


class PilotTests(unittest.TestCase):
    def test_replay_selects_each_booking_once_and_keeps_clusters_in_one_arm(self) -> None:
        frame = synthetic_snapshots(900).assign(
            score=lambda f: f["days_to_arrival"] * 1.0, batch=lambda f: f["booking_idx"] // 4
        )
        selections = replay_policy(frame, "score", per_arm=5, replays=3)
        per_replay = selections.groupby("replay")["booking"]
        self.assertTrue((per_replay.nunique() == per_replay.size()).all())
        daily = selections.groupby(["replay", "snapshot_date", "hotel", "arm"]).size()
        self.assertLessEqual(int(daily.max()), 5)
        arms = selections.groupby(["replay", "cluster"])["arm"].nunique()
        self.assertEqual(int(arms.max()), 1)

    def test_sample_size_matches_the_textbook_formula(self) -> None:
        self.assertAlmostEqual(two_proportion_n(0.10, 0.05), 434.4, delta=0.5)
        self.assertGreater(
            success_probability(1500, 0.12, 0.04), success_probability(300, 0.12, 0.04)
        )
        clustered = required_n(0.12, 0.04, deff=2.0)
        self.assertGreater(clustered, required_n(0.12, 0.04, deff=1.0))
        with self.assertRaises(ValueError):
            required_n(0.07, 0.04)

    def test_power_grows_with_pilot_length_and_detectable_effect_shrinks(self) -> None:
        rows = power_by_duration("test", 0.12, 0.04, 1.5, 20.0, weeks=(2, 8))
        power = [float(row["success_probability"]) for row in rows]
        detectable = [float(row["contact_effect_min_detectable_abs"]) for row in rows]
        self.assertLess(power[0], power[1])
        self.assertGreater(detectable[0], detectable[1])
        self.assertAlmostEqual(
            minimal_detectable_difference(0.1, 1000, 1000, deff=2.0),
            minimal_detectable_difference(0.1, 500, 500),
        )

    def test_design_effect_grows_with_correlated_clusters(self) -> None:
        sizes = np.array([1] * 200)
        hits = np.array([1] * 20 + [0] * 180)
        self.assertAlmostEqual(design_effect(hits, sizes), 200 / 199, places=6)
        grouped = design_effect(np.array([10] * 2 + [0] * 18), np.array([10] * 20))
        self.assertGreater(grouped, 5)


class FinalTestGuardTests(unittest.TestCase):
    def test_test_stays_closed_when_the_valid_gate_failed(self) -> None:
        manifest = {"valid_gate": {"passed": False}}
        with self.assertRaises(SystemExit):
            check_guards(manifest, Path("models"), Path("missing-result-folder"))

    def test_test_is_evaluated_only_once(self) -> None:
        manifest = {"valid_gate": {"passed": True}}
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            check_guards(manifest, Path("models"), Path(folder))


class GateTests(unittest.TestCase):
    def test_gate_compares_with_b1t_and_feeds_the_final_report(self) -> None:
        frame = synthetic_snapshots(1200)
        rng = np.random.default_rng(7)
        signal = frame["label"] * 0.3 + rng.uniform(0, 1, len(frame))
        frame[CATBOOST] = (0.02 + 0.2 * signal / signal.max()).astype(np.float64)
        frame[B1T] = (0.05 + 0.01 * frame["days_to_arrival"] / 14).astype(np.float64)
        label = frame["label"].to_numpy(dtype=np.float64)
        calibrators = {
            name: PlattCalibrator.fit(
                np.log((frame[name] / (1 - frame[name])).to_numpy()), label, frame["hotel"]
            )
            for name in (CATBOOST, B1T)
        }
        table, passed = gate(frame, calibrators, CATBOOST, predictions_ok=True)
        self.assertEqual(table["hotel"].tolist(), ["City Hotel", "Resort Hotel"])
        self.assertTrue(table["precision_pass"].all())
        self.assertTrue((table["lift_at_20_low"] <= table["lift_at_20_high"]).all())
        _, failed = gate(frame, calibrators, CATBOOST, predictions_ok=False)
        self.assertFalse(failed)
        metrics = pd.DataFrame(evaluate(frame, [CATBOOST], [CATBOOST]))
        with tempfile.TemporaryDirectory() as folder:
            write_readme(Path(folder), "abc1234", CATBOOST, passed, table, metrics)
            text = (Path(folder) / "README.md").read_text(encoding="utf-8")
        self.assertIn("abc1234", text)
        self.assertEqual(text.count("| City Hotel |") + text.count("| Resort Hotel |"), 2)


if __name__ == "__main__":
    unittest.main()
