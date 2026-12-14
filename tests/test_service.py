"""Scoring service: parity with the training path, the input contract, list rules, the bundle
and the REST API. Synthetic bookings only; the committed bundle is checked without the dataset.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from hotel_cancellation.api import Settings, create_app
from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import with_rule_attributes
from hotel_cancellation.bundle import (
    BUNDLE_DIR,
    BundleError,
    ModelBundle,
    default_policy,
    write_bundle,
)
from hotel_cancellation.exports import morning_export, request_payload
from hotel_cancellation.features import FEATURE_SETS, add_features
from hotel_cancellation.models import CatBoostModel, PlattCalibrator, logit, sigmoid
from hotel_cancellation.scoring import (
    INPUT_FIELDS,
    MAX_BOOKINGS,
    MAX_NIGHTS,
    STALE_EXPORT_DAYS,
    InputError,
    ListParams,
    ScoredLists,
    Scorer,
    bookings_frame,
    ignored_fields,
    list_table,
    read_export,
    score_table,
    validate_records,
)
from hotel_cancellation.scoring import main as score_cli
from hotel_cancellation.snapshots import build_snapshots
from hotel_cancellation.train import CATBOOST, OUTPUT_DIR

CALIBRATOR = PlattCalibrator({"City Hotel": (1.1, -0.3), "Resort Hotel": (0.9, 0.2)})
DAYS = (pd.Timestamp("2016-04-10"), pd.Timestamp("2016-05-01"), pd.Timestamp("2016-05-20"))


def synthetic_bookings(n: int = 1500, seed: int = 3) -> pd.DataFrame:
    """Bookings in the layout of ``data.load_bookings``, with final statuses."""
    rng = np.random.default_rng(seed)
    arrival = pd.Series(pd.Timestamp("2016-03-01") + pd.to_timedelta(rng.integers(0, 90, n), "D"))
    lead = rng.integers(0, 120, n)
    canceled = rng.random(n) < 0.35
    days_before = np.minimum(rng.integers(0, 40, n), lead)
    cancel = (arrival - pd.to_timedelta(days_before, "D")).where(canceled)
    weekend, week = rng.integers(0, 3, n), rng.integers(0, 5, n)
    status = cancel.fillna(arrival + pd.to_timedelta(weekend + week, "D"))
    return pd.DataFrame(
        {
            "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
            "is_canceled": canceled.astype(int),
            "lead_time": lead,
            "stays_in_weekend_nights": weekend,
            "stays_in_week_nights": week,
            "adults": rng.integers(1, 4, n),
            "children": np.where(rng.random(n) < 0.05, np.nan, rng.integers(0, 2, n)),
            "babies": rng.integers(0, 2, n),
            "meal": rng.choice(["BB", "HB", "SC", "Undefined"], n),
            "market_segment": rng.choice(["Online TA", "Groups", "Direct"], n),
            "distribution_channel": rng.choice(["TA/TO", "Direct"], n),
            "is_repeated_guest": rng.integers(0, 2, n),
            "previous_cancellations": rng.integers(0, 2, n),
            "previous_bookings_not_canceled": rng.integers(0, 3, n),
            "reserved_room_type": rng.choice(["A", "D"], n),
            "deposit_type": rng.choice(["No Deposit", "Non Refund"], n),
            "agent": rng.choice([9.0, 240.0, np.nan], n),
            "company": np.where(rng.random(n) < 0.1, 40.0, np.nan),
            "customer_type": rng.choice(["Transient", "Contract"], n),
            "adr": rng.uniform(-5, 200, n),
            "reservation_status": np.where(canceled, "Canceled", "Check-Out"),
            "reservation_status_date": status.dt.strftime("%Y-%m-%d"),
            "arrival_date": arrival,
            "booking_date": arrival - pd.to_timedelta(lead, "D"),
            "cancel_date": cancel,
        }
    )


def training_rows(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Snapshots and features exactly as ``make models`` builds them."""
    snaps = build_snapshots(df, MAIN_HORIZON, start=start, end=end)
    return add_features(with_rule_attributes(df, snaps), df)


def export_records(df: pd.DataFrame, day: pd.Timestamp) -> list[dict[str, Any]]:
    """The morning export as a JSON client would send it."""
    records: list[dict[str, Any]] = json.loads(morning_export(df, day).to_json(orient="records"))
    return records


def serve(scorer: Scorer, records: list[dict[str, Any]], **params: Any) -> ScoredLists:
    bookings = validate_records(records)
    return scorer.score(bookings_frame(bookings), ListParams(**params))


def run_cli(*args: str) -> None:
    with patch.object(sys, "argv", ["scoring", *args]), redirect_stdout(io.StringIO()):
        score_cli()


class SyntheticBundleCase(unittest.TestCase):
    folder: ClassVar[tempfile.TemporaryDirectory[str]]
    df: ClassVar[pd.DataFrame]
    model: ClassVar[CatBoostModel]
    bundle: ClassVar[ModelBundle]

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = synthetic_bookings()
        train = training_rows(cls.df, pd.Timestamp("2016-02-01"), pd.Timestamp("2016-05-31"))
        params = {"depth": 3.0, "learning_rate": 0.1, "l2_leaf_reg": 3.0}
        cls.model = CatBoostModel.fit(train, FEATURE_SETS["full"], params, trees=30)
        cls.folder = tempfile.TemporaryDirectory()
        metadata = {
            "version": "test-v1",
            "model": CATBOOST,
            "features": list(cls.model.preprocessor.features),
            "policy": default_policy(),
        }
        bundle_dir = Path(cls.folder.name) / "test-v1"
        cls.bundle = write_bundle(bundle_dir, CALIBRATOR, metadata, model=cls.model)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()


class ParityTests(SyntheticBundleCase):
    def test_service_reproduces_training_features_and_probabilities(self) -> None:
        scorer = Scorer(self.bundle)
        for day in DAYS:
            expected = training_rows(self.df, day, day)
            raw = self.model.raw(expected)
            probability = CALIBRATOR.predict(logit(sigmoid(raw)), expected["hotel"])
            result = serve(scorer, export_records(self.df, day), as_of=day.date(), explain=False)
            served = result.scores.set_index(result.scores["booking_id"].astype(int))
            self.assertEqual(sorted(served.index), sorted(expected["booking_idx"]))
            served = served.loc[expected["booking_idx"]]
            np.testing.assert_array_equal(served["raw"].to_numpy(), raw)
            np.testing.assert_array_equal(served["probability"].to_numpy(), probability)

    def test_committed_bundle_matches_stage_2_and_the_training_path(self) -> None:
        bundle = ModelBundle.load(BUNDLE_DIR)
        manifest = json.loads((OUTPUT_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(bundle.metadata["features"], manifest["features"]["catboost"])
        self.assertEqual(bundle.calibrator.to_dict(), manifest["calibrators"][CATBOOST])
        self.assertEqual(
            bundle.metadata["prediction_fingerprint"],
            manifest["frozen"]["raw_valid_calibration_sha256"],
        )
        day = DAYS[1]
        expected = training_rows(self.df, day, day)
        result = serve(Scorer(bundle), export_records(self.df, day), as_of=day.date())
        served = result.scores.set_index(result.scores["booking_id"].astype(int))
        raw = bundle.model.raw(expected)
        np.testing.assert_array_equal(served.loc[expected["booking_idx"], "raw"].to_numpy(), raw)
        self.assertTrue(result.listed["probability"].between(0, 1).all())


class ListRuleTests(SyntheticBundleCase):
    def test_list_does_not_depend_on_the_row_order_of_the_export(self) -> None:
        records = export_records(self.df, DAYS[1])
        first = serve(Scorer(self.bundle), records, as_of=DAYS[1].date())
        shuffled = [records[i] for i in np.random.default_rng(0).permutation(len(records))]
        second = serve(Scorer(self.bundle), shuffled, as_of=DAYS[1].date())
        pd.testing.assert_frame_equal(list_table(first), list_table(second))

    def test_candidates_follow_the_morning_rule(self) -> None:
        base = export_records(self.df, DAYS[1])[0]
        as_of = date(2016, 5, 1)
        rows = {
            "created_on_list_day": ("2016-05-01", "2016-05-05"),
            "arrives_on_list_day": ("2016-04-20", "2016-05-01"),
            "arrives_tomorrow": ("2016-04-20", "2016-05-02"),
            "arrives_on_day_h": ("2016-04-20", "2016-05-15"),
            "arrives_after_h": ("2016-04-20", "2016-05-16"),
        }
        records = [
            base | {"booking_id": name, "booking_date": created, "arrival_date": arrival}
            for name, (created, arrival) in rows.items()
        ]
        result = serve(Scorer(self.bundle), records, as_of=as_of)
        self.assertEqual(
            sorted(result.scores["booking_id"]), ["arrives_on_day_h", "arrives_tomorrow"]
        )
        self.assertEqual(result.diagnostics["not_created_before_as_of"], 1)
        self.assertEqual(result.diagnostics["arrival_outside_horizon"], 2)
        short = serve(Scorer(self.bundle), records, as_of=as_of, horizon_days=7)
        self.assertEqual(short.scores["booking_id"].tolist(), ["arrives_tomorrow"])

    def test_budget_exclusions_threshold_and_risk_groups(self) -> None:
        records = export_records(self.df, DAYS[1])
        scorer = Scorer(self.bundle)
        result = serve(scorer, records, as_of=DAYS[1].date(), k=5)
        for hotel, part in result.listed.groupby("hotel"):
            self.assertEqual(part["rank"].tolist(), [1, 2, 3, 4, 5], hotel)
        top = result.listed.groupby("hotel")["booking_id"].first()
        excluded = serve(scorer, records, as_of=DAYS[1].date(), k=5, exclude=frozenset(top))
        self.assertFalse(excluded.listed["booking_id"].isin(top).any())
        self.assertEqual(excluded.listed.groupby("hotel")["rank"].min().tolist(), [2, 2])
        self.assertEqual(excluded.diagnostics["excluded_by_request"], 2)
        everything = serve(scorer, records, as_of=DAYS[1].date(), k=200, min_probability=0.2)
        self.assertTrue(everything.listed["probability"].ge(0.2).all())
        self.assertEqual(
            len(everything.listed),
            len(everything.scores) - everything.diagnostics["below_min_probability"],
        )
        high, medium = self.bundle.risk_thresholds
        groups = result.scores.groupby("risk_group")["probability"]
        self.assertGreaterEqual(groups.min().get("high", high), high)
        self.assertLess(groups.max().get("low", 0.0), medium)

    def test_reasons_are_positive_ordered_and_in_words(self) -> None:
        result = serve(Scorer(self.bundle), export_records(self.df, DAYS[1]), as_of=DAYS[1].date())
        self.assertEqual(set(result.reasons), set(result.listed["booking_id"]))
        for items in result.reasons.values():
            self.assertLessEqual(len(items), 3)
            weights = [item.weight for item in items]
            self.assertTrue(all(weight > 0 for weight in weights))
            self.assertEqual(weights, sorted(weights, reverse=True))
            self.assertTrue(all(item.text for item in items))
        self.assertTrue(list_table(result)["reasons"].str.len().gt(0).all())


class ContractTests(SyntheticBundleCase):
    def test_fields_outside_the_contract_are_dropped_and_named(self) -> None:
        records = export_records(self.df, DAYS[1])
        noisy = [row | {"is_canceled": 1, "guest_name": "x"} for row in records]
        bookings = validate_records(noisy)
        self.assertEqual(ignored_fields(bookings), (["guest_name", "is_canceled"], ["is_canceled"]))
        clean = serve(Scorer(self.bundle), records, as_of=DAYS[1].date())
        dirty = serve(Scorer(self.bundle), noisy, as_of=DAYS[1].date())
        pd.testing.assert_frame_equal(clean.scores, dirty.scores)

    def test_invalid_bookings_are_rejected(self) -> None:
        row = export_records(self.df, DAYS[1])[0]
        missing = {key: value for key, value in row.items() if key != "deposit_type"}
        for broken in (
            missing,
            row | {"booking_date": "2017-01-01", "arrival_date": "2016-12-31"},
            row | {"adults": -1},
            row | {"is_repeated_guest": 2},
            row | {"adults": 10**20},
            row | {"agent": 10**400},
            row | {"stays_in_week_nights": MAX_NIGHTS + 1},
            row | {"adr": 1e300},
        ):
            with self.assertRaises(ValidationError):
                validate_records([broken])
        scorer = Scorer(self.bundle)
        for records, params in (
            ([row | {"hotel": "Lisbon Hostel"}], {}),
            ([row, row], {}),
            ([row], {"horizon_days": MAIN_HORIZON + 1}),
        ):
            with self.assertRaises(InputError):
                serve(scorer, records, as_of=DAYS[1].date(), **params)

    def test_export_must_be_the_morning_export_of_as_of(self) -> None:
        created = date(2016, 5, 1)
        row = export_records(self.df, DAYS[1])[0] | {
            "booking_date": f"{created}",
            "arrival_date": "2016-05-20",
        }
        scorer = Scorer(self.bundle)
        for as_of in (created, created + timedelta(days=STALE_EXPORT_DAYS)):
            serve(scorer, [row], as_of=as_of)
        for as_of, message in (
            (created - timedelta(days=1), "created after as_of"),
            (created + timedelta(days=STALE_EXPORT_DAYS + 1), "stale"),
        ):
            with self.assertRaisesRegex(InputError, message):
                serve(scorer, [row], as_of=as_of)

    def test_csv_files_escape_cells_that_start_a_formula(self) -> None:
        row = export_records(self.df, DAYS[1])[0] | {
            "booking_date": "2016-04-28",
            "arrival_date": "2016-05-05",
        }
        ids = ["=1+1", "+1", "-1", "@SUM(A1)", "B-7"]
        result = serve(
            Scorer(self.bundle),
            [row | {"booking_id": booking_id} for booking_id in ids],
            as_of=date(2016, 5, 1),
        )
        self.assertEqual(sorted(result.listed["booking_id"]), sorted(ids))
        escaped = ["'+1", "'-1", "'=1+1", "'@SUM(A1)", "B-7"]
        self.assertEqual(sorted(list_table(result)["booking_id"]), escaped)
        self.assertEqual(sorted(score_table(result)["booking_id"]), escaped)

    def test_csv_export_round_trip(self) -> None:
        export = morning_export(self.df, DAYS[1])
        self.assertEqual(tuple(export.columns), INPUT_FIELDS)
        content = export.to_csv(index=False).replace(",,", ",NULL,").encode()
        frame = bookings_frame(read_export(content))
        self.assertEqual(len(frame), len(export))
        self.assertTrue(frame["company"].isna().any())
        with self.assertRaises(InputError):
            read_export(export.drop(columns="adr").to_csv(index=False).encode())

    def test_export_keeps_only_bookings_active_that_morning(self) -> None:
        day = DAYS[1]
        export = morning_export(self.df, day)
        ids = export["booking_id"].astype(int)
        rows = self.df.loc[ids]
        self.assertTrue(rows["booking_date"].lt(day).all())
        self.assertTrue(rows["arrival_date"].gt(day).all())
        self.assertTrue((rows["cancel_date"].isna() | rows["cancel_date"].ge(day)).all())
        self.assertFalse({"is_canceled", "reservation_status"} & set(export.columns))


class BundleTests(SyntheticBundleCase):
    def copy(self, target: Path) -> Path:
        target.mkdir()
        for file in self.bundle.path.iterdir():
            (target / file.name).write_bytes(file.read_bytes())
        return target

    def test_altered_files_or_metadata_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            altered = self.copy(Path(folder) / "altered")
            calibrator = json.loads((altered / "calibrator.json").read_text(encoding="utf-8"))
            calibrator["City Hotel"]["slope"] = 5.0
            (altered / "calibrator.json").write_text(json.dumps(calibrator), encoding="utf-8")
            with self.assertRaises(BundleError):
                ModelBundle.load(altered)
            renamed = self.copy(Path(folder) / "renamed")
            metadata = json.loads((renamed / "bundle.json").read_text(encoding="utf-8"))
            metadata["features"] = [*metadata["features"][:-1], "country"]
            (renamed / "bundle.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(BundleError):
                ModelBundle.load(renamed)
            with self.assertRaises(BundleError):
                ModelBundle.load(Path(folder) / "missing")


class ApiTests(SyntheticBundleCase):
    def client(self, max_body_bytes: int = 32 * 1024 * 1024) -> TestClient:
        settings = Settings(self.bundle.path, max_body_bytes, "WARNING")
        return TestClient(create_app(settings))

    def test_health_model_card_and_list(self) -> None:
        payload = request_payload(morning_export(self.df, DAYS[1]), f"{DAYS[1]:%Y-%m-%d}", k=7)
        payload["bookings"][0]["guest_phone"] = "+351..."
        with self.client() as client:
            self.assertEqual(client.get("/health").json()["model_version"], "test-v1")
            self.assertEqual(client.get("/v1/model").json()["version"], "test-v1")
            response = client.post("/v1/lists", json=payload, headers={"x-request-id": "r-1"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-request-id"], "r-1")
        self.assertIn("app;dur=", response.headers["server-timing"])
        body = response.json()
        self.assertEqual([item["hotel"] for item in body["lists"]], ["City Hotel", "Resort Hotel"])
        for hotel in body["lists"]:
            probabilities = [item["probability"] for item in hotel["items"]]
            self.assertEqual(len(probabilities), 7)
            self.assertEqual(probabilities, sorted(probabilities, reverse=True))
            self.assertTrue(all(item["reasons"] for item in hotel["items"]))
        self.assertEqual(body["diagnostics"]["ignored_fields"], ["guest_phone"])

    def test_contract_errors_are_short_and_do_not_echo_input(self) -> None:
        payload = request_payload(morning_export(self.df, DAYS[1]), f"{DAYS[1]:%Y-%m-%d}")
        for booking in payload["bookings"]:
            booking["adults"] = "many"
        unknown = payload | {"bookings": [payload["bookings"][0] | {"adults": 1, "hotel": "X"}]}
        with self.client() as client:
            invalid = client.post("/v1/lists", json=payload)
            unsupported = client.post("/v1/lists", json=unknown)
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(len(invalid.json()["errors"]), 20)
        self.assertEqual(invalid.json()["total_errors"], len(payload["bookings"]))
        self.assertNotIn("many", invalid.text)
        self.assertEqual(unsupported.status_code, 422)
        self.assertIn("not supported", unsupported.json()["detail"])

    def test_csv_endpoint_and_body_limit(self) -> None:
        content = morning_export(self.df, DAYS[1]).to_csv(index=False).encode()
        with self.client() as client:
            response = client.post(
                "/v1/lists/csv",
                params={"as_of": f"{DAYS[1]:%Y-%m-%d}", "k": 3},
                content=content,
                headers={"content-type": "text/csv"},
            )
        self.assertEqual(response.status_code, 200)
        table = pd.read_csv(io.StringIO(response.text))
        self.assertEqual(len(table), 6)
        self.assertEqual(response.headers["x-model-version"], "test-v1")
        with self.client(max_body_bytes=1000) as client:
            too_large = client.post(
                "/v1/lists/csv", params={"as_of": f"{DAYS[1]:%Y-%m-%d}"}, content=content
            )
        self.assertEqual(too_large.status_code, 413)

    def test_huge_values_stale_and_oversized_exports_get_422(self) -> None:
        export = morning_export(self.df, DAYS[1])
        payload = request_payload(export, f"{DAYS[1]:%Y-%m-%d}")
        huge = payload | {"bookings": [payload["bookings"][0] | {"agent": 10**400}]}
        stale = payload | {"as_of": f"{DAYS[1] + pd.Timedelta(days=365):%Y-%m-%d}"}
        header, first_row = export.head(1).to_csv(index=False).splitlines(keepends=True)
        with self.client() as client:
            responses = {
                "huge": client.post("/v1/lists", json=huge),
                "stale": client.post("/v1/lists", json=stale),
                "oversized": client.post(
                    "/v1/lists/csv",
                    params={"as_of": f"{DAYS[1]:%Y-%m-%d}"},
                    content=(header + first_row * (MAX_BOOKINGS + 1)).encode(),
                    headers={"content-type": "text/csv"},
                ),
            }
        for name, response in responses.items():
            self.assertEqual(response.status_code, 422, name)
        self.assertEqual(responses["huge"].json()["errors"][0]["type"], "less_than_equal")
        self.assertIn("stale", responses["stale"].json()["detail"])
        self.assertIn(f"more than {MAX_BOOKINGS}", responses["oversized"].json()["detail"])

    def test_contacted_bookings_are_excluded_on_the_csv_paths(self) -> None:
        day = f"{DAYS[1]:%Y-%m-%d}"
        content = morning_export(self.df, DAYS[1]).to_csv(index=False).encode()
        with tempfile.TemporaryDirectory() as folder:
            export, first, second = (Path(folder) / f"{name}.csv" for name in ("e", "1", "2"))
            export.write_bytes(content)
            common = ["--input", str(export), "--as-of", day, "--k", "3"]
            common += ["--bundle", str(self.bundle.path)]
            run_cli(*common, "--output", str(first))
            run_cli(*common, "--output", str(second), "--exclude", str(first))
            contacted = pd.read_csv(first, dtype={"booking_id": str})["booking_id"]
            by_cli = pd.read_csv(second, dtype={"booking_id": str})
        with self.client() as client:
            response = client.post(
                "/v1/lists/csv",
                params={"as_of": day, "k": 3, "exclude_booking_ids": contacted.tolist()},
                content=content,
                headers={"content-type": "text/csv"},
            )
        self.assertEqual(response.status_code, 200)
        by_api = pd.read_csv(io.StringIO(response.text), dtype={"booking_id": str})
        for table in (by_cli, by_api):
            self.assertFalse(table["booking_id"].isin(contacted).any())
            self.assertEqual(table.groupby("hotel")["rank"].min().tolist(), [4, 4])


if __name__ == "__main__":
    unittest.main()
