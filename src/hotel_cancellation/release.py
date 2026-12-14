"""Release the model frozen by stage 2 as the serving bundle ``bundles/catboost-v1``.

Nothing is written unless both checks pass:

1. ``models/`` holds the frozen files: the hashes of the preprocessor and the calibrators match
   ``reports/models/manifest.json``;
2. the service reproduces the frozen model. Every day of valid-calibration is exported like a
   morning PMS export (``exports.morning_export``: active bookings, outcome fields dropped), sent
   through the JSON form of the contract and scored by ``scoring.Scorer``. The raw predictions
   of the window's snapshots must give the manifest fingerprint, and the calibrated
   probabilities must equal the stored valid predictions.

The bundle is small and holds no booking-level data, so it is versioned in Git as a simple model
registry; ``models/`` with experiment outputs stays outside Git. The test period is not used.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hotel_cancellation.baselines import CALIBRATION, GAP, TUNE, window
from hotel_cancellation.bundle import BUNDLE_DIR, ModelBundle, default_policy, write_bundle
from hotel_cancellation.data import RAW_PATH, download, load_bookings
from hotel_cancellation.exports import morning_export
from hotel_cancellation.features import model_frame
from hotel_cancellation.models import PlattCalibrator, prediction_fingerprint
from hotel_cancellation.scoring import ListParams, Scorer, bookings_frame, validate_records
from hotel_cancellation.train import CATBOOST, MODEL_DIR, OUTPUT_DIR, sha256

GATE_COLUMNS = (
    "lift_at_20",
    "lift_at_20_low",
    "lift_at_20_high",
    "precision_at_20",
    "precision_at_20_b1t",
    "average_precision",
    "average_precision_b1t",
    "brier_calibrated",
    "brier_b1t_recalibrated",
)


def quality(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Stage 2 criteria per hotel from a gate table."""
    return {
        str(row["hotel"]): {name: round(float(row[name]), 6) for name in GATE_COLUMNS}
        for row in table.to_dict("records")
    }


def release_metadata(manifest: dict[str, Any], results: Path, version: str) -> dict[str, Any]:
    """Provenance, policy and quality of the frozen model for ``bundle.json``."""
    gate = pd.read_csv(results / "tables" / "valid_gate.csv")
    gate = gate[gate["model"].eq(manifest["selected_model"])]
    final = results / "final_test"
    test: dict[str, dict[str, float]] = {}
    commit = None
    if (final / "test_gate.csv").is_file():
        test = quality(pd.read_csv(final / "test_gate.csv"))
        commit = json.loads((final / "manifest.json").read_text(encoding="utf-8"))["commit"]
    windows = manifest["windows"]
    return {
        "version": version,
        "model": manifest["selected_model"],
        "frozen_commit": commit,
        "source_sha256": manifest["source_sha256"],
        "prediction_fingerprint": manifest["frozen"]["raw_valid_calibration_sha256"],
        "features": manifest["features"]["catboost"],
        "categorical": manifest["features"]["catboost_categorical"],
        "params": {
            **manifest["selected"]["catboost"],
            "trees": manifest["selected"]["catboost_iterations"],
            "seed": manifest["seed"],
        },
        "windows": {
            "train": {
                "last_snapshot": windows["train_last_snapshot"],
                "outcomes_known_before": f"{TUNE[0]:%Y-%m-%d}",
            },
            "tune": windows["tune"],
            "calibration": {
                "snapshots": windows["calibration"],
                "outcomes_known_before": f"{CALIBRATION[1] + GAP:%Y-%m-%d}",
            },
        },
        "policy": default_policy(),
        "quality": {"valid_calibration": quality(gate), "test": test},
        "training_versions": manifest["versions"],
    }


def serve_days(
    scorer: Scorer, df: pd.DataFrame, bounds: tuple[pd.Timestamp, pd.Timestamp]
) -> pd.DataFrame:
    """Every morning of a window exported like a PMS export and scored by the service."""
    parts = []
    for day in pd.date_range(*bounds):
        export = morning_export(df, day)
        bookings = validate_records(json.loads(export.to_json(orient="records")))
        result = scorer.score(bookings_frame(bookings), ListParams(day.date(), explain=False))
        part = result.scores[["booking_id", "hotel", "raw", "probability", "risk_group"]]
        parts.append(part.assign(snapshot_date=day))
    served = pd.concat(parts, ignore_index=True)
    served["booking_idx"] = served["booking_id"].astype(np.int64)
    return served


def risk_group_rates(served: pd.DataFrame, labelled: pd.DataFrame) -> dict[str, Any]:
    """Candidates per day and observed loss rate of each risk group, per hotel.

    Only snapshots whose outcome was known after the window (``baselines.window``) count.
    """
    keys = ["booking_idx", "snapshot_date"]
    rows = labelled[[*keys, "label"]].merge(served, on=keys, how="inner", validate="one_to_one")
    days = rows["snapshot_date"].nunique()
    result: dict[str, Any] = {}
    for (hotel, group), part in rows.groupby(["hotel", "risk_group"], sort=True):
        result.setdefault(str(hotel), {})[str(group)] = {
            "per_day": round(len(part) / days, 1),
            "loss_rate": round(float(part["label"].mean()), 4),
            "mean_probability": round(float(part["probability"].mean()), 4),
        }
    return result


def serving_check(bundle: ModelBundle, df: pd.DataFrame, stored: Path) -> dict[str, Any]:
    """Score every valid-calibration morning through the service path and compare."""
    development = model_frame(df, CALIBRATION[1])
    calibration = window(development, *CALIBRATION)
    scorer = Scorer(bundle)
    served = serve_days(scorer, df, CALIBRATION)
    keys = ["booking_idx", "snapshot_date"]
    merged = calibration[keys].merge(served, how="left", on=keys, validate="one_to_one")
    check: dict[str, Any] = {
        "days": served["snapshot_date"].nunique(),
        "window_snapshots": len(calibration),
        "served_candidates": len(served),
        "missing_snapshots": int(merged["raw"].isna().sum()),
        "fingerprint": prediction_fingerprint(merged["raw"].to_numpy(dtype=np.float64)),
        "risk_groups": {
            "tune": risk_group_rates(serve_days(scorer, df, TUNE), window(development, *TUNE)),
            "calibration": risk_group_rates(served, calibration),
        },
    }
    if stored.is_file():
        valid = pd.read_csv(stored, parse_dates=["snapshot_date"])
        valid = valid[valid["window"].eq("calibration")]
        both = merged.merge(valid, on=keys, how="inner", validate="one_to_one")
        difference = (both["probability"] - both[f"{CATBOOST} (калибр.)"]).abs()
        check["compared_probabilities"] = len(both)
        check["max_abs_probability_difference"] = float(difference.max())
    return check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--results", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output", type=Path, default=BUNDLE_DIR)
    parser.add_argument("--force", action="store_true", help="rebuild an existing bundle")
    args = parser.parse_args()
    manifest = json.loads((args.results / "manifest.json").read_text(encoding="utf-8"))
    if manifest["selected_model"] != CATBOOST:
        msg = f"The service serves CatBoost, but stage 2 selected {manifest['selected_model']}"
        raise SystemExit(msg)
    for name, digest in manifest["frozen"]["files_sha256"].items():
        if name != "b2.json" and sha256(args.model_dir / name) != digest:
            msg = f"{args.model_dir / name} is not the frozen file: rerun `make models`"
            raise SystemExit(msg)
    stored = json.loads((args.model_dir / "calibrators.json").read_text(encoding="utf-8"))
    if stored[CATBOOST] != manifest["calibrators"][CATBOOST]:
        raise SystemExit("The stored CatBoost calibrator differs from the manifest")
    if args.output.exists() and not args.force:
        msg = f"{args.output} exists: a released bundle is not overwritten without --force"
        raise SystemExit(msg)
    df = load_bookings(download(args.path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        bundle = write_bundle(
            Path(staging) / args.output.name,
            PlattCalibrator.from_dict(stored[CATBOOST]),
            release_metadata(manifest, args.results, args.output.name),
            source=args.model_dir,
        )
        check = serving_check(bundle, df, args.model_dir / "predictions_valid.csv.gz")
        expected = manifest["frozen"]["raw_valid_calibration_sha256"]
        if check["missing_snapshots"] or check["fingerprint"] != expected:
            msg = f"The service does not reproduce the frozen model: {check}"
            raise SystemExit(msg)
        if check.get("max_abs_probability_difference", 0.0) > 1e-12:
            msg = f"Calibrated probabilities differ from the stored ones: {check}"
            raise SystemExit(msg)
        metadata = json.loads((bundle.path / "bundle.json").read_text(encoding="utf-8"))
        metadata["release_check"] = check
        (bundle.path / "bundle.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        ModelBundle.load(bundle.path)
        if args.output.exists():
            shutil.rmtree(args.output)
        shutil.move(bundle.path, args.output)
    print(
        f"Bundle {args.output} released: {check['window_snapshots']} valid-calibration snapshots "
        f"over {check['days']} mornings reproduced through the service (fingerprint "
        f"{check['fingerprint'][:12]}), max |dp| = "
        f"{check.get('max_abs_probability_difference', float('nan')):.1e}"
    )


if __name__ == "__main__":
    main()
