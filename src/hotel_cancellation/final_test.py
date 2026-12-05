"""One-shot evaluation of the frozen CatBoost on the test period (stage 2 of the design doc).

The command opens the test only if every guard passes:

1. the valid-calibration gate recorded by ``make models`` passed;
2. tracked files have no uncommitted changes, so features, model, calibrator, H, K and the
   policy are frozen by the commit recorded in the result;
3. the code and the model behave exactly as when the manifest was written: the hash of the
   package sources, the fingerprint of the chosen model's predictions on valid-calibration and
   the hashes of the stored preprocessor, B2 coefficients and calibrators match;
4. there is no earlier test result: the test is evaluated once.

The result is published whatever it is, in ``reports/models/final_test/``.
"""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hotel_cancellation.audit import MAIN_HORIZON, SPLITS
from hotel_cancellation.baselines import (
    B0_NEAREST,
    B0_RANDOM,
    CALIBRATION,
    TUNE,
    K,
    evaluate,
    history,
    scored,
    window,
    with_rule_attributes,
)
from hotel_cancellation.data import RAW_PATH, download, load_bookings
from hotel_cancellation.features import add_features, model_frame
from hotel_cancellation.models import (
    B2Model,
    CatBoostModel,
    PlattCalibrator,
    logit,
    prediction_fingerprint,
    sigmoid,
)
from hotel_cancellation.snapshots import build_snapshots
from hotel_cancellation.train import (
    B1T,
    B2,
    MODEL_DIR,
    OUTPUT_DIR,
    Model,
    code_sha256,
    gate,
    sha256,
)

RESULT_DIR = OUTPUT_DIR / "final_test"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def check_guards(manifest: dict[str, Any], model_dir: Path, result_dir: Path) -> str:
    """Return the frozen commit or stop with the reason the test must stay closed."""
    if not manifest["valid_gate"]["passed"]:
        msg = "The valid-calibration gate failed: the test stays closed, iterate on train/valid"
        raise SystemExit(msg)
    if result_dir.exists():
        msg = f"{result_dir} exists: the test is evaluated once, a new holdout is needed"
        raise SystemExit(msg)
    if git("status", "--porcelain", "--untracked-files=no"):
        msg = "Commit the frozen model, reports and code first: tracked files have changes"
        raise SystemExit(msg)
    if code_sha256() != manifest["code_sha256"]:
        msg = "The package code changed after `make models`: retrain, commit, then evaluate"
        raise SystemExit(msg)
    for name, digest in manifest["frozen"]["files_sha256"].items():
        if sha256(model_dir / name) != digest:
            msg = f"{model_dir / name} differs from the manifest: rebuild it with `make models`"
            raise SystemExit(msg)
    return git("rev-parse", "HEAD")


def test_period_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Test snapshots with the same attributes and features as the development windows."""
    start, end = SPLITS["test"]
    snaps = build_snapshots(df, MAIN_HORIZON, start=start, end=end)
    return add_features(with_rule_attributes(df, snaps), df)


def write_readme(
    result_dir: Path,
    commit: str,
    selected: str,
    passed: bool,
    gate_table: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    """Short generated summary; interpretation belongs to the design doc."""
    first, last = (f"{day:%Y-%m-%d}" for day in SPLITS["test"])
    rates = metrics[metrics["model"].eq(selected)].set_index("hotel")["mean_daily_rate"]
    lines = [
        f"# Final test: {selected} vs B1+t",
        "",
        f"Snapshots {first} .. {last}; model, calibrator, H, K and policy frozen by `{commit}`.",
        "Generated once by `make final-test`; published whatever the outcome.",
        f"Stage 2 criteria passed: **{passed}**.",
        "",
        "| Hotel | Lift@20 [95% CI] | Precision@20 model / B1+t | AP model / B1+t "
        "| Brier model / B1+t | Mean daily loss rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for values in gate_table.to_dict("records"):
        lines.append(
            f"| {values['hotel']} | {values[f'lift_at_{K}']:.2f} "
            f"[{values[f'lift_at_{K}_low']:.2f}; {values[f'lift_at_{K}_high']:.2f}] "
            f"| {values[f'precision_at_{K}']:.1%} / {values[f'precision_at_{K}_b1t']:.1%} "
            f"| {values['average_precision']:.3f} / {values['average_precision_b1t']:.3f} "
            f"| {values['brier_calibrated']:.4f} / {values['brier_b1t_recalibrated']:.4f} "
            f"| {rates[values['hotel']]:.1%} |"
        )
    lines += [
        "",
        "Tables: [test_gate.csv](test_gate.csv), [test_metrics.csv](test_metrics.csv).",
        "",
    ]
    (result_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    manifest = json.loads((OUTPUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    commit = check_guards(manifest, args.model_dir, RESULT_DIR)

    df = load_bookings(download(args.path))
    development = model_frame(df, CALIBRATION[1])
    train = history(development, TUNE[0])
    calibration = window(development, *CALIBRATION)
    selected = str(manifest["selected_model"])
    model: Model = (
        B2Model.load(args.model_dir) if selected == B2 else CatBoostModel.load(args.model_dir)
    )
    expected = manifest["frozen"]["raw_valid_calibration_sha256"]
    if prediction_fingerprint(model.raw(calibration)) != expected:
        msg = "The model predicts differently from the frozen one: rebuild with `make models`"
        raise SystemExit(msg)
    stored = json.loads((args.model_dir / "calibrators.json").read_text(encoding="utf-8"))
    calibrator = PlattCalibrator.from_dict(stored[selected])
    alpha = float(manifest["selected"]["b1_alpha"])
    reference = scored(train, calibration, alpha)
    rule_calibrator = PlattCalibrator.fit(
        logit(reference[B1T].to_numpy(dtype=np.float64)),
        reference["label"].to_numpy(dtype=np.float64),
        reference["hotel"],
    )

    result = scored(train, test_period_frame(df), alpha)
    result[selected] = sigmoid(model.raw(result))
    probability = calibrator.predict(logit(result[selected].to_numpy()), result["hotel"])
    predictions_ok = bool(np.isfinite(probability).all() and (probability >= 0).all())
    predictions_ok &= bool((probability <= 1).all())
    calibrators = {selected: calibrator, B1T: rule_calibrator}
    gate_table, passed = gate(result, calibrators, selected, predictions_ok)
    models = [B0_RANDOM, B0_NEAREST, B1T, selected]
    rows = [{"population": "keep_all", **row} for row in evaluate(result, models, [selected])]
    unique = result[~result["duplicate"]]
    rows += [
        {"population": "drop_exact_duplicates", **row}
        for row in evaluate(unique, models, [selected])
    ]
    metrics = pd.DataFrame(rows)

    RESULT_DIR.mkdir(parents=True)
    gate_table.to_csv(RESULT_DIR / "test_gate.csv", index=False, float_format="%.8f")
    metrics.to_csv(RESULT_DIR / "test_metrics.csv", index=False, float_format="%.8f")
    summary = {
        "commit": commit,
        "model": selected,
        "test_snapshots": [f"{day:%Y-%m-%d}" for day in SPLITS["test"]],
        "criteria_passed": passed,
        "predictions_finite_in_0_1": predictions_ok,
        "snapshots": len(result),
        "bookings": int(result["booking_idx"].nunique()),
        "model_fingerprint": expected,
    }
    (RESULT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    keep_all = metrics[metrics["population"].eq("keep_all")]
    write_readme(RESULT_DIR, commit, selected, passed, gate_table, keep_all)
    print(f"Test evaluated once on commit {commit}: criteria passed = {passed}")


if __name__ == "__main__":
    main()
