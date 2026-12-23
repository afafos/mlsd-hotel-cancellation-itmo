"""Stage 2 of the design doc: train and validate B2 and CatBoost against the rule baselines.

Protocol (section 2.3). Every model is fitted on train snapshots whose outcome is known before
01.01.2017. B2's C, CatBoost's hyperparameters, early stopping and the choice between B2 and
CatBoost use only valid-tune (01.01-14.02.2017, outcomes known by 01.03). Per-hotel Platt
calibrators are fitted on valid-calibration (01.03-16.04.2017, outcomes known by 01.05), where
the success criteria are checked. Snapshots are built only up to 16.04.2017, so no metric of the
test period is computed. Booking-level predictions and model files go to the git-ignored
``models/`` folder; reports keep aggregates only.
"""

import argparse
import hashlib
import json
import multiprocessing
import resource
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import catboost
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import (
    AGE_BINS,
    AGE_LABELS,
    B0_NEAREST,
    B0_RANDOM,
    B1_VARIANTS,
    BACKTEST_STARTS,
    CALIBRATION,
    CONSTANT,
    KS,
    TUNE,
    WINDOW_DAYS,
    K,
    evaluate,
    history,
    scored,
    select_alpha,
    window,
)
from hotel_cancellation.data import DATA_SHA256, RAW_PATH, download, load_bookings
from hotel_cancellation.features import (
    CATEGORICAL,
    DISPUTED,
    FEATURE_SETS,
    FORBIDDEN,
    MISSING,
    check_contract,
    model_frame,
)
from hotel_cancellation.metrics import (
    FloatArray,
    average_precision,
    daily_top_k,
    paired_block_bootstrap,
    paired_mean_gain,
    roc_auc,
    summarize_top_k,
    top_k_weights,
)
from hotel_cancellation.models import (
    B2_C_GRID,
    CATBOOST_GRID,
    EARLY_STOPPING_ROUNDS,
    MAX_ITERATIONS,
    SEED,
    B2Model,
    CatBoostModel,
    PlattCalibrator,
    linear_features,
    logit,
    prediction_fingerprint,
    sigmoid,
)
from hotel_cancellation.pilot import (
    PER_ARM,
    plan,
    power_by_duration,
    replay_policy,
    summarize_replays,
)
from hotel_cancellation.report import COLORS, HOTELS, prepare_output, save_figure, save_table

OUTPUT_DIR = Path("reports/models")
MODEL_DIR = Path("models")
SOURCE_DIR = Path(__file__).parent
WINDOWS = {"tune": TUNE, "calibration": CALIBRATION}
B1T = "B1 + дни до заезда"
B2 = "B2: логистическая регрессия"
B2_LEAN = "B2 без спорных полей"
CATBOOST = "CatBoost"
CATBOOST_LEAN = "CatBoost без спорных полей"
CANDIDATES = (B2, CATBOOST)
RULES = [B0_RANDOM, B0_NEAREST, *B1_VARIANTS]
MODELS = [B2, B2_LEAN, CATBOOST, CATBOOST_LEAN]
CALIBRATED = [B1T, B2, CATBOOST, CATBOOST_LEAN]
LIFT_THRESHOLD = 3.0
BOOTSTRAP_SAMPLES = 2000
SCORING_ROWS = 10_000
TIMING_REPEATS = 5
RELIABILITY_BINS = 10
RISK_UP, RISK_DOWN = "#aa394b", "#8a94a3"
OTHER_SEEDS = (1, 2, 3, 4, 5)
Model = B2Model | CatBoostModel


def peak_memory_gb() -> float:
    """Peak resident memory of this process; ru_maxrss is bytes on macOS, kilobytes on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha256() -> str:
    """Hash of the package sources, stable whether or not the tree is committed."""
    digest = hashlib.sha256()
    for path in sorted(SOURCE_DIR.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def hotel_summary(frame: pd.DataFrame, score: FloatArray) -> dict[str, float]:
    """Precision@20, Lift@20 and AP per hotel and their means over hotels."""
    part = frame.assign(candidate=score)
    result: dict[str, float] = {}
    for hotel in HOTELS:
        rows = part[part["hotel"].eq(hotel)]
        summary = summarize_top_k(daily_top_k(rows, "candidate", (K,)), (K,))
        result[f"{hotel}: precision_at_{K}"] = summary[f"precision_at_{K}"]
        result[f"{hotel}: lift_at_{K}"] = summary[f"lift_at_{K}"]
        result[f"{hotel}: average_precision"] = average_precision(
            rows["candidate"].to_numpy(dtype=np.float64), rows["label"].to_numpy(dtype=np.float64)
        )
    for metric in (f"precision_at_{K}", "average_precision"):
        result[f"mean_{metric}"] = float(np.mean([result[f"{h}: {metric}"] for h in HOTELS]))
    return result


def selection_key(row: dict[str, Any]) -> tuple[float, float]:
    """Choice on tune: mean daily Precision@20 of both hotels, then mean AP."""
    return float(row[f"mean_precision_at_{K}"]), float(row["mean_average_precision"])


def select_b2(train: pd.DataFrame, tune: pd.DataFrame) -> tuple[B2Model, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    fitted: dict[float, B2Model] = {}
    for c in B2_C_GRID:
        started = time.perf_counter()
        model = B2Model.fit(train, FEATURE_SETS["full"], c)
        seconds = time.perf_counter() - started
        fitted[c] = model
        row = {"C": c, "fit_seconds": seconds, "lbfgs_iterations": model.n_iter}
        rows.append(row | hotel_summary(tune, model.raw(tune)))
    best = max(rows, key=selection_key)
    grid = pd.DataFrame(rows).assign(selected=lambda t: t["C"].eq(best["C"]))
    return fitted[float(best["C"])], grid


def search_catboost(
    train: pd.DataFrame, tune: pd.DataFrame, max_runs: int
) -> tuple[CatBoostModel, pd.DataFrame]:
    """Grid of at most 30 runs from section 2.3 with early stopping on valid-tune."""
    rows: list[dict[str, Any]] = []
    best: tuple[tuple[float, float], CatBoostModel] | None = None
    for run, params in enumerate(CATBOOST_GRID[:max_runs], start=1):
        started = time.perf_counter()
        model = CatBoostModel.fit(train, FEATURE_SETS["full"], params, tune=tune)
        seconds = time.perf_counter() - started
        row = {"run": run, **params, "iterations": model.iterations, "fit_seconds": seconds}
        row |= hotel_summary(tune, model.raw(tune))
        rows.append(row)
        if best is None or selection_key(row) > best[0]:
            best = (selection_key(row), model)
        print(
            f"  run {run:2d}/{min(max_runs, len(CATBOOST_GRID))} {params} -> "
            f"{model.iterations} trees, {seconds:.0f}s, "
            f"mean P@20 {row[f'mean_precision_at_{K}']:.3f}",
            flush=True,
        )
    if best is None:
        msg = "The CatBoost grid is empty"
        raise ValueError(msg)
    table = pd.DataFrame(rows)
    table["selected"] = [selection_key(row) == best[0] for row in rows]
    table.loc[table["selected"].cumsum().gt(1), "selected"] = False
    return best[1], table


def choose_model(tune: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """One-standard-error rule: CatBoost only if its gain over B2 on tune exceeds one SE.

    Section 2.3 prefers the simpler model when B2 is comparable to CatBoost. The gain is the
    mean over hotels of daily Precision@20; its SE comes from the paired block bootstrap.
    """
    gain = paired_mean_gain(tune, CATBOOST, B2, K, MAIN_HORIZON, BOOTSTRAP_SAMPLES, SEED)
    selected = CATBOOST if gain["gain"] > gain["standard_error"] else B2
    rows = []
    for name in CANDIDATES:
        summary = hotel_summary(tune, tune[name].to_numpy(dtype=np.float64))
        rows.append({"model": name, **summary, "selected": name == selected})
    table = pd.DataFrame(rows)
    for key, value in gain.items():
        table[f"catboost_minus_b2_{key}"] = value
    return selected, table


def fit_gap(train: pd.DataFrame, tune: pd.DataFrame, fitted: dict[str, Model]) -> pd.DataFrame:
    """AP and ROC-AUC in-sample on train against valid-tune: how much each model overfits."""
    rows = []
    for name in CANDIDATES:
        for window_name, frame in (("train", train), ("tune", tune)):
            score = fitted[name].raw(frame)
            for hotel in HOTELS:
                mask = frame["hotel"].eq(hotel).to_numpy()
                label = frame["label"].to_numpy(dtype=np.float64)[mask]
                rows.append(
                    {
                        "model": name,
                        "window": window_name,
                        "hotel": hotel,
                        "snapshots": int(mask.sum()),
                        "positive_rate": float(label.mean()),
                        "average_precision": average_precision(score[mask], label),
                        "roc_auc": roc_auc(pd.Series(score[mask]), pd.Series(label)),
                    }
                )
    return pd.DataFrame(rows)


def score_window(
    train: pd.DataFrame, evaluation: pd.DataFrame, alpha: float, fitted: dict[str, Model]
) -> pd.DataFrame:
    """Rule scores plus raw model probabilities for one evaluation window."""
    result = scored(train, evaluation, alpha)
    for name, model in fitted.items():
        result[name] = sigmoid(model.raw(evaluation))
    return result


def fit_calibrators(frame: pd.DataFrame, names: Sequence[str]) -> dict[str, PlattCalibrator]:
    label = frame["label"].to_numpy(dtype=np.float64)
    return {
        name: PlattCalibrator.fit(
            logit(frame[name].to_numpy(dtype=np.float64)), label, frame["hotel"]
        )
        for name in names
    }


def calibrated(frame: pd.DataFrame, name: str, calibrator: PlattCalibrator) -> FloatArray:
    return calibrator.predict(logit(frame[name].to_numpy(dtype=np.float64)), frame["hotel"])


def brier(probability: FloatArray, label: FloatArray) -> float:
    return float(np.mean((probability - label) ** 2))


def gate(
    frame: pd.DataFrame,
    calibrators: dict[str, PlattCalibrator],
    model_name: str,
    predictions_ok: bool,
) -> tuple[pd.DataFrame, bool]:
    """Criteria of section 2.3 per hotel for one model, with paired block bootstrap intervals.

    ``frame`` holds raw model probabilities and B1+t rates; both are recalibrated by
    ``calibrators`` fitted on valid-calibration before the Brier comparison.
    """
    model = hotel_summary(frame, frame[model_name].to_numpy(dtype=np.float64))
    reference = hotel_summary(frame, frame[B1T].to_numpy(dtype=np.float64))
    rows = []
    for hotel in HOTELS:
        part = frame[frame["hotel"].eq(hotel)]
        label = part["label"].to_numpy(dtype=np.float64)
        interval = paired_block_bootstrap(
            part, model_name, B1T, K, MAIN_HORIZON, BOOTSTRAP_SAMPLES, SEED
        )
        precision = model[f"{hotel}: precision_at_{K}"]
        precision_reference = reference[f"{hotel}: precision_at_{K}"]
        ap = model[f"{hotel}: average_precision"]
        ap_reference = reference[f"{hotel}: average_precision"]
        brier_model = brier(calibrated(part, model_name, calibrators[model_name]), label)
        brier_reference = brier(calibrated(part, B1T, calibrators[B1T]), label)
        lift = model[f"{hotel}: lift_at_{K}"]
        rows.append(
            {
                "model": model_name,
                "hotel": hotel,
                f"lift_at_{K}": lift,
                **{key: value for key, value in interval.items() if key.startswith("lift")},
                "lift_pass": lift >= LIFT_THRESHOLD,
                f"precision_at_{K}": precision,
                f"precision_at_{K}_b1t": precision_reference,
                f"precision_gain_at_{K}": precision - precision_reference,
                **{key: value for key, value in interval.items() if key.startswith("precision")},
                "precision_pass": precision > precision_reference,
                "average_precision": ap,
                "average_precision_b1t": ap_reference,
                "average_precision_gain": ap - ap_reference,
                **{key: value for key, value in interval.items() if key.startswith("average")},
                "average_precision_pass": ap > ap_reference,
                "brier_calibrated": brier_model,
                "brier_b1t_recalibrated": brier_reference,
                "brier_pass": brier_model <= brier_reference,
            }
        )
    table = pd.DataFrame(rows)
    checks = ["lift_pass", "precision_pass", "average_precision_pass", "brier_pass"]
    passed = bool(table[checks].to_numpy().all()) and predictions_ok
    return table, passed


def top_k_weight_column(frame: pd.DataFrame, score: str) -> pd.Series:
    """Probability of every snapshot to enter its daily top-K, ties resolved in expectation."""
    weights = pd.Series(0.0, index=frame.index)
    for _, group in frame.groupby(["hotel", "snapshot_date"], sort=False):
        weights.loc[group.index] = top_k_weights(group[score].to_numpy(dtype=np.float64), K)
    return weights


def lift(frame: pd.DataFrame, score: str) -> float:
    return summarize_top_k(daily_top_k(frame, score, (K,)), (K,))[f"lift_at_{K}"]


def concentration(windows: dict[str, pd.DataFrame], models: Sequence[str]) -> pd.DataFrame:
    """How much of the top-20 hits one booking batch gives, and Lift without the largest loss."""
    rows = []
    for name, frame in windows.items():
        for hotel in HOTELS:
            part = frame[frame["hotel"].eq(hotel)]
            losses = part[part["label"].eq(1)].groupby("batch").size()
            largest = losses.idxmax()
            without = part[part["batch"] != largest]
            for model in models:
                hits = top_k_weight_column(part, model) * part["label"]
                by_batch = hits.groupby(part["batch"]).sum().sort_values(ascending=False)
                rows.append(
                    {
                        "window": name,
                        "hotel": hotel,
                        "model": model,
                        "expected_hits": float(by_batch.sum()),
                        "batches_with_hits": int(by_batch.gt(0).sum()),
                        "largest_batch_share_of_hits": float(by_batch.iloc[0] / by_batch.sum()),
                        "largest_loss_event_share_of_hits": float(
                            by_batch.get(largest, 0.0) / by_batch.sum()
                        ),
                        "top3_batches_share_of_hits": float(
                            by_batch.iloc[:3].sum() / by_batch.sum()
                        ),
                        f"lift_at_{K}": lift(part, model),
                        "largest_loss_event_share_of_positives": float(
                            losses.max() / part["label"].sum()
                        ),
                        f"lift_at_{K}_without_largest_loss_event": lift(without, model),
                    }
                )
    return pd.DataFrame(rows)


def calibration_tables(
    windows: dict[str, pd.DataFrame], calibrators: dict[str, PlattCalibrator], selected: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Brier and mean prediction: raw, Platt fitted on tune (transfer), Platt fitted in-window."""
    tune, evaluation = windows["tune"], windows["calibration"]
    transferred = fit_calibrators(tune, CALIBRATED)
    rows, bins = [], []
    for hotel in HOTELS:
        part = evaluation[evaluation["hotel"].eq(hotel)]
        label = part["label"].to_numpy(dtype=np.float64)
        for name in CALIBRATED:
            variants = {
                "raw": part[name].to_numpy(dtype=np.float64),
                "platt_from_tune": calibrated(part, name, transferred[name]),
                "platt_in_window": calibrated(part, name, calibrators[name]),
            }
            for variant, probability in variants.items():
                rows.append(
                    {
                        "hotel": hotel,
                        "model": name,
                        "probabilities": variant,
                        "observed_rate": float(label.mean()),
                        "mean_prediction": float(probability.mean()),
                        "brier": brier(probability, label),
                    }
                )
                if name != selected:
                    continue
                edges = np.unique(np.quantile(probability, np.linspace(0, 1, RELIABILITY_BINS + 1)))
                codes = np.clip(
                    np.searchsorted(edges, probability, side="right") - 1, 0, len(edges) - 2
                )
                grouped = pd.DataFrame({"bin": codes, "p": probability, "y": label}).groupby("bin")
                table = grouped.agg(
                    snapshots=("y", "size"), mean_prediction=("p", "mean"), observed=("y", "mean")
                )
                bins.append(table.reset_index().assign(hotel=hotel, probabilities=variant))
    return pd.DataFrame(rows), pd.concat(bins, ignore_index=True)


def segment_table(
    frame: pd.DataFrame, model: str, probability: FloatArray, agents: Sequence[str]
) -> pd.DataFrame:
    """Calibrated risk against the observed rate on valid-calibration by segment and hotel."""
    known = set(agents)
    part = frame.assign(
        probability=probability,
        in_top=top_k_weight_column(frame, model),
        arrival_bin=pd.cut(frame["days_to_arrival"], (0, 3, 7, MAIN_HORIZON)).astype(str),
        age_bin=pd.cut(frame["days_since_booking"], AGE_BINS, labels=AGE_LABELS).astype(str),
        snapshot_month=frame["snapshot_date"].dt.strftime("%Y-%m"),
        agent_group=np.where(
            frame["agent"].eq(MISSING),
            "без агента",
            np.where(frame["agent"].isin(known), "известный агент", "редкий или новый агент"),
        ),
    )
    rows = []
    for field, title in (
        ("arrival_bin", "дни до заезда"),
        ("age_bin", "возраст брони, дней"),
        ("market_segment", "market_segment"),
        ("snapshot_month", "месяц снимка"),
        ("agent_group", "агент"),
    ):
        for (hotel, value), group in part.groupby(["hotel", field], sort=True):
            top = part.loc[part["hotel"] == hotel, "in_top"].sum()
            rows.append(
                {
                    "model": model,
                    "hotel": hotel,
                    "segment": title,
                    "value": value,
                    "snapshots": len(group),
                    "bookings": group["booking_idx"].nunique(),
                    "observed_rate": group["label"].mean(),
                    "mean_prediction": group["probability"].mean(),
                    "share_of_top20": group["in_top"].sum() / top,
                    "precision_in_top20": (group["in_top"] * group["label"]).sum()
                    / max(group["in_top"].sum(), 1e-12),
                }
            )
    return pd.DataFrame(rows)


def feature_importance(model: CatBoostModel, frame: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value of each CatBoost feature on valid-calibration, in log-odds."""
    shap = np.asarray(
        model.booster.get_feature_importance(data=model.pool(frame), type="ShapValues"),
        dtype=np.float64,
    )
    values = np.abs(shap[:, :-1]).mean(axis=0)
    names = list(model.preprocessor.features)
    groups = [
        "спорные"
        if name in DISPUTED
        else "календарь и возраст"
        if name in ("lead_time", "days_to_arrival", "days_since_booking")
        or name.endswith(("month", "weekday"))
        else "условно доступные"
        for name in names
    ]
    table = pd.DataFrame({"feature": names, "group": groups, "mean_abs_shap": values})
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    return table.sort_values("mean_abs_shap", ascending=False, kind="mergesort")


def seed_sensitivity(
    train: pd.DataFrame,
    tune: pd.DataFrame,
    windows: dict[str, pd.DataFrame],
    catboost_model: CatBoostModel,
) -> pd.DataFrame:
    """The chosen CatBoost configuration refitted with other seeds by the same procedure.

    The model is one random draw: this shows how much tune and calibration metrics move between
    equally valid fits. Seed 42 is the frozen model.
    """
    rows = []
    for seed in (SEED, *OTHER_SEEDS):
        model = (
            catboost_model
            if seed == SEED
            else CatBoostModel.fit(
                train, FEATURE_SETS["full"], catboost_model.params, tune=tune, seed=seed
            )
        )
        row: dict[str, Any] = {"seed": seed, "trees": model.iterations, "frozen": seed == SEED}
        for name, frame in windows.items():
            summary = hotel_summary(frame, model.raw(frame))
            row |= {f"{name}: {key}": value for key, value in summary.items()}
        rows.append(row)
    return pd.DataFrame(rows)


def backtest(
    frame: pd.DataFrame, alpha: float, b2: B2Model, catboost_model: CatBoostModel
) -> pd.DataFrame:
    """Expanding window inside 2016 with the configuration chosen on tune and a fixed size."""
    rows = []
    for first in BACKTEST_STARTS:
        start = pd.Timestamp(first)
        end = start + pd.Timedelta(days=WINDOW_DAYS - 1)
        fit, evaluation = history(frame, start), window(frame, start, end)
        fitted: dict[str, Model] = {
            B2: B2Model.fit(fit, FEATURE_SETS["full"], b2.c),
            CATBOOST: CatBoostModel.fit(
                fit,
                FEATURE_SETS["full"],
                catboost_model.params,
                trees=catboost_model.iterations,
            ),
        }
        result = score_window(fit, evaluation, alpha, fitted)
        for row in evaluate(result, [B0_NEAREST, B1T, B2, CATBOOST], probabilities=[B2, CATBOOST]):
            rows.append(
                {
                    "window": f"{start:%Y-%m-%d}",
                    "first_day": start.date(),
                    "train_snapshots": len(fit),
                    **row,
                }
            )
        print(f"  backtest {start:%Y-%m-%d} done", flush=True)
    return pd.DataFrame(rows)


def duplicate_ablation(
    frame: pd.DataFrame, alpha: float, b2: B2Model, catboost_model: CatBoostModel
) -> pd.DataFrame:
    """Models refitted and evaluated without exact repeats, same configuration as the main run."""
    unique = frame[~frame["duplicate"]]
    fit, tune = history(unique, TUNE[0]), window(unique, *TUNE)
    fitted: dict[str, Model] = {
        B2: B2Model.fit(fit, FEATURE_SETS["full"], b2.c),
        CATBOOST: CatBoostModel.fit(fit, FEATURE_SETS["full"], catboost_model.params, tune=tune),
    }
    rows = []
    for name, bounds in WINDOWS.items():
        result = score_window(fit, window(unique, *bounds), alpha, fitted)
        for row in evaluate(
            result, [B0_RANDOM, B0_NEAREST, B1T, B2, CATBOOST], probabilities=[B2, CATBOOST]
        ):
            rows.append({"window": name, "population": "drop_exact_duplicates", **row})
    return pd.DataFrame(rows)


def pilot_tables(
    windows: dict[str, pd.DataFrame], selected: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replay of the pilot policy on valid, sample size scenarios and power by pilot length.

    Scenarios: offline hit rates of the chosen model in each valid window; a model no better
    than B1+t in the window where the chosen model is weakest; and a stress case where the
    model's offline hit rate halves online while the control keeps its offline rate.
    """
    summaries = []
    for name, frame in windows.items():
        for model in dict.fromkeys((selected, *CANDIDATES, B1T)):
            selections = replay_policy(frame, model)
            summaries.append(summarize_replays(selections).assign(window=name, model_arm_m=model))
    summary = pd.concat(summaries, ignore_index=True)
    both = summary[summary["hotels"].eq("both")]

    def rates(model: str, window_name: str) -> tuple[float, float, float, float]:
        rows = both[both["model_arm_m"].eq(model) & both["window"].eq(window_name)]
        arm_m, arm_c = rows[rows["arm"].eq("M")].iloc[0], rows[rows["arm"].eq("C")].iloc[0]
        deff = max(float(arm_m["design_effect"]), float(arm_c["design_effect"]))
        per_day = min(float(arm_m["selected_per_day"]), float(arm_c["selected_per_day"]))
        return float(arm_m["hit_rate"]), float(arm_c["hit_rate"]), deff, per_day

    ratios = {name: rates(selected, name)[0] / rates(selected, name)[1] for name in windows}
    worst = min(ratios, key=lambda name: ratios[name])
    deff_max = max(rates(model, name)[2] for model in (selected, B1T) for name in windows)
    scenarios = {
        f"{selected}, valid-tune": rates(selected, "tune"),
        f"{selected}, valid-calibration": rates(selected, "calibration"),
        f"модель на уровне B1+t, окно {worst}": rates(B1T, worst),
    }
    p_model, p_control, _, per_day = rates(selected, worst)
    scenarios["стресс: офлайн hit rate модели / 2"] = (p_model / 2, p_control, deff_max, per_day)
    plans, power = [], []
    for scenario, (p_model, p_control, deff, per_day) in scenarios.items():
        power += power_by_duration(scenario, p_model, p_control, deff, per_day)
        try:
            plans.append(plan(scenario, p_model, p_control, deff, per_day).as_row())
        except ValueError:
            plans.append(
                {
                    "scenario": scenario,
                    "p_model": p_model,
                    "p_control": p_control,
                    "ratio": p_model / p_control,
                    "design_effect": deff,
                    "selected_per_day_per_arm": per_day,
                }
            )
    return summary, pd.DataFrame(plans), pd.DataFrame(power)


def refit_probe(
    path: str, kind: str, params: dict[str, float], iterations: int, threads: int
) -> dict[str, float]:
    """A monthly refit as its own process: load data, rebuild snapshots, fit one model.

    Run in a fresh process, so the peak memory belongs to this job only.
    """
    started = time.perf_counter()
    frame = model_frame(load_bookings(Path(path)), CALIBRATION[1])
    train = history(frame, TUNE[0])
    prepared = time.perf_counter()
    if kind == "catboost":
        CatBoostModel.fit(
            train, FEATURE_SETS["full"], params, trees=iterations, thread_count=threads
        )
    else:
        B2Model.fit(train, FEATURE_SETS["full"], params["C"])
    return {
        "prepare_seconds": prepared - started,
        "seconds": time.perf_counter() - prepared,
        "peak_memory_gb": peak_memory_gb(),
    }


def compute_costs(
    path: Path,
    evaluation: pd.DataFrame,
    fitted: dict[str, Model],
    calibrators: dict[str, PlattCalibrator],
    files: dict[str, Path],
) -> pd.DataFrame:
    """Cost of a monthly refit and of daily scoring for the pilot sizing (section 3.3)."""
    catboost_model, b2 = fitted[CATBOOST], fitted[B2]
    assert isinstance(catboost_model, CatBoostModel)
    assert isinstance(b2, B2Model)
    probes = {
        (CATBOOST, 2): ("catboost", catboost_model.params, catboost_model.iterations, 2),
        (CATBOOST, -1): ("catboost", catboost_model.params, catboost_model.iterations, -1),
        (B2, 1): ("b2", {"C": b2.c}, 0, 1),
    }
    rows = []
    context = multiprocessing.get_context("spawn")
    for (name, threads), (kind, params, iterations, workers) in probes.items():
        with context.Pool(1) as pool:
            result = pool.apply(refit_probe, (str(path), kind, params, iterations, workers))
        rows.append({"model": name, "job": "refit", "threads": threads, **result})
    sample = evaluation.sample(SCORING_ROWS, random_state=SEED)
    for name in CANDIDATES:
        model = fitted[name]
        for threads in (1, 2) if name == CATBOOST else (1,):
            timings = []
            for _ in range(TIMING_REPEATS):
                started = time.perf_counter()
                raw = (
                    model.raw(sample, thread_count=threads)
                    if isinstance(model, CatBoostModel)
                    else model.raw(sample)
                )
                calibrators[name].predict(raw, sample["hotel"])
                timings.append(time.perf_counter() - started)
            rows.append(
                {
                    "model": name,
                    "job": f"score_{SCORING_ROWS}_rows",
                    "threads": threads,
                    "seconds": float(np.median(timings)),
                }
            )
    table = pd.DataFrame(rows)
    table["model_file_mb"] = table["model"].map(
        {name: path.stat().st_size / 1e6 for name, path in files.items()}
    )
    return table


def plot_lift(backtest_table: pd.DataFrame, metrics: pd.DataFrame, output: Path) -> None:
    """Lift@20 of rules and models in every window; points sit in the middle of each window."""
    models = [B0_NEAREST, B1T, B2, CATBOOST]
    protocol = metrics[metrics["model"].isin(models)].copy()
    protocol["middle"] = protocol["window"].map(
        {name: start + (end - start) / 2 for name, (start, end) in WINDOWS.items()}
    )
    rolling = backtest_table.assign(
        middle=pd.to_datetime(backtest_table["first_day"]) + pd.Timedelta(days=WINDOW_DAYS // 2)
    )
    combined = pd.concat([rolling, protocol], ignore_index=True)
    styles = {
        B0_NEAREST: ("#8a94a3", "s", "--"),
        B1T: (COLORS[1], "D", "-"),
        B2: ("#54a47b", "^", "-"),
        CATBOOST: (COLORS[0], "o", "-"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout="constrained")
    for ax, hotel in zip(axes, HOTELS, strict=True):
        part = combined[combined["hotel"].eq(hotel)]
        for model, (color, marker, line) in styles.items():
            series = part[part["model"].eq(model)].sort_values("middle")
            ax.plot(
                series["middle"],
                series[f"lift_at_{K}"],
                color=color,
                marker=marker,
                linestyle=line,
                label=model,
            )
        ax.axhline(1, color="#4b5563", linewidth=1, label="Случайный порядок: Lift = 1")
        ax.axhline(3, color="#aa394b", linewidth=1, linestyle="--", label="Критерий MVP: Lift = 3")
        ax.axvspan(TUNE[0], CALIBRATION[1], color="#a1acba", alpha=0.18)
        ax.set(
            title=hotel, xlabel="Середина 45-дневного окна; серым — valid 2017", ylabel="Lift@20"
        )
        ax.tick_params(axis="x", rotation=30)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8)
    save_figure(fig, output, "01_lift_by_window")


def plot_precision_curve(windows: dict[str, pd.DataFrame], output: Path) -> None:
    """Precision@K over the budget K on both valid windows."""
    evaluation = pd.concat(windows.values())
    ks = (5, 10, 15, 20, 30, 40, 50, 75, 100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout="constrained")
    for ax, hotel in zip(axes, HOTELS, strict=True):
        part = evaluation[evaluation["hotel"].eq(hotel)]
        for model, color in (
            (B0_NEAREST, "#8a94a3"),
            (B1T, COLORS[1]),
            (B2, "#54a47b"),
            (CATBOOST, COLORS[0]),
        ):
            summary = summarize_top_k(daily_top_k(part, model, ks), ks)
            ax.plot(
                ks, [summary[f"precision_at_{k}"] for k in ks], marker="o", color=color, label=model
            )
        base = summarize_top_k(daily_top_k(part, B0_RANDOM, ks), ks)["mean_daily_rate"]
        ax.axhline(base, color="#4b5563", linewidth=1, label="Случайный порядок")
        ax.axhline(3 * base, color="#aa394b", linewidth=1, linestyle="--", label="Lift = 3")
        ax.axvline(K, color="#4b5563", linewidth=0.8, linestyle=":")
        ax.set(title=hotel, xlabel="Бюджет K, броней в день", ylabel="Precision@K")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8)
    save_figure(fig, output, "02_precision_at_k")


def plot_reliability(bins: pd.DataFrame, selected: str, output: Path) -> None:
    titles = {
        "raw": f"{selected} без калибровки",
        "platt_from_tune": "Platt, обученный на tune",
        "platt_in_window": "Platt, обученный на calibration",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, hotel in zip(axes, HOTELS, strict=True):
        part = bins[bins["hotel"].eq(hotel)]
        top = float(part[["mean_prediction", "observed"]].to_numpy().max()) * 1.05
        ax.plot([0, top], [0, top], color="#4b5563", linewidth=1, label="Идеальная калибровка")
        for (variant, title), color in zip(
            titles.items(), ("#8a94a3", COLORS[1], COLORS[0]), strict=True
        ):
            series = part[part["probabilities"].eq(variant)]
            ax.plot(
                series["mean_prediction"], series["observed"], marker="o", color=color, label=title
            )
        ax.set(
            title=f"{hotel}: valid-calibration, децили прогноза",
            xlabel="Средняя вероятность в дециле",
            ylabel="Доля будущих потерь",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8)
    save_figure(fig, output, "03_calibration")


def plot_importance(shap: pd.DataFrame, coefficients: pd.DataFrame, output: Path) -> None:
    colors = {
        "условно доступные": COLORS[0],
        "календарь и возраст": "#54a47b",
        "спорные": COLORS[1],
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    ordered = shap.iloc[::-1]
    axes[0].barh(
        ordered["feature"],
        ordered["mean_abs_shap"],
        color=[colors[group] for group in ordered["group"]],
    )
    axes[0].set(xlabel="Среднее |SHAP| на valid-calibration, лог-шансы", title="CatBoost")
    handles = [Patch(color=color) for color in colors.values()]
    axes[0].legend(handles, list(colors), fontsize=8, loc="lower right")
    top = coefficients.head(20).iloc[::-1]
    axes[1].barh(
        top["feature"] + ": " + top["value"].astype(str),
        top["weight"],
        color=np.where(top["weight"] > 0, RISK_UP, RISK_DOWN),
    )
    axes[1].axvline(0, color="#4b5563", linewidth=1)
    axes[1].legend(
        [Patch(color=RISK_UP), Patch(color=RISK_DOWN)],
        ["повышает риск", "снижает риск"],
        fontsize=8,
        loc="lower right",
    )
    axes[1].set(
        xlabel="Логарифм шансов: вклад категории или +1 std числа",
        title="B2: 20 крупнейших весов",
    )
    save_figure(fig, output, "04_feature_importance")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument(
        "--max-runs",
        type=int,
        default=len(CATBOOST_GRID),
        help="first N configurations of the CatBoost grid; fewer only for a smoke run",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    output, model_dir = args.output_dir, args.model_dir
    prepare_output(output)
    path = download(args.path)
    frame = model_frame(load_bookings(path), CALIBRATION[1])
    train = history(frame, TUNE[0])
    tune = window(frame, *TUNE)
    alpha, _ = select_alpha(train, tune)

    print("B2: C on valid-tune", flush=True)
    b2, b2_grid = select_b2(train, tune)
    save_table(b2_grid, output, "b2_grid")
    print(f"CatBoost: up to {args.max_runs} runs with early stopping on valid-tune", flush=True)
    search_started = time.perf_counter()
    catboost_model, search = search_catboost(train, tune, args.max_runs)
    search_seconds = time.perf_counter() - search_started
    save_table(search, output, "catboost_search")
    lean = FEATURE_SETS["no_disputed"]
    catboost_lean = CatBoostModel.fit(train, lean, catboost_model.params, tune=tune)
    fitted: dict[str, Model] = {
        B2: b2,
        B2_LEAN: B2Model.fit(train, lean, b2.c),
        CATBOOST: catboost_model,
        CATBOOST_LEAN: catboost_lean,
    }
    windows = {
        name: score_window(train, window(frame, *bounds), alpha, fitted)
        for name, bounds in WINDOWS.items()
    }
    selected, choice = choose_model(windows["tune"])
    save_table(choice, output, "model_choice")
    save_table(fit_gap(train, tune, fitted), output, "fit_gap")
    print(f"Model chosen on valid-tune: {selected}", flush=True)

    calibrators = fit_calibrators(windows["calibration"], CALIBRATED)
    rows = []
    for name, part in windows.items():
        result = evaluate(part, [*RULES, *MODELS, CONSTANT], probabilities=MODELS)
        rows += [{"window": name, **row} for row in result]
    metrics = pd.DataFrame(rows)
    save_table(metrics, output, "model_metrics")

    final = calibrated(windows["calibration"], selected, calibrators[selected])
    predictions_ok = bool(np.isfinite(final).all() and ((final >= 0) & (final <= 1)).all())
    for name in CANDIDATES:
        model = fitted[name]
        check_contract(model.preprocessor.features)
    gates = {
        name: gate(windows["calibration"], calibrators, name, predictions_ok) for name in CANDIDATES
    }
    gate_passed = gates[selected][1]
    gate_table = pd.concat(
        [table.assign(selected=name == selected) for name, (table, _) in gates.items()],
        ignore_index=True,
    )
    save_table(gate_table, output, "valid_gate")
    print(f"Valid-calibration gate passed by {selected}: {gate_passed}", flush=True)

    print("Robustness: backtests, ablations and diagnostics", flush=True)
    backtest_table = backtest(frame, alpha, b2, catboost_model)
    save_table(backtest_table, output, "backtest")
    save_table(duplicate_ablation(frame, alpha, b2, catboost_model), output, "duplicate_ablation")
    save_table(seed_sensitivity(train, tune, windows, catboost_model), output, "seed_sensitivity")
    save_table(concentration(windows, [B1T, *MODELS]), output, "concentration")
    calibration_summary, reliability = calibration_tables(windows, calibrators, selected)
    save_table(calibration_summary, output, "calibration")
    save_table(reliability, output, "reliability")
    agents = fitted[selected].preprocessor.vocabulary.get("agent", ())
    save_table(segment_table(windows["calibration"], selected, final, agents), output, "segments")
    importance = feature_importance(catboost_model, windows["calibration"])
    save_table(importance, output, "feature_importance")
    coefficients = b2.coefficients()
    save_table(coefficients, output, "b2_coefficients")
    replays, plans, power = pilot_tables(windows, selected)
    save_table(replays, output, "pilot_replay")
    save_table(plans, output, "pilot_sample_size")
    save_table(power, output, "pilot_power")

    model_dir.mkdir(parents=True, exist_ok=True)
    catboost_files = catboost_model.save(model_dir)
    b2_file = b2.save(model_dir)
    calibrators_file = model_dir / "calibrators.json"
    calibrators_file.write_text(
        json.dumps({name: calibrators[name].to_dict() for name in CANDIDATES}, indent=2) + "\n",
        encoding="utf-8",
    )
    predictions = pd.concat(
        [
            part[["booking_idx", "hotel", "snapshot_date", "label", B1T, B2, CATBOOST]].assign(
                window=name,
                **{
                    f"{model} (калибр.)": calibrated(part, model, calibrators[model])
                    for model in CANDIDATES
                },
            )
            for name, part in windows.items()
        ]
    )
    predictions.to_csv(model_dir / "predictions_valid.csv.gz", index=False)
    costs = compute_costs(
        path,
        windows["calibration"],
        fitted,
        calibrators,
        {CATBOOST: catboost_files[0], B2: b2_file},
    )
    save_table(costs, output, "compute_costs")

    plot_lift(backtest_table, metrics, output)
    plot_precision_curve(windows, output)
    plot_reliability(reliability, selected, output)
    plot_importance(importance, coefficients, output)

    manifest = {
        "source_sha256": DATA_SHA256,
        "code_sha256": code_sha256(),
        "seed": SEED,
        "horizon_days": MAIN_HORIZON,
        "k": K,
        "ks": list(KS),
        "windows": {
            "train_last_snapshot": f"{TUNE[0] - pd.Timedelta(days=MAIN_HORIZON + 1):%Y-%m-%d}",
            **{
                name: [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"]
                for name, (start, end) in WINDOWS.items()
            },
        },
        "features": {
            "catboost": list(catboost_model.preprocessor.features),
            "catboost_categorical": catboost_model.preprocessor.categorical,
            "b2": list(linear_features(FEATURE_SETS["full"])),
            "disputed": list(DISPUTED),
            "forbidden": sorted(FORBIDDEN),
            "categorical_all": list(CATEGORICAL),
        },
        "selected_model": selected,
        "model_choice_rule": "CatBoost if its tune gain in mean Precision@20 over B2 > 1 SE",
        "selected": {
            "b1_alpha": alpha,
            "b2_c": b2.c,
            "catboost": catboost_model.params,
            "catboost_iterations": catboost_model.iterations,
            "catboost_max_iterations": MAX_ITERATIONS,
            "catboost_early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "catboost_lean_iterations": catboost_lean.iterations,
        },
        "calibrators": {name: calibrators[name].to_dict() for name in CANDIDATES},
        "frozen": {
            "raw_valid_calibration_sha256": prediction_fingerprint(
                fitted[selected].raw(windows["calibration"])
            ),
            "files_sha256": {
                path.name: sha256(path) for path in (catboost_files[1], b2_file, calibrators_file)
            },
        },
        "valid_gate": {
            "passed": gate_passed,
            "model": selected,
            "lift_threshold": LIFT_THRESHOLD,
            "reference": B1T,
            "bootstrap": {"block_days": MAIN_HORIZON, "samples": BOOTSTRAP_SAMPLES, "seed": SEED},
            "predictions_finite_in_0_1": predictions_ok,
        },
        "pilot_replay": {"per_arm_per_hotel_day": PER_ARM},
        "catboost_search_seconds": search_seconds,
        "make_models_peak_memory_gb": peak_memory_gb(),
        "total_seconds": time.perf_counter() - started,
        "last_snapshot_day": f"{frame['snapshot_date'].max():%Y-%m-%d}",
        "test_period_scored": False,
        "versions": {
            "python": sys.version.split()[0],
            "catboost": catboost.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        f"Model artifacts ready: {output}, {model_dir} "
        f"(selected {selected}, gate passed: {gate_passed}, "
        f"{time.perf_counter() - started:.0f}s)"
    )


if __name__ == "__main__":
    main()
