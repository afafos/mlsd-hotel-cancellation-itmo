"""Checks of the stage 2 and pilot conclusions added after the model was frozen.

Everything runs on train/valid and the 2016 backtests: snapshots are built only up to
16.04.2017, as in ``make models``. The frozen CatBoost is refitted by its own procedure and
checked against the prediction fingerprint in ``reports/models/manifest.json``. The test period
is not touched, and nothing here changes the frozen model or the stage 2 decision.

1. Model choice averaged over seeds: the CatBoost gain over B2 on valid-tune averaged over the
   six seeds of ``seed_sensitivity.csv`` (42 and 1-5), with the paired block bootstrap standard
   error of the one-standard-error rule.
2. Pilot inputs by period: the pilot replay on both valid windows and on the five 2016 backtest
   windows, where CatBoost is refitted on all earlier snapshots by the frozen procedure. Hit
   rates then vary between periods, not only between randomizations.
3. Pilot power by period, pilot length and holdout share, for the former primary rule (x2 on all
   selected bookings) and the revised one (x2 on holdout bookings, plus a significant difference
   on all selected bookings unless the contact effect explains its absence), also with a
   contact effect that differs between the arms.
4. Lift@20 on 14-day blocks, the length of the shadow phase: how often a model that passes the
   stage 2 threshold on a whole window falls below 2 or 3 within two weeks.
5. The daily scoring chain without a service: snapshots and features from the bookings table,
   model, calibration and the daily top-20 for about 10 000 candidates.
"""

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import (
    B0_NEAREST,
    BACKTEST_STARTS,
    CALIBRATION,
    TUNE,
    WINDOW_DAYS,
    K,
    history,
    window,
    with_rule_attributes,
)
from hotel_cancellation.data import DATA_SHA256, RAW_PATH, download, load_bookings
from hotel_cancellation.features import FEATURE_SETS, add_features, model_frame
from hotel_cancellation.metrics import FloatArray, daily_top_k
from hotel_cancellation.models import (
    SEED,
    B2Model,
    CatBoostModel,
    PlattCalibrator,
    prediction_fingerprint,
)
from hotel_cancellation.pilot import (
    ALPHA,
    TARGET_RATIO,
    minimal_detectable_difference,
    replay_policy,
    summarize_replays,
)
from hotel_cancellation.report import HOTELS, save_table
from hotel_cancellation.snapshots import build_snapshots
from hotel_cancellation.train import (
    B1T,
    B2,
    BOOTSTRAP_SAMPLES,
    CATBOOST,
    OTHER_SEEDS,
    SCORING_ROWS,
    TIMING_REPEATS,
    WINDOWS,
    Model,
    code_sha256,
    hotel_summary,
    lift,
    score_window,
)
from hotel_cancellation.train import OUTPUT_DIR as MODELS_DIR

IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

OUTPUT_DIR = MODELS_DIR / "robustness"
FROZEN_MANIFEST = MODELS_DIR / "manifest.json"
SEEDS = (SEED, *OTHER_SEEDS)
WEEKS = (2, 4, 6, 8)
HOLDOUT_SHARES = (0.2, 0.3, 0.4, 0.5)
CONTACT_EFFECTS = (0.0, 0.25, 0.5, 0.75)
CONTACT_SHARES = (0.2, 0.3)
CONTACT_WEEKS = 6
SHADOW_THRESHOLDS = (2.0, 3.0)
LIFT_THRESHOLD = 3.0
POWER_TARGET = 0.8
DRAWS = 20_000
CSV_REPEATS = 3
STRESS = "стресс: hit rate модели / 2"
RULE_LEVEL = "модель на уровне B1+t"
Z_CRITICAL = NormalDist().inv_cdf(1 - ALPHA / 2)


def seed_column(seed: int) -> str:
    """Score column of one CatBoost seed; seed 42 is the frozen model."""
    return CATBOOST if seed == SEED else f"{CATBOOST}, seed {seed}"


def first_value(table: pd.DataFrame, column: str, **equals: object) -> float:
    """``column`` of the first row where every keyword column equals its value."""
    mask = np.ones(len(table), dtype=np.bool_)
    for key, expected in equals.items():
        mask &= table[key].to_numpy() == expected
    return float(table[column].to_numpy(dtype=np.float64)[mask][0])


def daily_precision(frame: pd.DataFrame, score: str, k: int = K) -> pd.DataFrame:
    """Daily Precision@K of ``score``: one row per snapshot day, one column per hotel."""
    columns: dict[str, pd.Series] = {}
    for hotel in HOTELS:
        daily = daily_top_k(frame[frame["hotel"].eq(hotel)], score, (k,))
        budget = np.minimum(float(k), daily["candidates"].to_numpy(dtype=np.float64))
        columns[hotel] = pd.Series(
            daily[f"hits_{k}"].to_numpy(dtype=np.float64) / budget,
            index=pd.DatetimeIndex(daily["snapshot_date"]),
        )
    return pd.DataFrame(columns).sort_index()


def seed_averaged_gain(
    frame: pd.DataFrame,
    models: Sequence[str],
    reference: str,
    k: int = K,
    block_days: int = MAIN_HORIZON,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = SEED,
) -> dict[str, float]:
    """Gain over ``reference`` in daily Precision@K, averaged over ``models`` and hotels.

    With one model this is ``metrics.paired_mean_gain``: circular blocks of days, the same days
    for both hotels, every model and the reference. With several seeds of one configuration the
    daily gain is averaged over seeds before resampling, so the SE describes the averaged rule.
    """
    reference_daily = daily_precision(frame, reference, k)
    reference_precision = reference_daily.to_numpy(dtype=np.float64)
    gains = np.zeros_like(reference_precision)
    for name in models:
        model_daily = daily_precision(frame, name, k).reindex(reference_daily.index)
        gains += model_daily.to_numpy(dtype=np.float64) - reference_precision
    gains /= len(models)
    by_hotel = np.nanmean(gains, axis=0)
    rng = np.random.default_rng(seed)
    n_days, n_blocks = len(gains), -(-len(gains) // block_days)
    draws = np.empty(samples)
    for i in range(samples):
        first = rng.integers(0, n_days, n_blocks)
        picked = ((first[:, None] + np.arange(block_days)) % n_days).ravel()[:n_days]
        draws[i] = np.mean(np.nanmean(gains[picked], axis=0))
    low, high = np.percentile(draws, [2.5, 97.5])
    result = {
        "gain": float(np.mean(by_hotel)),
        "standard_error": float(draws.std(ddof=1)),
        "gain_low": float(low),
        "gain_high": float(high),
    }
    result |= {
        f"{hotel}: gain": float(value) for hotel, value in zip(HOTELS, by_hotel, strict=True)
    }
    return result


def seed_choice(windows: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every seed, B2 and the one-standard-error rule with the gain averaged over seeds."""
    tune = windows["tune"]
    rows: list[dict[str, Any]] = []
    for name, seed in [(B2, None), *((seed_column(seed), seed) for seed in SEEDS)]:
        row: dict[str, Any] = {"model": name, "seed": seed}
        for window_name, frame in windows.items():
            summary = hotel_summary(frame, frame[name].to_numpy(dtype=np.float64))
            row |= {f"{window_name}: {key}": value for key, value in summary.items()}
        if name != B2:
            row |= gain_columns(seed_averaged_gain(tune, [name], B2))
        rows.append(row)
    per_seed = pd.DataFrame(rows[1:])
    metrics = [
        column for column in per_seed.columns if column.startswith(("tune:", "calibration:"))
    ]
    for label, seeds in (("mean of seeds 42, 1-5", SEEDS), ("mean of seeds 1-5", OTHER_SEEDS)):
        names = [seed_column(seed) for seed in seeds]
        chosen = per_seed[per_seed["model"].isin(names)]
        row = {"model": f"{CATBOOST}, {label}", "seed": None}
        row |= {column: float(chosen[column].mean()) for column in metrics}
        row |= gain_columns(seed_averaged_gain(tune, names, B2))
        rows.append(row)
    return pd.DataFrame(rows)


def gain_columns(gain: dict[str, float]) -> dict[str, Any]:
    """Gain over B2 on tune and the decision of the one-standard-error rule."""
    columns: dict[str, Any] = {f"tune gain over B2: {key}": value for key, value in gain.items()}
    columns["catboost_by_one_se_rule"] = gain["gain"] > gain["standard_error"]
    return columns


def backtest_periods(
    frame: pd.DataFrame, alpha: float, params: dict[str, float], trees: int
) -> dict[str, pd.DataFrame]:
    """2016 backtest windows scored by B0, B1 and CatBoost refitted on all earlier snapshots."""
    periods = {}
    for first in BACKTEST_STARTS:
        start = pd.Timestamp(first)
        end = start + pd.Timedelta(days=WINDOW_DAYS - 1)
        fit, evaluation = history(frame, start), window(frame, start, end)
        model = CatBoostModel.fit(fit, FEATURE_SETS["full"], params, trees=trees)
        periods[f"{start:%Y-%m-%d}"] = score_window(fit, evaluation, alpha, {CATBOOST: model})
        print(f"  backtest {start:%Y-%m-%d} scored", flush=True)
    return periods


def pilot_inputs(periods: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Hit rates, design effect and daily selections of the pilot replay in every period.

    Arm M ranks by CatBoost or, for the scenario of a model no better than the rule, by B1+t.
    The design effect is the larger of the two arms, as in ``train.pilot_tables``.
    """
    rows: list[dict[str, Any]] = []
    for name, frame in periods.items():
        for model in (CATBOOST, B1T):
            summary = summarize_replays(replay_policy(frame, model))

            def both(column: str, arm: str, table: pd.DataFrame = summary) -> float:
                return first_value(table, column, hotels="both", arm=arm)

            row: dict[str, Any] = {
                "window": name,
                "model_arm_m": model,
                "days": int(frame["snapshot_date"].nunique()),
                "p_model": both("hit_rate", "M"),
                "p_control": both("hit_rate", "C"),
                "design_effect": max(both("design_effect", "M"), both("design_effect", "C")),
                "selected_per_day": min(
                    both("selected_per_day", "M"), both("selected_per_day", "C")
                ),
            }
            row["ratio"] = row["p_model"] / row["p_control"]
            for hotel in HOTELS:
                p_model = first_value(summary, "hit_rate", hotels=hotel, arm="M")
                p_control = first_value(summary, "hit_rate", hotels=hotel, arm="C")
                row |= {f"{hotel}: p_model": p_model, f"{hotel}: p_control": p_control}
                row[f"{hotel}: ratio"] = p_model / p_control
            rows.append(row)
    return pd.DataFrame(rows)


def significant(hits_model: IntArray, hits_control: IntArray, n: int) -> BoolArray:
    """Two-sided pooled z-test of two proportions with equal sizes ``n``: M above C."""
    pooled = (hits_model + hits_control) / (2 * n)
    error = np.sqrt(pooled * (1 - pooled) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(error > 0, (hits_model - hits_control) / n / error, 0.0)
    return np.asarray(z > Z_CRITICAL, dtype=np.bool_)


def rule_probabilities(
    n_per_arm: int,
    share: float,
    p_model: float,
    p_control: float,
    deff: float = 1.0,
    effect_model: float = 0.0,
    effect_control: float = 0.0,
    ratio: float = TARGET_RATIO,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Chance to meet the former and the revised primary rule of the pilot.

    Selected bookings of each arm split into holdout (``share``) and contacted ones. A contact
    removes the share ``effect`` of the losses among contacted bookings of its arm; holdout
    bookings keep the offline hit rate. Clustering enters through the effective size
    ``n / deff``, as in ``pilot.success_probability``.

    - former: all selected bookings, significant difference and M/C >= ``ratio``;
    - revised: holdout bookings, significant difference and M/C >= ``ratio``; and on all
      selected bookings either a significant difference or, when the contact explains its
      absence, M/C >= 1 with fewer losses among contacted bookings than in holdout;
    - holdout: the holdout part of the revised rule alone.
    """
    rng = np.random.default_rng(seed)
    holdout_n = max(1, round(n_per_arm * share / deff))
    contacted_n = max(1, round(n_per_arm * (1 - share) / deff))
    holdout_m = rng.binomial(holdout_n, p_model, draws)
    holdout_c = rng.binomial(holdout_n, p_control, draws)
    contacted_m = rng.binomial(contacted_n, p_model * (1 - effect_model), draws)
    contacted_c = rng.binomial(contacted_n, p_control * (1 - effect_control), draws)
    all_m, all_c = holdout_m + contacted_m, holdout_c + contacted_c
    holdout = significant(holdout_m, holdout_c, holdout_n) & (holdout_m >= ratio * holdout_c)
    selected = significant(all_m, all_c, holdout_n + contacted_n)
    contact_explains = (all_m >= all_c) & (
        (contacted_m + contacted_c) * holdout_n < (holdout_m + holdout_c) * contacted_n
    )
    return {
        "former": float(np.mean(selected & (all_m >= ratio * all_c))),
        "revised": float(np.mean(holdout & (selected | contact_explains))),
        "holdout": float(np.mean(holdout)),
    }


def scenarios(record: dict[Hashable, Any]) -> dict[str, tuple[float, float]]:
    """Planning scenarios of one period: the model as replayed, halved, or at the rule level."""
    p_model, p_control = float(record["p_model"]), float(record["p_control"])
    if record["model_arm_m"] == CATBOOST:
        return {CATBOOST: (p_model, p_control), STRESS: (p_model / 2, p_control)}
    return {RULE_LEVEL: (p_model, p_control)}


def power_grid(inputs: pd.DataFrame) -> pd.DataFrame:
    """Chance to meet each rule by period, scenario, pilot length and holdout share."""
    rows: list[dict[str, Any]] = []
    for record in inputs.to_dict("records"):
        deff, per_day = float(record["design_effect"]), float(record["selected_per_day"])
        for scenario, (p_model, p_control) in scenarios(record).items():
            for weeks in WEEKS:
                n = round(weeks * 7 * per_day)
                for share in HOLDOUT_SHARES:
                    chances = rule_probabilities(n, share, p_model, p_control, deff)
                    base = (p_model + p_control) / 2
                    detectable = minimal_detectable_difference(
                        base, 2 * n * share, 2 * n * (1 - share), deff
                    )
                    rows.append(
                        {
                            "window": record["window"],
                            "scenario": scenario,
                            "weeks": weeks,
                            "holdout_share": share,
                            "selected_per_arm": n,
                            "holdout_per_arm": round(n * share),
                            "p_model": p_model,
                            "p_control": p_control,
                            "design_effect": deff,
                            **{f"{rule}_rule": value for rule, value in chances.items()},
                            "contact_effect_base_rate": base,
                            "contact_effect_min_detectable_abs": detectable,
                            "contact_effect_min_detectable_rel": detectable / base,
                        }
                    )
    return pd.DataFrame(rows)


def power_summary(grid: pd.DataFrame) -> pd.DataFrame:
    """Mean, minimum and maximum chance over the seven periods and periods with >= 0.8."""
    rows: list[dict[str, Any]] = []
    keys = ["scenario", "weeks", "holdout_share"]
    for (scenario, weeks, share), part in grid.groupby(keys, sort=True):
        row: dict[str, Any] = {
            "scenario": scenario,
            "weeks": weeks,
            "holdout_share": share,
            "periods": len(part),
        }
        for rule in ("former", "revised", "holdout"):
            values = part[f"{rule}_rule"]
            row |= {
                f"{rule}_mean": float(values.mean()),
                f"{rule}_min": float(values.min()),
                f"{rule}_max": float(values.max()),
                f"{rule}_periods_at_target": int(values.ge(POWER_TARGET).sum()),
            }
        valid = part[part["window"].isin(list(WINDOWS))]
        for name, value in zip(valid["window"], valid["revised_rule"], strict=True):
            row[f"revised_{name}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def contact_effect_table(inputs: pd.DataFrame) -> pd.DataFrame:
    """How a contact effect moves M/C on all selected bookings and the chance of each rule.

    The effect is the share of losses a contact removes among contacted bookings: either only
    in arm M (risky bookings are easier to save) or the same relative effect in both arms.
    """
    rows: list[dict[str, Any]] = []
    model_rows = inputs[inputs["model_arm_m"].eq(CATBOOST) & inputs["window"].isin(list(WINDOWS))]
    for record in model_rows.to_dict("records"):
        p_model, p_control = float(record["p_model"]), float(record["p_control"])
        deff = float(record["design_effect"])
        n = round(CONTACT_WEEKS * 7 * float(record["selected_per_day"]))
        offline = p_model / p_control
        for share in CONTACT_SHARES:
            threshold = (1 - TARGET_RATIO / offline) / (1 - share)
            for effect in CONTACT_EFFECTS:
                for where, effect_control in (("только в M", 0.0), ("одинаковый в M и C", effect)):
                    if effect == 0 and effect_control == 0 and where != "только в M":
                        continue
                    kept_model = share + (1 - share) * (1 - effect)
                    kept_control = share + (1 - share) * (1 - effect_control)
                    chances = rule_probabilities(
                        n, share, p_model, p_control, deff, effect, effect_control
                    )
                    rows.append(
                        {
                            "window": record["window"],
                            "weeks": CONTACT_WEEKS,
                            "holdout_share": share,
                            "contact_effect": effect,
                            "effect_in": where,
                            "offline_ratio": offline,
                            "expected_ratio_all_selected": offline * kept_model / kept_control,
                            "expected_ratio_holdout": offline,
                            "effect_in_m_only_that_drops_ratio_to_2": threshold,
                            **{f"{rule}_rule": value for rule, value in chances.items()},
                        }
                    )
    return pd.DataFrame(rows)


def block_lifts(
    periods: dict[str, pd.DataFrame],
    models: Sequence[str] = (CATBOOST, B1T, B0_NEAREST),
    block_days: int = MAIN_HORIZON,
) -> pd.DataFrame:
    """Lift@K on consecutive 14-day blocks of every period and hotel, the shadow phase length.

    Days left after the last full block are dropped. ``window_lift`` is the Lift of the model on
    the whole period in that hotel, the level the stage 2 threshold is checked on.
    """
    rows: list[dict[str, Any]] = []
    for name, frame in periods.items():
        for hotel in HOTELS:
            part = frame[frame["hotel"].eq(hotel)]
            days = np.sort(part["snapshot_date"].unique())
            whole = {model: lift(part, model) for model in models}
            for block in range(len(days) // block_days):
                chosen = days[block * block_days : (block + 1) * block_days]
                rows_in_block = part[part["snapshot_date"].isin(chosen)]
                for model in models:
                    rows.append(
                        {
                            "window": name,
                            "hotel": hotel,
                            "block": block + 1,
                            "first_day": f"{pd.Timestamp(chosen[0]):%Y-%m-%d}",
                            "days": len(chosen),
                            "model": model,
                            f"lift_at_{K}": lift(rows_in_block, model),
                            f"window_lift_at_{K}": whole[model],
                        }
                    )
    return pd.DataFrame(rows)


def block_summary(blocks: pd.DataFrame) -> pd.DataFrame:
    """Share of 14-day blocks below each shadow threshold, by model and whole-period level."""
    rows: list[dict[str, Any]] = []
    value, whole = f"lift_at_{K}", f"window_lift_at_{K}"
    for model, part in blocks.groupby("model", sort=False):
        subsets = {
            "все окна": part,
            "окна, где на всём окне Lift >= 3": part[part[whole].ge(LIFT_THRESHOLD)],
            "окна, где на всём окне Lift < 3": part[part[whole].lt(LIFT_THRESHOLD)],
        }
        for subset, rows_in in subsets.items():
            if rows_in.empty:
                continue
            row: dict[str, Any] = {
                "model": model,
                "windows": subset,
                "blocks": len(rows_in),
                "window_hotel_pairs": int(rows_in.groupby(["window", "hotel"]).ngroups),
                "min_lift": float(rows_in[value].min()),
                "median_lift": float(rows_in[value].median()),
            }
            for threshold in SHADOW_THRESHOLDS:
                row[f"share_below_{threshold:g}"] = float(rows_in[value].lt(threshold).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def median_seconds(job: Callable[[], object], repeats: int) -> float:
    """Median wall time of ``job`` after one warm-up run."""
    job()
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        job()
        timings.append(time.perf_counter() - started)
    return float(np.median(timings))


def scoring_chain(
    path: Path,
    df: pd.DataFrame,
    frame: pd.DataFrame,
    model: CatBoostModel,
    calibrator: PlattCalibrator,
    rows: int = SCORING_ROWS,
) -> dict[str, Any]:
    """Seconds of the daily scoring chain for at least ``rows`` candidates on one thread.

    Timed together: snapshots of the bookings table for consecutive days from the start of
    valid-calibration, rule attributes and model features, CatBoost, Platt and the daily
    top-20 per hotel. Not included: reading the export, schema checks, risk reasons and writing
    the list. Reading the whole public CSV is timed separately as an upper bound for the export.
    """
    per_day = frame[frame["snapshot_date"].ge(CALIBRATION[0])].groupby("snapshot_date").size()
    total = per_day.cumsum()
    last_day = pd.Timestamp(total.index[int(np.searchsorted(total.to_numpy(), rows))])

    def features() -> pd.DataFrame:
        snaps = build_snapshots(df, MAIN_HORIZON, start=CALIBRATION[0], end=last_day)
        return add_features(with_rule_attributes(df, snaps), df)

    def probabilities(table: pd.DataFrame) -> FloatArray:
        return calibrator.predict(model.raw(table, thread_count=1), table["hotel"])

    def chain() -> pd.DataFrame:
        table = features()
        ranked = table.assign(probability=probabilities(table)).sort_values(
            ["hotel", "snapshot_date", "probability"],
            ascending=[True, True, False],
            kind="mergesort",
        )
        return ranked.groupby(["hotel", "snapshot_date"], sort=False).head(K)

    prepared = features()
    return {
        "candidates": len(prepared),
        "days": int(prepared["snapshot_date"].nunique()),
        "first_day": f"{CALIBRATION[0]:%Y-%m-%d}",
        "last_day": f"{last_day:%Y-%m-%d}",
        "threads": 1,
        "chain_seconds": median_seconds(chain, TIMING_REPEATS),
        "features_seconds": median_seconds(features, TIMING_REPEATS),
        "model_and_calibration_seconds": median_seconds(
            lambda: probabilities(prepared), TIMING_REPEATS
        ),
        "read_public_csv_seconds": median_seconds(lambda: load_bookings(path), CSV_REPEATS),
        "public_csv_bookings": len(df),
    }


def reproduction(
    seeds: pd.DataFrame, inputs: pd.DataFrame, periods: dict[str, pd.DataFrame]
) -> dict[str, float]:
    """Largest gaps to the committed stage 2 tables: zero means the same models and replays."""
    tables = MODELS_DIR / "tables"
    committed = pd.read_csv(tables / "seed_sensitivity.csv")
    seed_gap = max(
        abs(
            first_value(seeds, column, model=seed_column(seed))
            - first_value(committed, column, seed=seed)
        )
        for seed in SEEDS
        for column in committed.columns
        if column.startswith(("tune:", "calibration:"))
    )
    choice = pd.read_csv(tables / "model_choice.csv")
    choice_gap = max(
        abs(
            first_value(seeds, f"tune gain over B2: {ours}", model=CATBOOST)
            - first_value(choice, f"catboost_minus_b2_{theirs}")
        )
        for ours, theirs in (("gain", "gain"), ("standard_error", "standard_error"))
    )
    backtest = pd.read_csv(tables / "backtest.csv")
    backtest_gap = 0.0
    for name, frame in periods.items():
        if name in WINDOWS:
            continue
        for hotel in HOTELS:
            part = frame[frame["hotel"].eq(hotel)]
            for model in (CATBOOST, B1T):
                committed_lift = first_value(
                    backtest, f"lift_at_{K}", window=name, hotel=hotel, model=model
                )
                backtest_gap = max(backtest_gap, abs(lift(part, model) - committed_lift))
    replay = pd.read_csv(tables / "pilot_replay.csv")
    replay_gap = 0.0
    for window_name in WINDOWS:
        for model in (CATBOOST, B1T):
            for arm, column in (("M", "p_model"), ("C", "p_control")):
                committed_rate = first_value(
                    replay,
                    "hit_rate",
                    hotels="both",
                    arm=arm,
                    window=window_name,
                    model_arm_m=model,
                )
                ours_rate = first_value(inputs, column, window=window_name, model_arm_m=model)
                replay_gap = max(replay_gap, abs(committed_rate - ours_rate))
    return {
        "seed_sensitivity_max_abs_gap": seed_gap,
        "model_choice_gain_and_se_max_abs_gap": choice_gap,
        "backtest_lift_max_abs_gap": backtest_gap,
        "pilot_replay_hit_rate_max_abs_gap": replay_gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    started = time.perf_counter()
    output = args.output_dir
    (output / "tables").mkdir(parents=True, exist_ok=True)
    frozen = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    selected = frozen["selected"]
    params: dict[str, float] = dict(selected["catboost"])
    trees, alpha = int(selected["catboost_iterations"]), float(selected["b1_alpha"])

    path = download(args.path)
    df = load_bookings(path)
    frame = model_frame(df, CALIBRATION[1])
    train, tune = history(frame, TUNE[0]), window(frame, *TUNE)

    print("Frozen configuration refitted with six seeds, B2 with the frozen C", flush=True)
    b2 = B2Model.fit(train, FEATURE_SETS["full"], float(selected["b2_c"]))
    fitted: dict[str, Model] = {B2: b2}
    refits: dict[int, CatBoostModel] = {}
    for seed in SEEDS:
        refits[seed] = CatBoostModel.fit(train, FEATURE_SETS["full"], params, tune=tune, seed=seed)
        fitted[seed_column(seed)] = refits[seed]
        print(f"  seed {seed}: {refits[seed].iterations} trees", flush=True)
    frozen_model = refits[SEED]
    fingerprint = prediction_fingerprint(frozen_model.raw(window(frame, *CALIBRATION)))
    windows = {
        name: score_window(train, window(frame, *bounds), alpha, fitted)
        for name, bounds in WINDOWS.items()
    }
    seeds = seed_choice(windows)
    save_table(seeds, output, "seed_choice")

    print("Pilot replay by period: five 2016 backtest windows and both valid windows", flush=True)
    periods = backtest_periods(frame, alpha, params, trees) | windows
    inputs = pilot_inputs(periods)
    save_table(inputs, output, "pilot_periods")
    grid = power_grid(inputs)
    save_table(grid, output, "pilot_power_periods")
    save_table(power_summary(grid), output, "pilot_power_summary")
    save_table(contact_effect_table(inputs), output, "contact_effect")

    print("Lift@20 on 14-day blocks", flush=True)
    blocks = block_lifts(periods)
    save_table(blocks, output, "block_lift")
    save_table(block_summary(blocks), output, "block_lift_summary")

    print("Daily scoring chain", flush=True)
    calibrator = PlattCalibrator.from_dict(frozen["calibrators"][CATBOOST])
    chain = scoring_chain(path, df, frame, frozen_model, calibrator)
    save_table(pd.DataFrame([chain]), output, "scoring_chain")

    manifest = {
        "source_sha256": DATA_SHA256,
        "code_sha256": code_sha256(),
        "frozen_manifest_code_sha256": frozen["code_sha256"],
        "frozen_model_reproduced": fingerprint == frozen["frozen"]["raw_valid_calibration_sha256"],
        "reproduction_of_committed_tables": reproduction(seeds, inputs, periods),
        "seeds": list(SEEDS),
        "catboost": params,
        "catboost_iterations": trees,
        "b1_alpha": alpha,
        "b2_c": selected["b2_c"],
        "periods": {
            name: [
                f"{part['snapshot_date'].min():%Y-%m-%d}",
                f"{part['snapshot_date'].max():%Y-%m-%d}",
            ]
            for name, part in periods.items()
        },
        "pilot": {
            "weeks": list(WEEKS),
            "holdout_shares": list(HOLDOUT_SHARES),
            "contact_effects": list(CONTACT_EFFECTS),
            "draws": DRAWS,
            "alpha": ALPHA,
            "target_ratio": TARGET_RATIO,
            "power_target": POWER_TARGET,
        },
        "block_days": MAIN_HORIZON,
        "development_snapshots": len(frame),
        "last_snapshot_day": f"{frame['snapshot_date'].max():%Y-%m-%d}",
        "test_period_scored": False,
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "total_seconds": time.perf_counter() - started,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Robustness checks ready in {output} ({manifest['total_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
