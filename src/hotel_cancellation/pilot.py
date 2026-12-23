"""Offline replay of the pilot selection policy and the sample size of the pilot (section 3).

The replay answers what the pilot can expect from the model and from the current practice
when a booking is selected at most once and arms are randomized by booking batch. It runs on
valid windows only: the offline hit rate is a planning input, not a pilot result.
"""

from dataclasses import dataclass
from math import ceil, sqrt
from statistics import NormalDist
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd

ARMS = ("M", "C")
SEED = 42
PER_ARM = 10
REPLAYS = 50
ALPHA = 0.05
POWER = 0.8
TARGET_RATIO = 2.0
HOLDOUT_SHARE = 0.2


def replay_policy(
    frame: pd.DataFrame,
    score: str,
    per_arm: int = PER_ARM,
    replays: int = REPLAYS,
    cluster: str = "batch",
) -> pd.DataFrame:
    """Selections of the pilot policy on one window, one row per selected booking and replay.

    Every cluster goes to arm M or C with probability 1/2. Each day and hotel, arm M takes the
    ``per_arm`` bookings of its clusters with the highest ``score`` and arm C those with the
    nearest arrival; bookings selected earlier are skipped, ties are broken at random.
    Replay ``r`` uses the seed ``SEED + r``.
    """
    ordered = frame.sort_values(["snapshot_date", "hotel"], kind="mergesort")
    booking = pd.factorize(ordered["booking_idx"])[0]
    clusters = pd.factorize(ordered[cluster])[0]
    risk = ordered[score].to_numpy(dtype=np.float64)
    nearest = ordered["days_to_arrival"].to_numpy(dtype=np.float64)
    label = ordered["label"].to_numpy(dtype=np.int64)
    groups = cast(
        "dict[tuple[pd.Timestamp, str], npt.NDArray[np.int64]]",
        ordered.groupby(["snapshot_date", "hotel"], sort=True).indices,
    )
    records: list[pd.DataFrame] = []
    for replay in range(replays):
        rng = np.random.default_rng(SEED + replay)
        arm_of_cluster = rng.integers(0, 2, clusters.max() + 1)
        arm = arm_of_cluster[clusters]
        tie = rng.random(len(ordered))
        selected = np.zeros(booking.max() + 1, dtype=bool)
        chosen_rows: list[npt.NDArray[np.int64]] = []
        chosen_arms: list[npt.NDArray[np.int64]] = []
        for key in sorted(groups):
            rows = groups[key]
            for code, primary in ((0, -risk), (1, nearest)):
                candidates = rows[(arm[rows] == code) & ~selected[booking[rows]]]
                order = np.lexsort((tie[candidates], primary[candidates]))
                picked = candidates[order[:per_arm]]
                selected[booking[picked]] = True
                chosen_rows.append(picked)
                chosen_arms.append(np.full(len(picked), code))
        rows_taken = np.concatenate(chosen_rows)
        records.append(
            pd.DataFrame(
                {
                    "replay": replay,
                    "hotel": ordered["hotel"].to_numpy()[rows_taken],
                    "snapshot_date": ordered["snapshot_date"].to_numpy()[rows_taken],
                    "arm": np.array(ARMS)[np.concatenate(chosen_arms)],
                    "booking": booking[rows_taken],
                    "cluster": clusters[rows_taken],
                    "label": label[rows_taken],
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def design_effect(hits: npt.NDArray[np.int64], sizes: npt.NDArray[np.int64]) -> float:
    """Variance of a clustered proportion relative to independent draws (ratio estimator)."""
    n, clusters = int(sizes.sum()), len(sizes)
    rate = hits.sum() / n
    if clusters < 2 or rate in (0, 1):
        return 1.0
    clustered = clusters / (clusters - 1) * float(np.sum((hits - rate * sizes) ** 2)) / n**2
    return float(clustered / (rate * (1 - rate) / n))


def summarize_replays(selections: pd.DataFrame) -> pd.DataFrame:
    """Hit rate, daily selections and design effect per hotel and arm, averaged over replays."""
    rows = []
    days = selections.groupby("hotel")["snapshot_date"].nunique()
    for scope in ("City Hotel", "Resort Hotel", "both"):
        part = selections if scope == "both" else selections[selections["hotel"].eq(scope)]
        n_days = int(days.max()) if scope == "both" else int(days[scope])
        for arm in ARMS:
            per_replay = []
            for _, group in part[part["arm"].eq(arm)].groupby("replay"):
                by_cluster = group.groupby("cluster")["label"].agg(["sum", "size"])
                per_replay.append(
                    {
                        "hit_rate": group["label"].mean(),
                        "selected_per_day": len(group) / n_days,
                        "design_effect": design_effect(
                            by_cluster["sum"].to_numpy(), by_cluster["size"].to_numpy()
                        ),
                    }
                )
            stats = pd.DataFrame(per_replay)
            rows.append(
                {
                    "hotels": scope,
                    "arm": arm,
                    "hit_rate": stats["hit_rate"].mean(),
                    "hit_rate_sd_between_replays": stats["hit_rate"].std(),
                    "selected_per_day": stats["selected_per_day"].mean(),
                    "design_effect": stats["design_effect"].mean(),
                }
            )
    return pd.DataFrame(rows)


def two_proportion_n(p1: float, p2: float, alpha: float = ALPHA, power: float = POWER) -> float:
    """Units per arm to tell p1 from p2 with a two-sided z-test, independent units."""
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    mean = (p1 + p2) / 2
    spread = z_alpha * sqrt(2 * mean * (1 - mean)) + z_power * sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return spread**2 / (p1 - p2) ** 2


def success_probability(
    n_per_arm: int,
    p_model: float,
    p_control: float,
    deff: float = 1.0,
    ratio: float = TARGET_RATIO,
    draws: int = 20_000,
    seed: int = 42,
) -> float:
    """Chance that the pilot meets its primary rule: a significant difference and a ratio >= 2.

    Clustering is approximated by the effective sample size ``n / deff``.
    """
    rng = np.random.default_rng(seed)
    n = max(1, round(n_per_arm / deff))
    hits_model = rng.binomial(n, p_model, draws)
    hits_control = rng.binomial(n, p_control, draws)
    rate_model, rate_control = hits_model / n, hits_control / n
    pooled = (hits_model + hits_control) / (2 * n)
    error = np.sqrt(pooled * (1 - pooled) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(error > 0, (rate_model - rate_control) / error, 0.0)
    significant = z > NormalDist().inv_cdf(1 - ALPHA / 2)
    return float(np.mean(significant & (rate_model >= ratio * rate_control)))


def required_n(
    p_model: float, p_control: float, deff: float = 1.0, power: float = POWER, step: int = 10
) -> int:
    """Smallest selected bookings per arm with ``success_probability >= power``."""
    if p_model <= TARGET_RATIO * p_control:
        msg = "The planning effect must exceed the target ratio"
        raise ValueError(msg)
    n = step
    while success_probability(n, p_model, p_control, deff) < power:
        n += step
        if n > 1_000_000:
            msg = "Required sample size exceeds one million bookings"
            raise ValueError(msg)
    return n


@dataclass(frozen=True)
class PilotPlan:
    scenario: str
    p_model: float
    p_control: float
    design_effect: float
    selected_per_day: float
    n_per_arm: int

    @property
    def days(self) -> int:
        return ceil(self.n_per_arm / self.selected_per_day)

    def as_row(self) -> dict[str, float | str | int]:
        return {
            "scenario": self.scenario,
            "p_model": self.p_model,
            "p_control": self.p_control,
            "ratio": self.p_model / self.p_control,
            "design_effect": self.design_effect,
            "n_independent_per_arm": ceil(two_proportion_n(self.p_model, self.p_control)),
            "n_selected_per_arm": self.n_per_arm,
            "contacts_per_arm": ceil(self.n_per_arm * (1 - HOLDOUT_SHARE)),
            "selected_per_day_per_arm": self.selected_per_day,
            "days": self.days,
            "weeks": ceil(self.days / 7),
        }


def plan(
    scenario: str, p_model: float, p_control: float, deff: float, selected_per_day: float
) -> PilotPlan:
    return PilotPlan(
        scenario,
        p_model,
        p_control,
        deff,
        selected_per_day,
        required_n(p_model, p_control, deff),
    )


def minimal_detectable_difference(
    rate: float,
    n_first: float,
    n_second: float,
    deff: float = 1.0,
    alpha: float = ALPHA,
    power: float = POWER,
) -> float:
    """Smallest absolute difference of two proportions near ``rate`` a z-test detects."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return z * sqrt(deff * rate * (1 - rate) * (1 / n_first + 1 / n_second))


def power_by_duration(
    scenario: str,
    p_model: float,
    p_control: float,
    deff: float,
    selected_per_day: float,
    weeks: tuple[int, ...] = (2, 4, 6, 8),
) -> list[dict[str, float | str | int]]:
    """Chance to meet the primary rule and the detectable contact effect by pilot length.

    The contact effect compares contacted and holdout bookings of both arms, so its base rate
    is the mean hit rate of the arms.
    """
    rows: list[dict[str, float | str | int]] = []
    for length in weeks:
        n = round(length * 7 * selected_per_day)
        base = (p_model + p_control) / 2
        mdd = minimal_detectable_difference(
            base, 2 * n * HOLDOUT_SHARE, 2 * n * (1 - HOLDOUT_SHARE), deff
        )
        rows.append(
            {
                "scenario": scenario,
                "weeks": length,
                "selected_per_arm": n,
                "p_model": p_model,
                "p_control": p_control,
                "design_effect": deff,
                "success_probability": success_probability(n, p_model, p_control, deff),
                "contact_effect_base_rate": base,
                "contact_effect_min_detectable_abs": mdd,
                "contact_effect_min_detectable_rel": mdd / base,
            }
        )
    return rows
