"""Feature contract and train-only preprocessing for the models on daily snapshots.

A feature is either a booking attribute assumed unchanged up to the morning of day s or a
calendar value of the snapshot. Outcome fields, fields that the CSV cannot restore as of the
morning and technical keys never enter X: ``check_contract`` enforces a whitelist and a
blacklist, and the tests run it on every feature set. Category vocabularies and clipping
bounds are fitted on training snapshots only.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from hotel_cancellation.baselines import MIN_SUPPORT, candidates

LABEL_FIELDS = ("is_canceled", "reservation_status", "reservation_status_date")
NOT_RECONSTRUCTED = (
    "booking_changes",
    "assigned_room_type",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "country",
    "days_in_waiting_list",
)
# booking_idx is the CSV row number, and the row order is related to the label; the repeat flag
# is computed over all fields, including the outcome.
TECHNICAL = ("booking_idx", "label", "status_date", "cancel_date", "duplicate", "batch")
FORBIDDEN = frozenset((*LABEL_FIELDS, *NOT_RECONSTRUCTED, *TECHNICAL))
DISPUTED = ("adr", "deposit_type", "previous_cancellations")
CATEGORICAL = (
    "hotel",
    "market_segment",
    "distribution_channel",
    "customer_type",
    "reserved_room_type",
    "meal",
    "agent",
    "company",
    "deposit_type",
)
CALENDAR = ("arrival_month", "arrival_weekday", "snapshot_weekday")
NUMERIC = (
    "adults",
    "children",
    "babies",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "is_repeated_guest",
    "previous_bookings_not_canceled",
    "previous_cancellations",
    "adr",
    "lead_time",
    "days_to_arrival",
    "days_since_booking",
    *CALENDAR,
)
ALLOWED = frozenset((*CATEGORICAL, *NUMERIC))
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": (*CATEGORICAL, *NUMERIC),
    "no_disputed": tuple(name for name in (*CATEGORICAL, *NUMERIC) if name not in DISPUTED),
}
OTHER = "другое"
MISSING = "нет"
ADR_QUANTILE = 0.999
BATCH_KEYS = ("hotel", "arrival_date", "booking_date", "agent", "company", "market_segment")


def check_contract(features: Sequence[str]) -> None:
    """Fail if a feature is forbidden or was never declared as allowed."""
    forbidden = sorted(set(features) & FORBIDDEN)
    unknown = sorted(set(features) - ALLOWED - FORBIDDEN)
    if forbidden or unknown or len(set(features)) != len(features):
        msg = f"Feature contract violated: forbidden {forbidden}, undeclared {unknown}"
        raise ValueError(msg)


def add_features(frame: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Join model features and the booking batch to snapshots built from ``df``.

    ``meal = Undefined`` means SC by the data dictionary. A missing agent or company means
    that there is no intermediary. A negative ADR is unknown, zeros are kept. The batch groups
    bookings of one hotel, intermediary and segment created on one day for one arrival date:
    a proxy of a group booking used only for diagnostics and pilot randomization.
    """
    rows = df.loc[frame["booking_idx"]]
    batch = df.groupby(list(BATCH_KEYS), dropna=False, sort=True).ngroup()
    values = {
        "distribution_channel": rows["distribution_channel"],
        "reserved_room_type": rows["reserved_room_type"],
        "meal": rows["meal"].replace("Undefined", "SC"),
        "agent": rows["agent"].astype("Int64").astype("string").fillna(MISSING),
        "company": rows["company"].astype("Int64").astype("string").fillna(MISSING),
        "adults": rows["adults"],
        "children": rows["children"],
        "babies": rows["babies"],
        "stays_in_weekend_nights": rows["stays_in_weekend_nights"],
        "stays_in_week_nights": rows["stays_in_week_nights"],
        "is_repeated_guest": rows["is_repeated_guest"],
        "previous_bookings_not_canceled": rows["previous_bookings_not_canceled"],
        "previous_cancellations": rows["previous_cancellations"],
        "adr": rows["adr"].where(rows["adr"].ge(0)),
        "lead_time": rows["lead_time"],
        "arrival_month": rows["arrival_date"].dt.month,
        "arrival_weekday": rows["arrival_date"].dt.dayofweek,
        "nights": rows["stays_in_weekend_nights"] + rows["stays_in_week_nights"],
        "batch": batch.loc[frame["booking_idx"]],
    }
    added = pd.DataFrame({name: column.to_numpy() for name, column in values.items()})
    added.index = frame.index
    result = pd.concat([frame, added], axis=1)
    result["snapshot_weekday"] = result["snapshot_date"].dt.dayofweek
    return result


def model_frame(df: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Development snapshots up to ``end`` with rule attributes and model features.

    The test period is refused by ``candidates``.
    """
    return add_features(candidates(df, end), df)


@dataclass(frozen=True)
class Preprocessor:
    """Train-fitted mapping from snapshot columns to model inputs.

    Categories with fewer than ``MIN_SUPPORT`` unique training bookings, and categories never
    seen in train, become ``OTHER``: one booking repeats in up to 14 snapshots, so support
    is counted in bookings. ADR is clipped at a training quantile.
    """

    features: tuple[str, ...]
    vocabulary: dict[str, tuple[str, ...]] = field(default_factory=dict)
    adr_upper: float | None = None

    @property
    def categorical(self) -> list[str]:
        return [name for name in self.features if name in CATEGORICAL]

    @classmethod
    def fit(cls, train: pd.DataFrame, features: Sequence[str]) -> "Preprocessor":
        check_contract(features)
        vocabulary = {}
        for name in features:
            if name in CATEGORICAL:
                support = train.groupby(name)["booking_idx"].nunique()
                kept = support.index[support.ge(MIN_SUPPORT)].astype(str)
                vocabulary[name] = tuple(sorted(kept))
        adr_upper = float(train["adr"].quantile(ADR_QUANTILE)) if "adr" in features else None
        return cls(tuple(features), vocabulary, adr_upper)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        inputs = frame[list(self.features)].copy()
        for name, kept in self.vocabulary.items():
            values = inputs[name].astype(str)
            inputs[name] = values.where(values.isin(kept), OTHER)
        if self.adr_upper is not None:
            inputs["adr"] = inputs["adr"].clip(upper=self.adr_upper)
        return inputs

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "vocabulary": {name: list(kept) for name, kept in self.vocabulary.items()},
            "adr_upper": self.adr_upper,
            "min_support_bookings": MIN_SUPPORT,
            "other_category": OTHER,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Preprocessor":
        features = tuple(str(name) for name in data["features"])
        check_contract(features)
        vocabulary = {
            str(name): tuple(str(value) for value in kept)
            for name, kept in data["vocabulary"].items()
        }
        upper = data["adr_upper"]
        return cls(features, vocabulary, None if upper is None else float(upper))
