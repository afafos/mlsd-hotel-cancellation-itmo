"""Risk reasons for the top of the daily list: CatBoost SHAP values grouped and put into words.

Contributions of related fields are summed. Channel, segment, agent and company are strongly
associated (Cramér's V up to 0.90, EDA section 6), so the design doc shows them together. The
hotel is not a reason: a list is ranked inside one hotel. A reason is the group's contribution
to the log-odds of a loss relative to an average training snapshot, an association learned from
history rather than a proven cause of the cancellation (stage 3 of the design doc).
"""

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from hotel_cancellation.features import MISSING, OTHER
from hotel_cancellation.metrics import FloatArray
from hotel_cancellation.models import CatBoostModel

MAX_REASONS = 3
GROUPS: dict[str, tuple[str, ...]] = {
    "канал и посредник": ("market_segment", "distribution_channel", "agent", "company"),
    "сроки брони": ("days_to_arrival", "days_since_booking", "lead_time"),
    "тип клиента": ("customer_type",),
    "депозит": ("deposit_type",),
    "цена": ("adr",),
    "даты заезда": ("arrival_month", "arrival_weekday", "snapshot_weekday"),
    "состав и длительность": (
        "adults",
        "children",
        "babies",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
    ),
    "история гостя": (
        "is_repeated_guest",
        "previous_cancellations",
        "previous_bookings_not_canceled",
    ),
    "номер и питание": ("reserved_room_type", "meal"),
}
SEGMENTS = {
    "Online TA": "онлайн-турагентство",
    "Offline TA/TO": "офлайн-турагентство или туроператор",
    "Groups": "групповой сегмент",
    "Direct": "прямое бронирование",
    "Corporate": "корпоративный сегмент",
    "Complementary": "бесплатное размещение",
    "Aviation": "авиакомпания",
}
CUSTOMER_TYPES = {
    "Transient": "индивидуальная бронь",
    "Transient-Party": "одна из связанных индивидуальных броней",
    "Contract": "бронь по договору",
    "Group": "групповая бронь",
}
DEPOSITS = {
    "No Deposit": "без депозита",
    "Non Refund": "невозвратная предоплата",
    "Refundable": "возвратный депозит",
}
WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
Row = Mapping[Hashable, Any]


@dataclass(frozen=True)
class Reason:
    """One group of fields that raised the predicted risk, in words, with its weight."""

    factor: str
    text: str
    weight: float


def _code(noun: str, value: Any, mapped: Any) -> str:
    """Agent or company code in words; ``mapped`` is the value after the train vocabulary."""
    return f"{noun} {value}" + (" (редкий или новый)" if mapped == OTHER else "")


def _channel(row: Row, mapped: Row) -> str:
    segment = str(row["market_segment"])
    parts = [SEGMENTS.get(segment, f"сегмент {segment}")]
    no_agent = row["agent"] == MISSING
    parts.append("без агента" if no_agent else _code("агент", row["agent"], mapped["agent"]))
    if row["company"] != MISSING:
        parts.append(_code("компания", row["company"], mapped["company"]))
    return ", ".join(parts)


def _timing(row: Row, mapped: Row) -> str:
    return (
        f"до заезда {int(row['days_to_arrival'])} дн., "
        f"бронь создана {int(row['days_since_booking'])} дн. назад"
    )


def _customer(row: Row, mapped: Row) -> str:
    value = str(row["customer_type"])
    return CUSTOMER_TYPES.get(value, f"тип клиента {value}")


def _deposit(row: Row, mapped: Row) -> str:
    value = str(row["deposit_type"])
    return DEPOSITS.get(value, f"депозит {value}")


def _price(row: Row, mapped: Row) -> str:
    adr = float(row["adr"])
    return f"цена за ночь: {adr:.0f}" if np.isfinite(adr) else "цена не указана"


def _dates(row: Row, mapped: Row) -> str:
    arrival = pd.Timestamp(row["arrival_date"])
    return f"заезд {arrival:%d.%m} ({WEEKDAYS[arrival.dayofweek]})"


def _party(row: Row, mapped: Row) -> str:
    parts = [f"{int(row['adults'])} взр."]
    children = float(row["children"])
    if np.isfinite(children) and children > 0:
        parts.append(f"{int(children)} дет.")
    if int(row["babies"]) > 0:
        parts.append(f"{int(row['babies'])} млад.")
    nights = int(row["stays_in_weekend_nights"]) + int(row["stays_in_week_nights"])
    parts.append(f"ночей: {nights}")
    return ", ".join(parts)


def _history(row: Row, mapped: Row) -> str:
    parts = ["повторный гость" if int(row["is_repeated_guest"]) else "новый гость"]
    if int(row["previous_cancellations"]) > 0:
        parts.append(f"отмен ранее: {int(row['previous_cancellations'])}")
    if int(row["previous_bookings_not_canceled"]) > 0:
        parts.append(f"состоявшихся броней ранее: {int(row['previous_bookings_not_canceled'])}")
    return ", ".join(parts)


def _room(row: Row, mapped: Row) -> str:
    return f"номер {row['reserved_room_type']}, питание {row['meal']}"


PHRASES: dict[str, Callable[[Row, Row], str]] = {
    "канал и посредник": _channel,
    "сроки брони": _timing,
    "тип клиента": _customer,
    "депозит": _deposit,
    "цена": _price,
    "даты заезда": _dates,
    "состав и длительность": _party,
    "история гостя": _history,
    "номер и питание": _room,
}


def group_contributions(model: CatBoostModel, rows: pd.DataFrame) -> pd.DataFrame:
    """SHAP values of the rows summed by group, in raw log-odds; one column per group.

    SHAP needs a few rows only (the listed bookings), so CatBoost computes them per object
    (``shap_mode`` "Auto" picks that) instead of precomputing values for every leaf.
    """
    shap = np.asarray(
        model.booster.get_feature_importance(
            data=model.pool(rows), type="ShapValues", thread_count=1
        ),
        dtype=np.float64,
    )[:, :-1]
    position = {name: i for i, name in enumerate(model.preprocessor.features)}
    sums = {
        group: shap[:, [position[name] for name in fields if name in position]].sum(axis=1)
        for group, fields in GROUPS.items()
    }
    return pd.DataFrame(sums, index=rows.index)


def reasons(model: CatBoostModel, rows: pd.DataFrame, slopes: FloatArray) -> list[list[Reason]]:
    """Up to ``MAX_REASONS`` groups with the largest positive contribution for every row.

    ``slopes`` are the Platt slopes of the rows' hotels: they put the weights on the scale of
    the calibrated log-odds without changing their order inside a row.
    """
    if rows.empty:
        return []
    contributions = group_contributions(model, rows)
    groups = list(contributions.columns)
    weights = contributions.to_numpy() * slopes[:, None]
    order = np.argsort(-weights, axis=1, kind="stable")[:, :MAX_REASONS]
    mapped = model.preprocessor.transform(rows)
    result = []
    for i, (row, codes) in enumerate(
        zip(rows.to_dict("records"), mapped.to_dict("records"), strict=True)
    ):
        result.append(
            [
                Reason(groups[j], PHRASES[groups[j]](row, codes), float(weights[i, j]))
                for j in order[i]
                if weights[i, j] > 0
            ]
        )
    return result
