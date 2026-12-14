"""Daily scoring: morning export -> candidates -> calibrated risk -> top-K list per hotel.

The service builds model inputs with the training code (``features.add_features`` and the
stored ``Preprocessor``), so serving cannot drift from the evaluated model: the tests and
``make bundle`` check that its probabilities coincide with the training path. The input contract
is the ``Booking`` model below; any other field of the export is dropped and named in the
response, and outcome fields never reach the model.

Command line, as in section 4.1 of the design doc::

    python -m hotel_cancellation.scoring --input export.csv --as-of 2017-06-01 --output list.csv

``--exclude`` takes CSV files with a ``booking_id`` column, such as earlier lists or the contact
journal: those bookings stay ranked but are not listed again (BT-6).
"""

import argparse
import io
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import K
from hotel_cancellation.bundle import BUNDLE_DIR, ModelBundle
from hotel_cancellation.explain import Reason, reasons
from hotel_cancellation.features import FORBIDDEN, OTHER, add_features
from hotel_cancellation.metrics import FloatArray
from hotel_cancellation.models import logit, sigmoid

MAX_K = 200
MAX_BOOKINGS = 50_000
NA_VALUES = ("", "NULL", "NA", "NaN", "nan", "null", "None")
RISK_GROUPS = ("high", "medium", "low")
# Upper bounds of the contract, far above the public data (nights ≤ 50, guests ≤ 55, earlier
# bookings ≤ 72, agent and company codes ≤ 543, ADR ≤ 5 400). A larger value is an export error,
# and an unbounded integer would overflow int64 in the features: a 500 instead of a 422.
MAX_NIGHTS = 366
MAX_COUNT = 1_000
MAX_CODE = 10**9
MAX_ADR = 100_000.0
# The newest booking of the morning export of day s is created on s at the latest and in the
# public data at most 2 days before s (790 mornings). An older one means a stale export or a wrong
# as_of: the list would be silently empty or outdated, so the export is refused.
STALE_EXPORT_DAYS = 7
# A CSV cell starting with one of these runs as a formula in Excel or LibreOffice (CSV injection).
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


class InputError(ValueError):
    """The export or the request cannot be scored; the list is not built (fail fast)."""


class Booking(BaseModel):
    """One active booking of the morning PMS export: the input contract of the service.

    Fields follow the Hotel Booking Demand dictionary. Every field must be present; ``children``,
    ``agent``, ``company`` and ``adr`` may be null (no intermediary, unknown price). Other fields
    of the export are ignored; outcome fields would be ignored too.
    """

    model_config = ConfigDict(
        extra="allow",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "booking_id": "B-1001",
                    "hotel": "City Hotel",
                    "arrival_date": "2017-06-12",
                    "booking_date": "2017-05-29",
                    "stays_in_weekend_nights": 0,
                    "stays_in_week_nights": 2,
                    "adults": 2,
                    "children": 0,
                    "babies": 0,
                    "meal": "BB",
                    "market_segment": "Online TA",
                    "distribution_channel": "TA/TO",
                    "is_repeated_guest": 0,
                    "previous_cancellations": 0,
                    "previous_bookings_not_canceled": 0,
                    "reserved_room_type": "A",
                    "deposit_type": "No Deposit",
                    "agent": 9,
                    "company": None,
                    "customer_type": "Transient",
                    "adr": 118.5,
                }
            ]
        },
    )

    booking_id: str = Field(min_length=1, max_length=64, description="ключ брони в PMS")
    hotel: str
    arrival_date: date
    booking_date: date = Field(description="дата создания брони")
    stays_in_weekend_nights: int = Field(ge=0, le=MAX_NIGHTS)
    stays_in_week_nights: int = Field(ge=0, le=MAX_NIGHTS)
    adults: int = Field(ge=0, le=MAX_COUNT)
    children: int | None = Field(ge=0, le=MAX_COUNT)
    babies: int = Field(ge=0, le=MAX_COUNT)
    meal: str
    market_segment: str
    distribution_channel: str
    is_repeated_guest: int = Field(ge=0, le=1)
    previous_cancellations: int = Field(ge=0, le=MAX_COUNT)
    previous_bookings_not_canceled: int = Field(ge=0, le=MAX_COUNT)
    reserved_room_type: str
    deposit_type: str
    agent: int | None = Field(ge=0, le=MAX_CODE)
    company: int | None = Field(ge=0, le=MAX_CODE)
    customer_type: str
    adr: float | None = Field(ge=-MAX_ADR, le=MAX_ADR, allow_inf_nan=False)

    @model_validator(mode="after")
    def _created_before_arrival(self) -> Self:
        if self.booking_date > self.arrival_date:
            msg = "booking_date is later than arrival_date"
            raise ValueError(msg)
        return self


INPUT_FIELDS = tuple(Booking.model_fields)
NULLABLE_FIELDS = ("children", "agent", "company", "adr")
DATE_FIELDS = ("arrival_date", "booking_date")
TEXT_FIELDS = tuple(
    name
    for name, info in Booking.model_fields.items()
    if info.annotation is str and name not in DATE_FIELDS
)
COUNT_FIELDS = tuple(
    name for name in INPUT_FIELDS if name not in {*TEXT_FIELDS, *NULLABLE_FIELDS, *DATE_FIELDS}
)
BOOKINGS = TypeAdapter(list[Booking])


def validate_records(records: Iterable[Any]) -> list[Booking]:
    """Validate raw rows against the contract; raises pydantic ``ValidationError``."""
    return BOOKINGS.validate_python(list(records))


def read_export(source: Path | bytes) -> list[Booking]:
    """Parse a CSV export: the header must name every contract field; empty cells are null.

    As in the JSON request, at most ``MAX_BOOKINGS`` rows; reading stops right after the limit.
    """
    buffer: Path | io.BytesIO = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        table = pd.read_csv(
            buffer,
            dtype=str,
            keep_default_na=False,
            na_values=list(NA_VALUES),
            nrows=MAX_BOOKINGS + 1,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        msg = f"The CSV export could not be parsed: {error}"
        raise InputError(msg) from error
    missing = [name for name in INPUT_FIELDS if name not in table.columns]
    if missing:
        msg = f"The CSV export lacks contract fields: {missing}"
        raise InputError(msg)
    if table.empty:
        msg = "The CSV export has no bookings"
        raise InputError(msg)
    if len(table) > MAX_BOOKINGS:
        msg = f"The CSV export has more than {MAX_BOOKINGS} bookings"
        raise InputError(msg)
    records = table.astype(object).where(table.notna(), None).to_dict("records")
    return validate_records(records)


def read_exclusions(paths: Sequence[Path]) -> frozenset[str]:
    """``booking_id`` of bookings already contacted (BT-6) from CSV files with that column."""
    ids: set[str] = set()
    for path in paths:
        try:
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
        except (
            OSError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
            UnicodeDecodeError,
        ) as error:
            msg = f"The exclusion file {path} could not be read: {error}"
            raise InputError(msg) from error
        if "booking_id" not in table.columns:
            msg = f"The exclusion file {path} has no booking_id column"
            raise InputError(msg)
        ids.update(table["booking_id"].str.strip())
    return frozenset(ids)


def ignored_fields(bookings: Sequence[Booking]) -> tuple[list[str], list[str]]:
    """Fields outside the contract that were dropped, and those of them that are forbidden."""
    names = sorted({name for booking in bookings for name in booking.model_extra or {}})
    return names, [name for name in names if name in FORBIDDEN]


def bookings_frame(bookings: Sequence[Booking]) -> pd.DataFrame:
    """Contract rows in the layout of ``data.load_bookings``, so the training features apply.

    Missing counts, codes and prices become NaN as in the source CSV; ``lead_time`` is restored
    from the two dates exactly as ``booking_date`` is restored from it in training.
    """
    frame = pd.DataFrame({name: [getattr(b, name) for b in bookings] for name in TEXT_FIELDS})
    for name in COUNT_FIELDS:
        frame[name] = np.array([getattr(b, name) for b in bookings], dtype=np.int64)
    for name in NULLABLE_FIELDS:
        frame[name] = np.array([getattr(b, name) for b in bookings], dtype=np.float64)
    for name in DATE_FIELDS:
        days = np.array([getattr(b, name) for b in bookings], dtype="datetime64[D]")
        frame[name] = pd.to_datetime(days)
    frame["lead_time"] = (frame["arrival_date"] - frame["booking_date"]).dt.days
    return frame


@dataclass(frozen=True)
class ListParams:
    """One request: the morning ``as_of`` of the list, budget K and horizon H per hotel.

    ``min_probability`` is the economic threshold p* of section 2.1 (not applied by default:
    the pilot uses a fixed budget); ``exclude`` are bookings already contacted (BT-6).
    """

    as_of: date
    k: int = K
    horizon_days: int = MAIN_HORIZON
    min_probability: float = 0.0
    exclude: frozenset[str] = frozenset()
    explain: bool = True


@dataclass(frozen=True)
class HotelSummary:
    hotel: str
    candidates: int
    expected_losses: float
    risk_groups: dict[str, int]
    listed: int


@dataclass
class ScoredLists:
    """All candidates with calibrated risk and rank, the top-K flags and reasons for them."""

    scores: pd.DataFrame
    reasons: dict[str, list[Reason]]
    hotels: list[HotelSummary]
    diagnostics: dict[str, Any]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def listed(self) -> pd.DataFrame:
        return self.scores[self.scores["listed"]]


class Scorer:
    """Scores exports with one loaded bundle; requests share no state, so workers scale out."""

    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle
        self.high, self.medium = bundle.risk_thresholds
        self.slopes = {name: value[0] for name, value in bundle.calibrator.coefficients.items()}

    def check(self, bookings: pd.DataFrame, params: ListParams) -> None:
        if not 1 <= params.horizon_days <= self.bundle.horizon_days:
            msg = (
                f"horizon_days must be 1..{self.bundle.horizon_days}: the model was trained on "
                f"arrivals within {self.bundle.horizon_days} days"
            )
            raise InputError(msg)
        if not 1 <= params.k <= MAX_K:
            msg = f"k must be 1..{MAX_K}"
            raise InputError(msg)
        unknown = sorted(set(bookings["hotel"]) - set(self.bundle.hotels))
        if unknown:
            msg = (
                f"Hotels {unknown} are not supported by model {self.bundle.version}; "
                f"supported: {list(self.bundle.hotels)}"
            )
            raise InputError(msg)
        repeated = bookings["booking_id"][bookings["booking_id"].duplicated()]
        if not repeated.empty:
            msg = f"booking_id must be unique in an export: {repeated.head(5).tolist()} repeat"
            raise InputError(msg)
        self.check_freshness(bookings, params.as_of)

    @staticmethod
    def check_freshness(bookings: pd.DataFrame, as_of: date) -> None:
        """The export must be the morning export of ``as_of``: judged by its newest booking."""
        newest = bookings["booking_date"].max()
        if newest > pd.Timestamp(as_of):
            msg = (
                f"The export has bookings created after as_of {as_of} (the newest on "
                f"{newest:%Y-%m-%d}): it is not the morning export of as_of"
            )
            raise InputError(msg)
        if newest < pd.Timestamp(as_of) - pd.Timedelta(days=STALE_EXPORT_DAYS):
            msg = (
                f"The export is stale: its newest booking was created on {newest:%Y-%m-%d}, "
                f"more than {STALE_EXPORT_DAYS} days before as_of {as_of}"
            )
            raise InputError(msg)

    def candidates(self, bookings: pd.DataFrame, params: ListParams) -> pd.DataFrame:
        """Snapshot rows for day ``as_of`` built like ``snapshots.build_snapshots``.

        A candidate was created before the morning of ``as_of`` and arrives in
        ``as_of + 1 .. as_of + H``; an export holds only bookings the PMS still sees as active.
        """
        as_of = pd.Timestamp(params.as_of)
        days_to_arrival = (bookings["arrival_date"] - as_of).dt.days
        mask = bookings["booking_date"].lt(as_of) & days_to_arrival.between(1, params.horizon_days)
        rows = bookings[mask]
        return pd.DataFrame(
            {
                "booking_idx": rows.index.to_numpy(),
                "hotel": rows["hotel"].to_numpy(),
                "snapshot_date": as_of,
                "days_to_arrival": days_to_arrival[mask].to_numpy(),
                "days_since_booking": (as_of - rows["booking_date"]).dt.days.to_numpy(),
                "market_segment": rows["market_segment"].to_numpy(),
                "deposit_type": rows["deposit_type"].to_numpy(),
                "customer_type": rows["customer_type"].to_numpy(),
                "booking_id": rows["booking_id"].to_numpy(),
                "arrival_date": rows["arrival_date"].to_numpy(),
            }
        )

    def score(self, bookings: pd.DataFrame, params: ListParams) -> ScoredLists:
        """Calibrated risk, rank and group for every candidate and the top-K list per hotel."""
        started = time.perf_counter()
        bookings = bookings.reset_index(drop=True)
        self.check(bookings, params)
        frame = self.candidates(bookings, params)
        clock = {"candidates": time.perf_counter()}
        model, calibrator = self.bundle.model, self.bundle.calibrator
        if frame.empty:
            features = frame.assign(nights=pd.Series(dtype=np.int64))
            raw = np.empty(0, dtype=np.float64)
            probability = np.empty(0, dtype=np.float64)
            clock |= {"features": time.perf_counter(), "predict": time.perf_counter()}
        else:
            features = add_features(frame, bookings)
            clock["features"] = time.perf_counter()
            raw = model.raw(features, thread_count=1)
            # The same composition as the evaluated pipeline: Platt is applied to the clipped
            # logit of the raw probability (train.calibrated, final_test).
            probability = calibrator.predict(logit(sigmoid(raw)), features["hotel"])
            clock["predict"] = time.perf_counter()
        scores = self._rank(frame, raw, probability, params)
        clock["rank"] = time.perf_counter()
        listed = scores[scores["listed"]]
        explained: dict[str, list[Reason]] = {}
        if params.explain and not listed.empty:
            rows = features.loc[listed.index]
            slopes = np.asarray(rows["hotel"].map(self.slopes), dtype=np.float64)
            for booking_id, items in zip(
                listed["booking_id"], reasons(model, rows, slopes), strict=True
            ):
                explained[str(booking_id)] = items
        clock["explain"] = time.perf_counter()
        mapped = model.preprocessor.transform(features) if not frame.empty else frame
        diagnostics = self._diagnostics(bookings, frame, scores, mapped, params)
        hotels = self._summaries(bookings, scores)
        timings, previous = {}, started
        for stage, moment in clock.items():
            timings[f"{stage}_ms"] = (moment - previous) * 1000
            previous = moment
        timings["total_ms"] = (time.perf_counter() - started) * 1000
        return ScoredLists(scores, explained, hotels, diagnostics, timings)

    def _rank(
        self, frame: pd.DataFrame, raw: FloatArray, probability: FloatArray, params: ListParams
    ) -> pd.DataFrame:
        """Order inside each hotel by risk; exact ties by a hash of ``booking_id``.

        The hash makes the list independent of the export's row order (stage 4 acceptance:
        the same export and model version give the same list) without favouring old or new IDs.
        """
        scores = pd.DataFrame(
            {
                "booking_id": frame["booking_id"].astype(str),
                "hotel": frame["hotel"].astype(str),
                "arrival_date": pd.to_datetime(frame["arrival_date"]).dt.date,
                "days_to_arrival": frame["days_to_arrival"].astype(np.int64),
                "days_since_booking": frame["days_since_booking"].astype(np.int64),
                "raw": np.asarray(raw, dtype=np.float64),
                "probability": np.asarray(probability, dtype=np.float64),
            },
            index=frame.index,
        )
        scores["tie"] = pd.util.hash_pandas_object(scores["booking_id"], index=False)
        scores = scores.sort_values(
            ["hotel", "probability", "tie"], ascending=[True, False, True], kind="mergesort"
        )
        scores["rank"] = scores.groupby("hotel").cumcount() + 1
        scores["risk_group"] = np.select(
            [scores["probability"].ge(self.high), scores["probability"].ge(self.medium)],
            ["high", "medium"],
            "low",
        )
        eligible = ~scores["booking_id"].isin(params.exclude) & scores["probability"].ge(
            params.min_probability
        )
        position = eligible.astype(np.int64).groupby(scores["hotel"]).cumsum()
        scores["listed"] = eligible & position.le(params.k)
        return scores.drop(columns="tie")

    def _diagnostics(
        self,
        bookings: pd.DataFrame,
        frame: pd.DataFrame,
        scores: pd.DataFrame,
        mapped: pd.DataFrame,
        params: ListParams,
    ) -> dict[str, Any]:
        as_of = pd.Timestamp(params.as_of)
        created = bookings["booking_date"].lt(as_of)
        excluded = scores["booking_id"].isin(params.exclude)
        vocabulary = self.bundle.model.preprocessor.vocabulary
        return {
            "bookings_received": len(bookings),
            "candidates": len(frame),
            "not_created_before_as_of": int((~created).sum()),
            "arrival_outside_horizon": int(created.sum()) - len(frame),
            "excluded_by_request": int(excluded.sum()),
            "below_min_probability": int(
                (~excluded & scores["probability"].lt(params.min_probability)).sum()
            ),
            "mapped_to_other": {
                name: int(mapped[name].eq(OTHER).sum()) if name in mapped else 0
                for name in vocabulary
            },
        }

    def _summaries(self, bookings: pd.DataFrame, scores: pd.DataFrame) -> list[HotelSummary]:
        result = []
        for hotel in sorted(set(bookings["hotel"])):
            part = scores[scores["hotel"].eq(hotel)]
            groups = part["risk_group"].value_counts()
            result.append(
                HotelSummary(
                    hotel=hotel,
                    candidates=len(part),
                    expected_losses=float(part["probability"].sum()),
                    risk_groups={name: int(groups.get(name, 0)) for name in RISK_GROUPS},
                    listed=int(part["listed"].sum()),
                )
            )
        return result


def spreadsheet_safe(table: pd.DataFrame) -> pd.DataFrame:
    """Text cells that a spreadsheet would run as a formula get a leading apostrophe.

    ``booking_id`` comes from the export as is, and Excel runs a CSV cell such as ``=1+1``;
    the JSON response keeps values unchanged.
    """
    safe = table.copy()
    for name in safe.columns:
        if pd.api.types.infer_dtype(safe[name], skipna=True) == "string":
            text = safe[name].astype(str)
            safe[name] = text.mask(text.str.startswith(FORMULA_START), "'" + text)
    return safe


def list_table(result: ScoredLists) -> pd.DataFrame:
    """The top-K file for the administrator: one row per listed booking, reasons joined."""
    listed = result.listed
    table = pd.DataFrame(
        {
            "hotel": listed["hotel"],
            "rank": listed["rank"],
            "booking_id": listed["booking_id"],
            "arrival_date": listed["arrival_date"],
            "days_to_arrival": listed["days_to_arrival"],
            "probability": listed["probability"].round(4),
            "risk_group": listed["risk_group"],
            "reasons": [
                "; ".join(reason.text for reason in result.reasons.get(str(booking_id), []))
                for booking_id in listed["booking_id"]
            ],
        }
    )
    return spreadsheet_safe(table.reset_index(drop=True))


def score_table(result: ScoredLists) -> pd.DataFrame:
    """Every candidate with probability, rank and risk group (requirement BT-2)."""
    columns = ["hotel", "rank", "booking_id", "arrival_date", "days_to_arrival"]
    table = result.scores[[*columns, "probability", "risk_group", "listed"]].copy()
    table["probability"] = table["probability"].round(6)
    return spreadsheet_safe(table.reset_index(drop=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV export of active bookings")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="list day s")
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--horizon-days", type=int, default=MAIN_HORIZON)
    parser.add_argument("--min-probability", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True, help="top-K list per hotel, CSV")
    parser.add_argument("--scores", type=Path, help="optional table of every candidate, CSV")
    parser.add_argument("--bundle", type=Path, default=BUNDLE_DIR)
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        default=[],
        help="CSV files with a booking_id column: bookings already contacted (BT-6)",
    )
    args = parser.parse_args()
    bundle = ModelBundle.load(args.bundle)
    try:
        bookings = read_export(args.input)
        params = ListParams(
            args.as_of,
            args.k,
            args.horizon_days,
            args.min_probability,
            exclude=read_exclusions(args.exclude),
        )
        result = Scorer(bundle).score(bookings_frame(bookings), params)
    except (InputError, ValidationError) as error:
        raise SystemExit(f"The list was not built: {error}") from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    list_table(result).to_csv(args.output, index=False)
    if args.scores is not None:
        score_table(result).to_csv(args.scores, index=False)
    ignored, forbidden = ignored_fields(bookings)
    print(f"Model {bundle.version}, list day {args.as_of}, K = {args.k}, H = {args.horizon_days}")
    for summary in result.hotels:
        print(
            f"  {summary.hotel}: {summary.candidates} candidates, "
            f"expected losses {summary.expected_losses:.1f}, listed {summary.listed}"
        )
    if params.exclude:
        print(f"  already contacted, not listed: {result.diagnostics['excluded_by_request']}")
    if ignored:
        print(f"  ignored fields: {ignored}" + (f", forbidden: {forbidden}" if forbidden else ""))
    print(f"List written to {args.output} in {result.timings_ms['total_ms']:.0f} ms")


if __name__ == "__main__":
    main()
