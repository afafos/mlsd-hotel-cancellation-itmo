"""Morning PMS export simulated from the public CSV: the input of the scoring service.

A real PMS knows which bookings are still active on the morning of day s. Here this is restored
from the final status exactly as for the daily snapshots (``snapshots.build_snapshots``): the
booking was created before s, was not lost before s (a loss dated s happens after the morning
scoring) and arrives after s. Outcome fields and fields outside the service contract are dropped,
so the service never sees them. ``booking_id`` stands in for the PMS key: it is the row number
of the pinned CSV. Files go to the git-ignored ``data/exports/``.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import K
from hotel_cancellation.data import RAW_PATH, download, load_bookings
from hotel_cancellation.scoring import INPUT_FIELDS

EXPORT_DIR = Path("data/exports")
DEMO_DAY = "2017-06-01"
CODES = ("agent", "company", "children")


def morning_export(df: pd.DataFrame, as_of: pd.Timestamp, days: int | None = None) -> pd.DataFrame:
    """Bookings active on the morning of ``as_of`` in the service contract layout.

    ``days`` limits arrivals to ``as_of + 1 .. as_of + days``, as a PMS query for the list would;
    ``None`` exports every active booking with a future arrival.
    """
    active = (
        df["booking_date"].lt(as_of)
        & df["arrival_date"].gt(as_of)
        & (df["cancel_date"].isna() | df["cancel_date"].ge(as_of))
    )
    if days is not None:
        active &= df["arrival_date"].le(as_of + pd.Timedelta(days=days))
    rows = df[active]
    export = pd.DataFrame(index=rows.index)
    for name in INPUT_FIELDS:
        if name == "booking_id":
            export[name] = rows.index.astype(str)
        elif name in ("arrival_date", "booking_date"):
            export[name] = rows[name].dt.strftime("%Y-%m-%d")
        elif name in CODES:
            export[name] = rows[name].astype("Int64")
        else:
            export[name] = rows[name]
    return export.reset_index(drop=True)


def request_payload(export: pd.DataFrame, as_of: str, k: int = K) -> dict[str, Any]:
    """Body of ``POST /v1/lists`` for an export; NaN become null."""
    bookings = json.loads(export.to_json(orient="records"))
    return {"as_of": as_of, "k": k, "horizon_days": MAIN_HORIZON, "bookings": bookings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--as-of", default=DEMO_DAY, help="list day s, YYYY-MM-DD")
    parser.add_argument(
        "--days",
        type=int,
        default=MAIN_HORIZON,
        help="arrivals within this many days; 0 exports every active booking",
    )
    parser.add_argument("--output-dir", type=Path, default=EXPORT_DIR)
    args = parser.parse_args()
    as_of = pd.Timestamp(args.as_of)
    df = load_bookings(download(args.path))
    export = morning_export(df, as_of, args.days or None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{as_of:%Y-%m-%d}" + ("" if args.days else "-all")
    csv_path = args.output_dir / f"export-{stem}.csv"
    json_path = args.output_dir / f"request-{stem}.json"
    export.to_csv(csv_path, index=False)
    payload = request_payload(export, f"{as_of:%Y-%m-%d}")
    json_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = export["hotel"].value_counts().sort_index().to_dict()
    print(f"Export for {as_of:%Y-%m-%d}: {len(export)} active bookings {counts}")
    print(f"  {csv_path}\n  {json_path}")


if __name__ == "__main__":
    main()
