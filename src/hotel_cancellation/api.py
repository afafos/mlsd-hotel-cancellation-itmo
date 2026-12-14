"""REST API of the daily confirmation list (section 4.1 of the design doc).

``uvicorn hotel_cancellation.api:app`` (``make serve``) loads the bundle from ``MODEL_BUNDLE`` once
per worker at startup and does not start if its files differ from ``bundle.json``. Requests share
no state, so the service scales by adding worker processes or containers. OpenAPI: ``/docs``.

Settings come from the environment: ``MODEL_BUNDLE`` (bundle folder), ``MAX_BODY_MB`` (request
size limit) and ``LOG_LEVEL``. Every request is logged as one JSON line with its id, status,
duration and counts; booking IDs and attributes are never logged.
"""

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import K
from hotel_cancellation.bundle import BUNDLE_DIR, ModelBundle
from hotel_cancellation.scoring import (
    MAX_BOOKINGS,
    MAX_K,
    Booking,
    InputError,
    ListParams,
    ScoredLists,
    Scorer,
    bookings_frame,
    ignored_fields,
    list_table,
    read_export,
)

MAX_ERRORS = 20
LOGGER = logging.getLogger("hotel_cancellation.api")


@dataclass(frozen=True)
class Settings:
    bundle: Path
    max_body_bytes: int
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            bundle=Path(os.environ.get("MODEL_BUNDLE", str(BUNDLE_DIR))),
            max_body_bytes=int(float(os.environ.get("MAX_BODY_MB", "32")) * 1024 * 1024),
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        )


class ListRequest(BaseModel):
    """Morning export of active bookings and the list parameters."""

    as_of: date = Field(description="утро дня s, на которое строится список")
    k: int = Field(default=K, ge=1, le=MAX_K, description="бюджет контактов на отель")
    horizon_days: int = Field(default=MAIN_HORIZON, ge=1, le=MAIN_HORIZON)
    min_probability: float = Field(default=0.0, ge=0.0, le=1.0, description="порог p*")
    exclude_booking_ids: list[str] = Field(
        default_factory=list, max_length=MAX_BOOKINGS, description="уже был контакт (БТ-6)"
    )
    explain: bool = Field(default=True, description="причины риска для броней списка")
    bookings: list[Booking] = Field(min_length=1, max_length=MAX_BOOKINGS)


class ReasonOut(BaseModel):
    factor: str
    text: str
    weight: float = Field(description="вклад в логарифм шансов после калибровки")


class ListItem(BaseModel):
    rank: int = Field(description="место по риску среди кандидатов отеля")
    booking_id: str
    probability: float
    risk_group: str = Field(description="high: p ≥ 0,14; medium: p ≥ 0,048; low")
    arrival_date: date
    days_to_arrival: int
    reasons: list[ReasonOut]


class HotelList(BaseModel):
    hotel: str
    candidates: int
    expected_losses: float = Field(description="сумма вероятностей: ожидаемое число потерь")
    risk_groups: dict[str, int]
    items: list[ListItem]


class Diagnostics(BaseModel):
    bookings_received: int
    candidates: int
    not_created_before_as_of: int
    arrival_outside_horizon: int
    excluded_by_request: int
    below_min_probability: int
    mapped_to_other: dict[str, int] = Field(
        description="число кандидатов, чья категория вне словаря"
    )
    ignored_fields: list[str]
    forbidden_fields: list[str]


class ListResponse(BaseModel):
    request_id: str
    model_version: str
    as_of: date
    k: int
    horizon_days: int
    lists: list[HotelList]
    diagnostics: Diagnostics
    timings_ms: dict[str, float]


class Health(BaseModel):
    status: str
    model_version: str
    uptime_seconds: float


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str) -> None:
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        LOGGER.addHandler(handler)
        LOGGER.propagate = False
    LOGGER.setLevel(level)


def error_body(detail: str, errors: Sequence[Any] | None = None) -> dict[str, Any]:
    """Client error without echoing input values; at most ``MAX_ERRORS`` items."""
    body: dict[str, Any] = {"detail": detail}
    if errors is not None:
        body["errors"] = [
            {
                "loc": [str(part) for part in error["loc"]],
                "msg": error["msg"],
                "type": error["type"],
            }
            for error in list(errors)[:MAX_ERRORS]
        ]
        body["total_errors"] = len(errors)
    return body


class BodyTooLargeError(Exception):
    pass


class ServiceMiddleware:
    """Request id, body size limit, ``Server-Timing`` and one JSON log line per request."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        headers = dict(scope["headers"])
        request_id = headers.get(b"x-request-id", b"").decode("latin-1")[:64] or uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        status = 500
        response_started = False

        async def reply(code: int, detail: str) -> None:
            nonlocal status
            body = json.dumps(error_body(detail)).encode()
            status = code
            await send(
                {
                    "type": "http.response.start",
                    "status": code,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        (b"x-request-id", request_id.encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise BodyTooLargeError
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
                elapsed = (time.perf_counter() - started) * 1000
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                    (b"server-timing", f"app;dur={elapsed:.1f}".encode()),
                ]
            await send(message)

        declared = headers.get(b"content-length", b"0")
        try:
            if not declared.isdigit():
                await reply(400, "Invalid Content-Length header")
            elif int(declared) > self.max_body_bytes:
                raise BodyTooLargeError
            else:
                await self.app(scope, limited_receive, tracked_send)
        except BodyTooLargeError:
            if not response_started:
                limit = self.max_body_bytes / 1024 / 1024
                await reply(413, f"Request body exceeds {limit:.0f} MB")
        finally:
            fields = {
                "request_id": request_id,
                "method": scope["method"],
                "path": scope["path"],
                "status": status,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            fields |= {key: state[key] for key in ("model_version", "counts") if key in state}
            LOGGER.info("request", extra={"fields": fields})


def to_response(
    result: ScoredLists,
    request_id: str,
    bundle: ModelBundle,
    params: ListParams,
    bookings: Sequence[Booking],
) -> ListResponse:
    items: dict[str, list[ListItem]] = {summary.hotel: [] for summary in result.hotels}
    for row in result.listed.to_dict("records"):
        booking_id = str(row["booking_id"])
        items[str(row["hotel"])].append(
            ListItem(
                rank=int(row["rank"]),
                booking_id=booking_id,
                probability=float(row["probability"]),
                risk_group=str(row["risk_group"]),
                arrival_date=row["arrival_date"],
                days_to_arrival=int(row["days_to_arrival"]),
                reasons=[
                    ReasonOut(factor=reason.factor, text=reason.text, weight=reason.weight)
                    for reason in result.reasons.get(booking_id, [])
                ],
            )
        )
    ignored, forbidden = ignored_fields(bookings)
    return ListResponse(
        request_id=request_id,
        model_version=bundle.version,
        as_of=params.as_of,
        k=params.k,
        horizon_days=params.horizon_days,
        lists=[
            HotelList(
                hotel=summary.hotel,
                candidates=summary.candidates,
                expected_losses=summary.expected_losses,
                risk_groups=summary.risk_groups,
                items=items[summary.hotel],
            )
            for summary in result.hotels
        ],
        diagnostics=Diagnostics(
            **result.diagnostics, ignored_fields=ignored, forbidden_fields=forbidden
        ),
        timings_ms={name: round(value, 2) for name, value in result.timings_ms.items()},
    )


def record(request: Request, bundle: ModelBundle, result: ScoredLists) -> None:
    """Counts for the request log line; no booking IDs or attributes."""
    request.state.model_version = bundle.version
    request.state.counts = {
        "bookings": result.diagnostics["bookings_received"],
        "candidates": result.diagnostics["candidates"],
        "listed": len(result.listed),
        "scoring_ms": round(result.timings_ms["total_ms"], 1),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        bundle = ModelBundle.load(settings.bundle)
        app.state.bundle = bundle
        app.state.scorer = Scorer(bundle)
        app.state.started = time.time()
        LOGGER.info("bundle loaded", extra={"fields": {"model_version": bundle.version}})
        yield

    app = FastAPI(
        title="Список броней на подтверждение",
        description=(
            "Ранжирует активные брони каждого отеля по откалиброванной вероятности отмены "
            "или неявки и отдаёт топ-K и причины риска (дизайн-документ, раздел 4)."
        ),
        version=package_version("hotel-cancellation"),
        lifespan=lifespan,
    )
    app.add_middleware(ServiceMiddleware, max_body_bytes=settings.max_body_bytes)

    @app.exception_handler(RequestValidationError)
    async def contract_error(request: Request, error: RequestValidationError) -> JSONResponse:
        detail = "The request does not match the contract"
        return JSONResponse(error_body(detail, error.errors()), status_code=422)

    @app.exception_handler(InputError)
    async def input_error(request: Request, error: InputError) -> JSONResponse:
        return JSONResponse(error_body(str(error)), status_code=422)

    @app.get("/health")
    def health(request: Request) -> Health:
        """Liveness and readiness: the bundle is loaded and verified."""
        bundle: ModelBundle = request.app.state.bundle
        uptime = time.time() - float(request.app.state.started)
        return Health(status="ok", model_version=bundle.version, uptime_seconds=round(uptime, 1))

    @app.get("/v1/model")
    def model_card(request: Request) -> dict[str, Any]:
        """Version, training windows, policy, quality on valid and test, file hashes."""
        bundle: ModelBundle = request.app.state.bundle
        return bundle.metadata

    @app.post("/v1/lists")
    def create_lists(body: ListRequest, request: Request) -> ListResponse:
        """Top-K bookings to confirm per hotel with calibrated risk and reasons."""
        scorer: Scorer = request.app.state.scorer
        params = ListParams(
            as_of=body.as_of,
            k=body.k,
            horizon_days=body.horizon_days,
            min_probability=body.min_probability,
            exclude=frozenset(body.exclude_booking_ids),
            explain=body.explain,
        )
        result = scorer.score(bookings_frame(body.bookings), params)
        record(request, scorer.bundle, result)
        return to_response(result, request.state.request_id, scorer.bundle, params, body.bookings)

    def score_csv(request: Request, content: bytes, params: ListParams) -> Response:
        scorer: Scorer = request.app.state.scorer
        try:
            bookings = read_export(content)
        except ValidationError as error:
            detail = "The CSV export does not match the contract"
            return JSONResponse(error_body(detail, error.errors()), status_code=422)
        result = scorer.score(bookings_frame(bookings), params)
        record(request, scorer.bundle, result)
        table = list_table(result)
        return Response(
            table.to_csv(index=False),
            media_type="text/csv; charset=utf-8",
            headers={"x-model-version": scorer.bundle.version},
        )

    @app.post("/v1/lists/csv", response_class=Response)
    async def create_lists_csv(
        request: Request,
        as_of: date,
        k: Annotated[int, Query(ge=1, le=MAX_K)] = K,
        horizon_days: Annotated[int, Query(ge=1, le=MAIN_HORIZON)] = MAIN_HORIZON,
        min_probability: Annotated[float, Query(ge=0.0, le=1.0)] = 0.0,
        exclude_booking_ids: Annotated[
            list[str] | None,
            Query(
                max_length=MAX_BOOKINGS,
                description="уже был контакт (БТ-6); параметр повторяется для каждой брони",
            ),
        ] = None,
        explain: bool = True,
    ) -> Response:
        """CSV export in the body (``text/csv``), the top-K list as CSV in the response."""
        content = await request.body()
        params = ListParams(
            as_of,
            k,
            horizon_days,
            min_probability,
            exclude=frozenset(exclude_booking_ids or ()),
            explain=explain,
        )
        return await run_in_threadpool(score_csv, request, content, params)

    return app


app = create_app()
