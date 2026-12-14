"""Load test of the scoring API (section 4.4 of the design doc).

Targets: the Docker image with the resources of the pilot VM (2 CPU, 4 GB, 2 uvicorn workers)
and local uvicorn with 1, 2 and 4 worker processes. The request is the morning export of both
hotels for 2017-06-01 (1 391 active bookings with arrival within 14 days), the payload of the
daily list.

- **Step load.** An open-loop generator sends requests as a Poisson stream of a fixed rate,
  whatever the server answers, so a slow server cannot slow the load down; latency is measured
  from the scheduled send time. Rates grow until the server saturates.
- **Payload size.** One client sends exports of 100 to 50 000 bookings in sequence: end-to-end
  latency against the requirement "10 000 bookings in at most 10 s", and the scoring stages.
- **Soak.** Five minutes at half of the sustainable rate in a fresh Docker container: latency
  over time and memory of the container.
- **Pacing.** The same request back to back and with 300 ms pauses. On the Apple Silicon host an
  idle CPU lowers its clock between sparse requests, which slows a single request; the table
  shows how much of the latency at low rates comes from that and not from the service.

Every response is compared with a reference list, so a wrong answer under load is an error.
No quality metric is computed and no label is read: payloads are morning exports without outcome
fields. The command writes tables, figures and a manifest to ``reports/load_test/``; the README
with conclusions is written by hand. Requires ``make data`` and, for the Docker target,
``make docker-build``.
"""

import argparse
import asyncio
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Protocol

import httpx
import matplotlib
import numpy as np
import pandas as pd
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from hotel_cancellation.bundle import BUNDLE_DIR
from hotel_cancellation.data import RAW_PATH, download, load_bookings
from hotel_cancellation.exports import DEMO_DAY, morning_export, request_payload
from hotel_cancellation.report import COLORS, prepare_output, save_figure, save_table

OUTPUT_DIR = Path("reports/load_test")
IMAGE = "hotel-cancellation:catboost-v1"
CONTAINER = "hotel-cancellation-loadtest"
DOCKER_CPUS, DOCKER_MEMORY, DOCKER_WORKERS = 2, "4g", 2
LOCAL_WORKERS = (1, 2, 4)
RATES = (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 130, 160, 200)
SIZES = (100, 300, 1000, 3000, 10_000, 30_000, 50_000)
STEP_SECONDS, WARMUP_SECONDS, PAUSE_SECONDS = 30.0, 3.0, 2.0
SOAK_SECONDS = 300.0
PAUSE_BETWEEN_S = 0.3
TIMEOUT_SECONDS = 30.0
SLO_P95_MS = 1000.0
SCORING_LIMIT_S = 10.0
SEED = 42
PERCENTILES = (50, 90, 95, 99)
TARGET_COLORS = {
    "docker: 2 CPU, 2 воркера": COLORS[0],
    "локально: 1 воркер": "#8a94a3",
    "локально: 2 воркера": "#54a47b",
    "локально: 4 воркера": COLORS[1],
}


class Server(Protocol):
    name: str
    url: str
    workers: int

    def sample(self) -> tuple[float, float]:
        """CPU in % of one core and memory in MB of the whole server."""
        ...


@dataclass
class Payload:
    name: str
    body: bytes
    bookings: int
    candidates: int


@dataclass
class Result:
    scheduled: float
    sent: float
    done: float
    status: int
    correct: bool
    server_ms: float
    error: str = ""

    @property
    def latency_ms(self) -> float:
        return (self.done - self.scheduled) * 1000


@dataclass
class Sampler:
    """Background thread that samples the server's CPU and memory once a second."""

    server: Server
    rows: list[dict[str, float]] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def __enter__(self) -> "Sampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            cpu, memory = self.server.sample()
            self.rows.append({"time": time.monotonic(), "cpu_percent": cpu, "memory_mb": memory})

    def between(self, start: float, end: float) -> dict[str, float]:
        window = [row for row in self.rows if start <= row["time"] <= end]
        if not window:
            return {"cpu_percent_mean": np.nan, "memory_mb_max": np.nan}
        return {
            "cpu_percent_mean": float(np.mean([row["cpu_percent"] for row in window])),
            "memory_mb_max": float(np.max([row["memory_mb"] for row in window])),
        }


class LocalServer:
    """``uvicorn`` on this machine with ``workers`` processes and the released bundle."""

    def __init__(self, workers: int, port: int, log: Path) -> None:
        self.name = f"локально: {workers} " + ("воркер" if workers == 1 else "воркера")
        self.url = f"http://127.0.0.1:{port}"
        self.workers = workers
        self.port, self.log = port, log
        self.process: subprocess.Popen[bytes] | None = None
        self.tree: list[Any] = []

    def __enter__(self) -> "LocalServer":
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "hotel_cancellation.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--workers",
            str(self.workers),
            "--no-access-log",
        ]
        env = os.environ | {"MODEL_BUNDLE": str(BUNDLE_DIR), "LOG_LEVEL": "INFO"}
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        wait_ready(self.url)
        root = psutil.Process(self.process.pid)
        self.tree = [root, *root.children(recursive=True)]
        for process in self.tree:
            process.cpu_percent(None)
        return self

    def __exit__(self, *exc: object) -> None:
        if self.process is not None:
            self.process.terminate()
            self.process.wait(timeout=30)

    def sample(self) -> tuple[float, float]:
        cpu = memory = 0.0
        for process in self.tree:
            try:
                cpu += float(process.cpu_percent(None))
                memory += float(process.memory_info().rss) / 1e6
            except psutil.Error:
                continue
        return cpu, memory


class DockerServer:
    """The service image limited to the pilot VM: 2 CPU, 4 GB, 2 workers."""

    def __init__(self, port: int) -> None:
        self.name = f"docker: {DOCKER_CPUS} CPU, {DOCKER_WORKERS} воркера"
        self.url = f"http://127.0.0.1:{port}"
        self.workers = DOCKER_WORKERS
        self.port = port
        self.last: tuple[float, float] | None = None

    def __enter__(self) -> "DockerServer":
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True, check=False)
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                CONTAINER,
                "-p",
                f"{self.port}:8000",
                "--cpus",
                str(DOCKER_CPUS),
                "--memory",
                DOCKER_MEMORY,
                "-e",
                f"UVICORN_WORKERS={DOCKER_WORKERS}",
                IMAGE,
            ],
            check=True,
            capture_output=True,
        )
        wait_ready(self.url)
        return self

    def __exit__(self, *exc: object) -> None:
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True, check=False)

    def sample(self) -> tuple[float, float]:
        """cgroup v2 counters of the container: CPU from the usage delta, current memory."""
        output = subprocess.run(
            [
                "docker",
                "exec",
                CONTAINER,
                "cat",
                "/sys/fs/cgroup/cpu.stat",
                "/sys/fs/cgroup/memory.current",
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
        if "usage_usec" not in output:
            return np.nan, np.nan
        usage = float(output[output.index("usage_usec") + 1]) / 1e6
        memory = float(output[-1]) / 1e6
        now = time.monotonic()
        cpu = np.nan
        if self.last is not None:
            cpu = (usage - self.last[1]) / (now - self.last[0]) * 100
        self.last = (now, usage)
        return cpu, memory


def wait_ready(url: str, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    msg = f"The service at {url} did not become ready in {seconds:.0f} s"
    raise RuntimeError(msg)


def signature(content: bytes) -> list[tuple[str, list[tuple[str, float]]]]:
    """What must not change under load: per hotel, the listed bookings and probabilities."""
    body = json.loads(content)
    return [
        (
            hotel["hotel"],
            [(item["booking_id"], round(item["probability"], 12)) for item in hotel["items"]],
        )
        for hotel in body["lists"]
    ]


def server_ms(response: httpx.Response) -> float:
    timing = response.headers.get("server-timing", "")
    return float(timing.split("dur=")[1]) if "dur=" in timing else np.nan


async def send(
    client: httpx.AsyncClient, payload: Payload, scheduled: float, reference: Any
) -> Result:
    loop = asyncio.get_running_loop()
    sent = loop.time()
    try:
        response = await client.post(
            "/v1/lists", content=payload.body, headers={"content-type": "application/json"}
        )
    except httpx.HTTPError as error:
        return Result(scheduled, sent, loop.time(), 0, False, np.nan, type(error).__name__)
    done = loop.time()
    correct = response.status_code == 200 and signature(response.content) == reference
    return Result(scheduled, sent, done, response.status_code, correct, server_ms(response))


async def open_loop(
    client: httpx.AsyncClient, payload: Payload, rate: float, seconds: float, reference: Any
) -> tuple[float, list[Result]]:
    """Poisson arrivals of ``rate`` per second for ``seconds``; waits for every answer.

    Returns the event-loop time of the stream start and the results.
    """
    loop = asyncio.get_running_loop()
    rng = np.random.default_rng(SEED + int(rate * 1000))
    gaps = rng.exponential(1 / rate, int(rate * seconds * 1.5) + 10)
    times = np.cumsum(gaps)
    times = times[times < seconds]
    start = loop.time() + 0.1
    tasks = []
    for offset in times:
        scheduled = start + float(offset)
        delay = scheduled - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(send(client, payload, scheduled, reference)))
    return start, list(await asyncio.gather(*tasks))


def summarize(results: list[Result], start: float, seconds: float) -> dict[str, float]:
    """Step statistics after the warm-up.

    Latency and errors cover requests scheduled in the window; throughput counts every correct
    answer completed in the window, so a server still working off a queue is not undercounted.
    """
    begin, end = start + WARMUP_SECONDS, start + seconds
    window = [r for r in results if r.scheduled >= begin]
    span = seconds - WARMUP_SECONDS
    ok = [r for r in window if r.correct]
    latency = np.array([r.latency_ms for r in ok]) if ok else np.array([np.nan])
    finished = [r for r in results if r.correct and begin <= r.done <= end]
    row = {
        "requests": len(window),
        "offered_rps": len(window) / span,
        "achieved_rps": len(finished) / span,
        "errors": len(window) - len(ok),
        "error_rate": (len(window) - len(ok)) / max(len(window), 1),
        "mismatches": sum(r.status == 200 and not r.correct for r in window),
        "timeouts": sum(r.error.endswith("Timeout") for r in window),
        **{f"p{q}_ms": float(np.nanpercentile(latency, q)) for q in PERCENTILES},
        "max_ms": float(np.nanmax(latency)),
        "server_p50_ms": float(np.nanmedian([r.server_ms for r in ok])) if ok else np.nan,
        "send_lag_p99_ms": float(np.percentile([(r.sent - r.scheduled) * 1000 for r in window], 99))
        if window
        else np.nan,
    }
    return row


def client_for(url: str) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
    return httpx.AsyncClient(base_url=url, timeout=TIMEOUT_SECONDS, limits=limits)


async def reference_of(server: Server, payload: Payload, warmup: int = 20) -> Any:
    """Warm every worker up and keep the answer of a quiet server as the reference."""
    async with client_for(server.url) as client:
        first = await client.post(
            "/v1/lists", content=payload.body, headers={"content-type": "application/json"}
        )
        first.raise_for_status()
        reference = signature(first.content)
        for _ in range(warmup):
            response = await client.post(
                "/v1/lists", content=payload.body, headers={"content-type": "application/json"}
            )
            if signature(response.content) != reference:
                msg = "The service answers differently to the same request"
                raise RuntimeError(msg)
    return reference


def saturated(row: dict[str, float]) -> bool:
    return bool(
        row["error_rate"] > 0.01
        or row["p95_ms"] > 5 * SLO_P95_MS
        or row["achieved_rps"] < 0.8 * row["offered_rps"]
    )


async def step_load(
    server: Server, payload: Payload, sampler: Sampler, rates: tuple[float, ...], seconds: float
) -> list[dict[str, Any]]:
    reference = await reference_of(server, payload)
    rows: list[dict[str, Any]] = []
    for rate in rates:
        async with client_for(server.url) as client:
            started = time.monotonic()
            start, results = await open_loop(client, payload, rate, seconds, reference)
        row: dict[str, Any] = {
            "target": server.name,
            "workers": server.workers,
            "rate": rate,
            **summarize(results, start, seconds),
            **sampler.between(started + WARMUP_SECONDS, started + seconds),
        }
        row["slo_met"] = bool(row["p95_ms"] <= SLO_P95_MS and row["errors"] == 0)
        rows.append(row)
        print(
            f"  {server.name}: {rate:>5.0f}/s -> {row['achieved_rps']:6.1f}/s, "
            f"p50 {row['p50_ms']:7.0f} ms, p95 {row['p95_ms']:7.0f} ms, "
            f"p99 {row['p99_ms']:7.0f} ms, errors {row['errors']}",
            flush=True,
        )
        if saturated(row) and len(rows) >= 2 and saturated(rows[-2]):
            break
        await asyncio.sleep(PAUSE_SECONDS)
    return rows


async def payload_sizes(server: Server, payloads: list[Payload]) -> list[dict[str, Any]]:
    """Sequential requests of growing size: latency and the server's scoring stages."""
    rows: list[dict[str, Any]] = []
    async with client_for(server.url) as client:
        for payload in payloads:
            repeats = 20 if payload.bookings <= 10_000 else 10 if payload.bookings <= 30_000 else 5
            timings = []
            for attempt in range(repeats + 1):
                started = time.perf_counter()
                response = await client.post(
                    "/v1/lists",
                    content=payload.body,
                    headers={"content-type": "application/json"},
                )
                elapsed = (time.perf_counter() - started) * 1000
                response.raise_for_status()
                if attempt == 0:
                    continue
                stages = response.json()["timings_ms"]
                timings.append({"client_ms": elapsed, "server_ms": server_ms(response), **stages})
            table = pd.DataFrame(timings)
            row: dict[str, Any] = {
                "target": server.name,
                "payload": payload.name,
                "bookings": payload.bookings,
                "candidates": payload.candidates,
                "request_mb": len(payload.body) / 1e6,
                "repeats": repeats,
                "client_p50_ms": float(table["client_ms"].median()),
                "client_p95_ms": float(table["client_ms"].quantile(0.95)),
                "client_max_ms": float(table["client_ms"].max()),
                "server_p50_ms": float(table["server_ms"].median()),
            }
            row |= {f"{name}_p50": float(table[name].median()) for name in stages}
            row["parse_validate_p50_ms"] = row["server_p50_ms"] - row["total_ms_p50"]
            rows.append(row)
            print(
                f"  {payload.name}: {payload.bookings} bookings -> "
                f"p50 {row['client_p50_ms']:.0f} ms, max {row['client_max_ms']:.0f} ms",
                flush=True,
            )
    return rows


async def pacing(server: Server, payload: Payload, repeats: int = 30) -> list[dict[str, Any]]:
    """One request at a time, back to back and with pauses: the cost of an idle CPU."""
    rows: list[dict[str, Any]] = []
    async with client_for(server.url) as client:
        for pause in (0.0, PAUSE_BETWEEN_S):
            timings = []
            for _ in range(repeats):
                await asyncio.sleep(pause)
                started = time.perf_counter()
                response = await client.post(
                    "/v1/lists", content=payload.body, headers={"content-type": "application/json"}
                )
                elapsed = (time.perf_counter() - started) * 1000
                scoring = response.json()["timings_ms"]["total_ms"]
                timings.append((elapsed, server_ms(response), scoring))
            values = np.array(timings)
            rows.append(
                {
                    "target": server.name,
                    "pause_ms": pause * 1000,
                    "requests": repeats,
                    "client_p50_ms": float(np.median(values[:, 0])),
                    "server_p50_ms": float(np.median(values[:, 1])),
                    "scoring_p50_ms": float(np.median(values[:, 2])),
                }
            )
    return rows


async def soak(
    server: Server, payload: Payload, sampler: Sampler, rate: float, seconds: float
) -> tuple[pd.DataFrame, dict[str, Any]]:
    reference = await reference_of(server, payload, warmup=5)
    async with client_for(server.url) as client:
        started = time.monotonic()
        start, results = await open_loop(client, payload, rate, seconds, reference)
    frame = pd.DataFrame([asdict(r) for r in results])
    frame["window"] = (np.floor(frame["scheduled"] - start) // 10 * 10).astype(int)
    frame["latency_ms"] = (frame["done"] - frame["scheduled"]) * 1000
    latency = frame[frame["correct"]].groupby("window")["latency_ms"]
    resources = pd.DataFrame(sampler.rows)
    resources = resources[resources["time"].between(started, started + seconds)]
    resources["second"] = resources["time"] - started
    resources["window"] = (resources["second"] // 10 * 10).astype(int)
    by_window = resources.groupby("window")
    table = pd.DataFrame(
        {f"p{q}_ms": latency.quantile(q / 100) for q in (50, 95, 99)}
        | {
            "requests": frame.groupby("window").size(),
            "errors": (~frame["correct"]).groupby(frame["window"]).sum(),
            "cpu_percent": by_window["cpu_percent"].mean(),
            "memory_mb": by_window["memory_mb"].max(),
        }
    )
    table = table.rename_axis("second").reset_index()
    summary = {"rate": rate, "seconds": seconds, **summarize(results, start, seconds)}
    summary["memory_mb_first_minute"] = float(
        resources[resources["second"] < 60]["memory_mb"].max()
    )
    summary["memory_mb_last_minute"] = float(
        resources[resources["second"] >= seconds - 60]["memory_mb"].max()
    )
    return table, summary


def build_payloads(df: pd.DataFrame) -> tuple[Payload, Payload, list[Payload]]:
    """The morning list request, the full active export and synthetic sizes.

    Larger sizes repeat the morning rows with new IDs, so every booking is a candidate: the
    worst case for the scorer. Smaller sizes take the first rows of the morning export.
    """
    as_of = pd.Timestamp(DEMO_DAY)
    day = morning_export(df, as_of, days=14)
    full = morning_export(df, as_of)

    def payload(name: str, export: pd.DataFrame, candidates: int) -> Payload:
        body = json.dumps(request_payload(export, DEMO_DAY), ensure_ascii=False).encode()
        return Payload(name, body, len(export), candidates)

    sized = []
    for size in SIZES:
        copies = -(-size // len(day))
        frames = [day.assign(booking_id=day["booking_id"] + f"-{i}") for i in range(copies)]
        export = pd.concat(frames, ignore_index=True).head(size)
        sized.append(payload(f"{size} броней", export, size))
    morning = payload("утро двух отелей, H = 14", day, len(day))
    everything = payload("все активные брони", full, len(day))
    return morning, everything, sized


def machine() -> dict[str, Any]:
    brand = platform.processor()
    if sys.platform == "darwin":
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    docker = subprocess.run(
        ["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}} {{.ServerVersion}}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    return {
        "platform": platform.platform(),
        "cpu": brand,
        "logical_cpus": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "docker_vm": {"cpus": int(docker[0]), "memory_gb": round(int(docker[1]) / 1e9, 1)}
        if len(docker) == 3
        else None,
        "docker_version": docker[2] if len(docker) == 3 else None,
    }


def plot_steps(table: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for name, part in table.groupby("target", sort=False):
        color = TARGET_COLORS.get(str(name), "#4b5563")
        axes[0].plot(part["offered_rps"], part["p95_ms"], marker="o", color=color, label=name)
        axes[0].plot(
            part["offered_rps"], part["p50_ms"], marker=".", linestyle=":", color=color, alpha=0.7
        )
        axes[1].plot(part["offered_rps"], part["achieved_rps"], marker="o", color=color, label=name)
    axes[0].axhline(
        SLO_P95_MS, color="#aa394b", linestyle="--", linewidth=1, label="SLO: p95 = 1000 мс"
    )
    axes[0].set(
        yscale="log",
        xlabel="Подаваемая нагрузка, RPS",
        ylabel="Задержка, мс (сплошная — p95, пунктир — p50)",
        title="Задержка утреннего запроса (1 391 бронь)",
    )
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    top = float(table["offered_rps"].max()) * 1.05
    axes[1].plot([0, top], [0, top], color="#4b5563", linewidth=1, linestyle=":", label="y = x")
    axes[1].set(
        xlabel="Подаваемая нагрузка, RPS",
        ylabel="Обработано успешно, RPS",
        title="Пропускная способность",
    )
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    save_figure(fig, output, "01_step_load")


def plot_sizes(table: pd.DataFrame, output: Path) -> None:
    synthetic = table[table["payload"].str.endswith("броней")]
    real = table[~table["payload"].str.endswith("броней")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    axes[0].plot(
        synthetic["bookings"], synthetic["client_p50_ms"], marker="o", color=COLORS[0], label="p50"
    )
    axes[0].plot(
        synthetic["bookings"],
        synthetic["client_max_ms"],
        marker=".",
        linestyle=":",
        color=COLORS[0],
        label="максимум",
    )
    axes[0].scatter(
        real["bookings"],
        real["client_p50_ms"],
        color=COLORS[1],
        zorder=3,
        label="реальные выгрузки",
    )
    axes[0].axhline(
        SCORING_LIMIT_S * 1000,
        color="#aa394b",
        linestyle="--",
        linewidth=1,
        label="требование: 10 секунд",
    )
    axes[0].set(
        xscale="log",
        yscale="log",
        xlabel="Броней в запросе",
        ylabel="Задержка запроса, мс",
        title="Задержка от размера выгрузки (docker, 2 CPU)",
    )
    axes[0].legend(fontsize=8)
    stages = {
        "parse_validate_p50_ms": "JSON, контракт и ответ",
        "candidates_ms_p50": "кандидаты",
        "features_ms_p50": "признаки",
        "predict_ms_p50": "CatBoost и калибровка",
        "rank_ms_p50": "ранжирование",
        "explain_ms_p50": "причины (SHAP)",
        "other_ms_p50": "прочее: диагностика, сводки",
    }
    synthetic = synthetic.assign(
        other_ms_p50=synthetic["total_ms_p50"]
        - synthetic[
            [name for name in stages if name.endswith("_ms_p50") and "other" not in name]
        ].sum(axis=1)
    )
    labels = [f"{n:,}".replace(",", " ") for n in synthetic["bookings"]]
    bottom = np.zeros(len(synthetic))
    palette = ("#8a94a3", "#c9a227", "#54a47b", COLORS[0], "#7c5cbf", COLORS[1], "#d6d9de")
    for (column, title), color in zip(stages.items(), palette, strict=True):
        share = synthetic[column].to_numpy() / synthetic["server_p50_ms"].to_numpy()
        axes[1].bar(labels, share, bottom=bottom, color=color, label=title)
        bottom += share
    axes[1].set(
        xlabel="Броней в запросе",
        ylabel="Доля серверного времени (медианы)",
        title="Из чего складывается время на сервере",
    )
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    save_figure(fig, output, "02_payload_size")


def plot_soak(table: pd.DataFrame, summary: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained")
    for column, style in (("p50_ms", ":"), ("p95_ms", "-"), ("p99_ms", "--")):
        label = column.removesuffix("_ms")
        axes[0].plot(table["second"], table[column], linestyle=style, color=COLORS[0], label=label)
    axes[0].axhline(SLO_P95_MS, color="#aa394b", linestyle="--", linewidth=1, label="SLO p95")
    axes[0].set(
        yscale="log",
        xlabel="Секунда теста",
        ylabel="Задержка, мс (окна по 10 секунд)",
        title=f"{summary['rate']:.0f} RPS в течение {summary['seconds'] / 60:.0f} минут",
    )
    axes[0].legend(fontsize=8)
    axes[1].plot(table["second"], table["memory_mb"], color=COLORS[1])
    axes[1].set(
        xlabel="Секунда теста",
        ylabel="Память контейнера, МБ",
        title="Память под постоянной нагрузкой",
        ylim=(0, float(table["memory_mb"].max()) * 1.3),
    )
    save_figure(fig, output, "03_soak")


def redraw(output: Path) -> None:
    """Figures from the tables and manifest of an earlier run."""
    prepare_output(output)
    tables = output / "tables"
    summary = json.loads((output / "manifest.json").read_text(encoding="utf-8"))["soak"]
    plot_steps(pd.read_csv(tables / "step_load.csv"), output)
    plot_sizes(pd.read_csv(tables / "payload_size.csv"), output)
    plot_soak(pd.read_csv(tables / "soak.csv"), summary, output)


@contextmanager
def more_open_files() -> Iterator[None]:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 8192 if hard == resource.RLIM_INFINITY else min(8192, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, wanted), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return found.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--quick", action="store_true", help="short smoke run, not for the report")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument(
        "--plots-only", action="store_true", help="redraw figures from the saved tables"
    )
    args = parser.parse_args()
    if args.plots_only:
        redraw(args.output_dir)
        return
    started = time.perf_counter()
    seconds = 6.0 if args.quick else STEP_SECONDS
    rates = RATES[:3] if args.quick else RATES
    soak_seconds = 20.0 if args.quick else SOAK_SECONDS
    workers = LOCAL_WORKERS[:1] if args.quick else LOCAL_WORKERS
    if not docker_available():
        msg = f"Docker image {IMAGE} not found: run `make docker-build` (Docker must be running)"
        raise SystemExit(msg)
    output = args.output_dir
    prepare_output(output)
    df = load_bookings(download(args.path))
    morning, everything, sized = build_payloads(df)
    steps, sizes, paced = [], [], []
    with more_open_files(), tempfile.TemporaryDirectory() as folder:
        print(f"Docker target: {DOCKER_CPUS} CPU, {DOCKER_MEMORY}, {DOCKER_WORKERS} workers")
        with DockerServer(args.port) as docker, Sampler(docker) as sampler:
            sizes += asyncio.run(payload_sizes(docker, [morning, everything, *sized]))
            paced += asyncio.run(pacing(docker, morning))
            steps += asyncio.run(step_load(docker, morning, sampler, rates, seconds))
        sustainable = [row["rate"] for row in steps if row["slo_met"]]
        soak_rate = max(sustainable) / 2 if sustainable else rates[0]
        print(f"Soak in a fresh container: {soak_rate:g} requests/s for {soak_seconds:.0f} s")
        with DockerServer(args.port) as docker, Sampler(docker) as sampler:
            soak_table, soak_summary = asyncio.run(
                soak(docker, morning, sampler, soak_rate, soak_seconds)
            )
        for count in workers:
            print(f"Local target: {count} workers")
            log = Path(folder) / f"uvicorn-{count}.log"
            with LocalServer(count, args.port + count, log) as local, Sampler(local) as sampler:
                paced += asyncio.run(pacing(local, morning))
                steps += asyncio.run(step_load(local, morning, sampler, rates, seconds))
    step_table, size_table = pd.DataFrame(steps), pd.DataFrame(sizes)
    save_table(step_table, output, "step_load")
    save_table(size_table, output, "payload_size")
    save_table(soak_table, output, "soak")
    save_table(pd.DataFrame(paced), output, "pacing")
    plot_steps(step_table, output)
    plot_sizes(size_table, output)
    plot_soak(soak_table, soak_summary, output)
    capacity = step_table[step_table["slo_met"]].groupby("target", sort=False)["achieved_rps"].max()
    manifest = {
        "machine": machine(),
        "bundle": str(BUNDLE_DIR),
        "image": IMAGE,
        "docker_limits": {"cpus": DOCKER_CPUS, "memory": DOCKER_MEMORY, "workers": DOCKER_WORKERS},
        "payload": {
            "as_of": DEMO_DAY,
            "bookings": morning.bookings,
            "request_mb": round(len(morning.body) / 1e6, 3),
        },
        "step_seconds": seconds,
        "warmup_seconds": WARMUP_SECONDS,
        "arrivals": "Poisson, seed 42 + rate",
        "slo": {"p95_ms": SLO_P95_MS, "errors": 0},
        "max_rate_meeting_slo": {str(name): round(float(rps), 2) for name, rps in capacity.items()},
        "soak": soak_summary,
        "quick": args.quick,
        "versions": {
            name: package_version(name)
            for name in ("fastapi", "uvicorn", "pydantic", "httpx", "catboost", "pandas")
        }
        | {"python": platform.python_version()},
        "total_seconds": round(time.perf_counter() - started),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Load test done in {manifest['total_seconds']} s: {output}")


if __name__ == "__main__":
    main()
