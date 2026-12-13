"""Apply per-mode admission control and record each SDK HTTP attempt."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, closing, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time

import httpx

from language_models.call_journal import ACTIVE_CALL
from language_models.usage_metrics import Pricing, token_usage


ACTIVE_STREAM = ContextVar("tapay_provider_stream", default=None)


class RequestLimiter:
    """Coordinate all group processes on the same host and model."""
    def __init__(self, section, root=None):
        self.concurrency = int(section["request_concurrency"])
        self.rpm = int(section["rpm"])
        self.tpm = int(section["tpm"])
        self.output_reserve = int(section["tpm_output_reserve"])
        endpoint = section["base_url"].rstrip("/") + "/" + section["deployment_name"]
        key = hashlib.sha256(endpoint.encode()).hexdigest()
        self.directory = (Path(root) if root is not None else Path(tempfile.gettempdir()) / "tapay-llm-limits") / key
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "minute.sqlite3"
        with self._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY AUTOINCREMENT, time REAL, tokens INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS cooldown (id INTEGER PRIMARY KEY, until REAL)")

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.database, timeout=8, isolation_level=None)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _try_slot(self):
        for index in range(self.concurrency):
            handle = (self.directory / f"slot-{index}").open("ab")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
            except BaseException:
                handle.close()
                raise
            else:
                return handle
        return None

    @contextmanager
    def slot(self):
        while (handle := self._try_slot()) is None:
            time.sleep(0.1)
        with handle:
            yield

    @asynccontextmanager
    async def async_slot(self):
        while (handle := self._try_slot()) is None:
            await asyncio.sleep(0.1)
        with handle:
            yield

    def _estimate(self, request):
        body = json.loads(request.content)
        output = body.get("max_tokens") or body.get("max_completion_tokens") or self.output_reserve
        # Text, tool schemas and protocol overhead. UTF-8 length is a
        # conservative local estimate for these text experiment requests.
        budget = len(request.content) + output
        if budget > self.tpm:
            raise ValueError("Estimated request exceeds configured LLM TPM budget")
        return budget, body

    def _reserve(self, tokens):
        with self._transaction() as db:
            now = time.time()
            db.execute("DELETE FROM requests WHERE time <= ?", (now - 60,))
            cooldown = db.execute("SELECT until FROM cooldown WHERE id = 1").fetchone()
            if cooldown and cooldown[0] > now:
                return None, cooldown[0] - now
            count, reserved, earliest = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(tokens), 0), MIN(time) FROM requests").fetchone()
            if count < self.rpm and reserved + tokens <= self.tpm:
                row = db.execute("INSERT INTO requests (time, tokens) VALUES (?, ?)", (now, tokens))
                return row.lastrowid, 0
            # Completions may free unused output reservations before expiry.
            return None, min(0.5, max(0.05, earliest + 60 - now))

    def reserve(self, request):
        tokens, body = self._estimate(request)
        while (entry := self._reserve(tokens))[0] is None:
            time.sleep(entry[1])
        return entry[0], body

    async def async_reserve(self, request):
        tokens, body = self._estimate(request)
        while (entry := await asyncio.to_thread(self._reserve, tokens))[0] is None:
            await asyncio.sleep(entry[1])
        return entry[0], body

    def finish(self, reservation, total, cooldown):
        if total is None and cooldown is None:
            return
        with self._transaction() as db:
            if total is not None:
                db.execute("UPDATE requests SET tokens = ? WHERE id = ?", (total, reservation))
            if cooldown is not None:
                db.execute("INSERT INTO cooldown VALUES (1, ?) ON CONFLICT(id) "
                           "DO UPDATE SET until = max(until, excluded.until)", (cooldown,))


def retry_after(response):
    if response is None or response.status_code not in (429, 503):
        return None
    now = time.time()
    header = response.headers.get("retry-after")
    try:
        milliseconds = response.headers.get("retry-after-ms")
        delay = float(milliseconds) / 1000 if milliseconds is not None else float(header)
        deadline = now + delay
    except (ValueError, TypeError):
        try:
            deadline = parsedate_to_datetime(header or "").timestamp()
        except (ValueError, TypeError, OverflowError):
            return None
    return deadline if math.isfinite(deadline) and deadline > now else None


class RequestTracking:
    def __init__(self, section):
        self.limiter = RequestLimiter(section)
        self.pricing = Pricing(section)
        self.model = section["deployment_name"]
        self.identity = {"provider": section["provider_name"], "llm_mode": section["llm_mode"], "model_id": self.model}

    def start(self, request, reserved):
        reservation, body = reserved
        if body.get("model") != self.model:
            raise ValueError("Request model differs from the selected provider settings")
        return HTTPAttempt(self, request, reservation, streaming=body.get("stream") is True)


class HTTPAttempt:
    def __init__(self, tracking, request, reservation, *, streaming):
        self.tracking, self.reservation, self.streaming = tracking, reservation, streaming
        self.metrics = {**tracking.identity, **token_usage(None),
                        "retry_count": int(request.headers.get("x-stainless-retry-count", "0")),
                        "request_status": "interrupted", "time_to_first_token_seconds": None,
                        "request_latency_seconds": None, "output_tokens_per_second": None,
                        "end_to_end_output_tokens_per_second": None,
                        "started_at": datetime.now(timezone.utc).isoformat(), "finished_at": None,
                        "response_model_id": None, "estimated_cost_cny": None}
        self.active = ACTIVE_CALL.get()
        if self.active:
            journal, call_id = self.active
            self.row = journal.http_start(call_id, request, request_metrics=self.metrics)
        self.started = time.monotonic()

    def handle_response(self, response):
        stream = ACTIVE_STREAM.get()
        if self.streaming and response.is_success and stream is not None:
            stream.attempt, stream.response = self, response
        else:
            self.finish(response)

    def finish(self, response=None, error=None, *, usage=None, model=None, first=None, last=None):
        ended = time.monotonic()
        completed = datetime.now(timezone.utc)
        if response is not None and response.is_success and not self.streaming:
            try:
                body = response.json()
            except (ValueError, httpx.ResponseNotRead):
                body = None
            if isinstance(body, dict) and body.get("choices") and not body.get("error"):
                usage, model = body.get("usage"), body.get("model")
            elif error is None:
                self.metrics["request_status"] = "invalid_response"
        if error is not None:
            status = "stream_error" if response is not None else "transport_error"
        elif not response.is_success:
            status = "http_error"
        elif self.metrics["request_status"] == "invalid_response":
            status = "invalid_response"
        else:
            status = "success"
        self.metrics.update(token_usage(usage))
        duration = ended - self.started
        generation_time = (last - first if self.streaming and first is not None and last is not None
                           else None if self.streaming else duration)
        output = self.metrics["output_tokens"]
        self.metrics.update(
            self.tracking.pricing.estimate(self.metrics, completed),
            request_status=status, response_model_id=model,
            finished_at=completed.isoformat(),
            request_latency_seconds=round(duration, 6),
            time_to_first_token_seconds=round(first - self.started, 6) if first is not None else None,
            output_tokens_per_second=(round(output / generation_time, 5)
                                      if output is not None and generation_time and generation_time > 0 else None),
            end_to_end_output_tokens_per_second=(round(output / duration, 5)
                                                 if output is not None and duration > 0 else None),
        )
        self.tracking.limiter.finish(self.reservation, self.metrics["total_tokens"], retry_after(response))
        if self.active:
            journal, _ = self.active
            journal.http_finish(self.row, self.started, response=response, error=error, request_metrics=self.metrics)


class ManagedHTTPClient(httpx.Client):
    def __init__(self, *, tracking, **kwargs):
        super().__init__(**kwargs)
        self.tracking = tracking

    def send(self, request, *args, **kwargs):
        attempt = self.tracking.start(request, self.tracking.limiter.reserve(request))
        try:
            response = super().send(request, *args, **kwargs)
        except BaseException as error:
            attempt.finish(error=error)
            raise
        attempt.handle_response(response)
        return response


class ManagedAsyncHTTPClient(httpx.AsyncClient):
    def __init__(self, *, tracking, **kwargs):
        super().__init__(**kwargs)
        self.tracking = tracking

    async def send(self, request, *args, **kwargs):
        reservation = await self.tracking.limiter.async_reserve(request)
        attempt = await asyncio.to_thread(self.tracking.start, request, reservation)
        try:
            response = await super().send(request, *args, **kwargs)
        except BaseException as error:
            await asyncio.to_thread(attempt.finish, error=error)
            raise
        await asyncio.to_thread(attempt.handle_response, response)
        return response
