"""Verified, explicitly direct transport with recovery after connection failure.

This changes connection lifecycle only. It does not retry a request, alter model
parameters, disable TLS checks, or turn failed calls into successful samples.
The SDK remains responsible for its configured retry policy.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
import ssl
import threading
from typing import Callable

import certifi
import httpx

from language_models.call_journal import JournalHTTPClient


PROTOCOL = "verified-direct-recovering-pool-v1"
_RECYCLE_ERRORS = (
    httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
    httpx.ReadError, httpx.ReadTimeout, httpx.WriteError, httpx.WriteTimeout,
    httpx.RemoteProtocolError,
)


def transport_policy(config) -> dict:
    """Return public settings; fail on an unverified or ambiguous route policy."""
    sec = config["TRANSPORT"] if config.has_section("TRANSPORT") else {}
    trust_env = str(sec.get("trust_env", "false")).strip().lower()
    if trust_env not in ("false", "no", "off", "0"):
        raise ValueError("This transport protocol requires explicit trust_env=false")
    ca = Path(sec.get("ca_bundle", certifi.where())).expanduser().resolve(strict=True)
    if not ca.is_file():
        raise ValueError("TLS CA bundle is not a file")
    digest = hashlib.sha256(ca.read_bytes()).hexdigest()
    if sec.get("ca_bundle_sha256") and sec["ca_bundle_sha256"] != digest:
        raise ValueError("TLS CA bundle differs from the frozen SHA256")
    maximum = int(sec.get("max_connections", 100))
    keepalive = int(sec.get("max_keepalive_connections", 20))
    expiry = float(sec.get("keepalive_expiry", 5))
    if maximum < 1 or not 0 <= keepalive <= maximum:
        raise ValueError("Invalid HTTP connection limits")
    if not math.isfinite(expiry) or expiry < 0:
        raise ValueError("Invalid HTTP keepalive expiry")
    return {"protocol": PROTOCOL, "route": "direct", "trust_env": False,
            "tls_verify": True, "ca_bundle": str(ca), "ca_bundle_sha256": digest,
            "max_connections": maximum, "max_keepalive_connections": keepalive,
            "keepalive_expiry": expiry, "transport_retries": 0,
            "recovery": "retire failed pool; no extra request retry"}


@dataclass(eq=False)
class _Generation:
    transport: httpx.BaseTransport
    outstanding: int = 0
    retired: bool = False
    closed: bool = False


class _TrackedStream(httpx.SyncByteStream):
    def __init__(self, stream, release, retire):
        self._stream, self._release, self._retire = stream, release, retire
        self._closed = False
        self._lock = threading.Lock()

    def __iter__(self):
        try:
            yield from self._stream
        except _RECYCLE_ERRORS:
            self._retire()
            raise
        finally:
            self.close()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._stream.close()
        finally:
            self._release()


class RecoveringHTTPTransport(httpx.BaseTransport):
    """Retire a damaged pool, while allowing existing responses to finish.

    A failed CONNECT/TLS attempt can occupy a proxy pool slot in affected
    httpcore versions. Merely retrying the same pool can eventually yield only
    PoolTimeout. A new generation is used by the *next* SDK attempt. A retired
    generation closes only after its in-flight response streams have closed.
    """
    def __init__(self, factory: Callable[[], httpx.BaseTransport]):
        self._factory = factory
        self._lock = threading.RLock()
        self._current = _Generation(factory())
        self._generations = [self._current]
        self._closed = False
        self._recycles = 0

    def _close_ready(self, generation):
        # Called while holding the lifecycle lock. Closing is local pool cleanup,
        # not another network request, and cannot race with generation selection.
        if generation.retired and generation.outstanding == 0 and not generation.closed:
            generation.closed = True
            generation.transport.close()
            self._generations.remove(generation)

    def _retire(self, generation):
        with self._lock:
            if not generation.retired:
                generation.retired = True
                if generation is self._current and not self._closed:
                    self._current = _Generation(self._factory())
                    self._generations.append(self._current)
                    self._recycles += 1
            self._close_ready(generation)

    def _release(self, generation):
        with self._lock:
            generation.outstanding -= 1
            self._close_ready(generation)

    def handle_request(self, request):
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot send through a closed provider transport")
            generation = self._current
            generation.outstanding += 1
        try:
            response = generation.transport.handle_request(request)
        except _RECYCLE_ERRORS:
            try:
                self._retire(generation)
            finally:
                self._release(generation)
            raise
        except BaseException:
            self._release(generation)
            raise
        response.stream = _TrackedStream(response.stream,
            lambda: self._release(generation), lambda: self._retire(generation))
        return response

    def statistics(self):
        with self._lock:
            return {"recycled_pools": self._recycles,
                    "outstanding_responses": sum(g.outstanding for g in self._generations),
                    "live_generations": len(self._generations), "closed": self._closed}

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for generation in list(self._generations):
                generation.retired = True
                self._close_ready(generation)


def build_provider_http_client(config, *, client_type=JournalHTTPClient, asynchronous=False, **kwargs):
    """Keep journaling and SDK timeouts, with verified direct routing frozen."""
    policy = transport_policy(config)
    context = ssl.create_default_context(cafile=policy["ca_bundle"])
    if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
        raise ValueError("TLS certificate and hostname verification must remain enabled")
    limits = httpx.Limits(max_connections=policy["max_connections"],
                         max_keepalive_connections=policy["max_keepalive_connections"],
                         keepalive_expiry=policy["keepalive_expiry"])
    def factory():
        return httpx.HTTPTransport(verify=context, trust_env=False, proxy=None,
                                  limits=limits, retries=0)
    timeout = float(config["LLM"].get("request_timeout", 60))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid provider request timeout")
    transport = (httpx.AsyncHTTPTransport(verify=context, trust_env=False, limits=limits, retries=0)
                 if asynchronous else RecoveringHTTPTransport(factory))
    client = client_type(verify=context, trust_env=False, transport=transport,
                         limits=limits, timeout=timeout, **kwargs)
    client.provider_transport_policy = policy
    return client
