"""Transport lifecycle regressions: no real sockets, API calls, or TLS bypass."""
import configparser
import copy
from pathlib import Path
import ssl
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import httpcore
import httpx
from language_models.call_journal import JournalHTTPClient
from language_models.transport import (
    RecoveringHTTPTransport, build_provider_http_client, transport_policy,
)


def configuration(**transport):
    config = configparser.ConfigParser()
    config.read_dict({"LLM": {"request_timeout": "60"},
                      "TRANSPORT": {"trust_env": "false", **transport}})
    return config


class BodyStream(httpx.SyncByteStream):
    def __init__(self, body=b"ok", error=None):
        self.body, self.error, self.closed = body, error, False

    def __iter__(self):
        if self.error:
            raise self.error
        yield self.body

    def close(self):
        self.closed = True


class ScriptTransport(httpx.BaseTransport):
    def __init__(self, responses):
        self.responses = list(responses)
        self.closed = False
        self.requests = []

    def handle_request(self, request):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        self.closed = True


class TLSFailureBackend:
    """Exercise actual httpcore CONNECT/TLS code without opening a socket."""
    def __init__(self, failures):
        self.failures = failures
        self.streams = []

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        stream = ProxyStream(self)
        self.streams.append(stream)
        return stream


class ProxyStream:
    def __init__(self, backend):
        self.backend, self.closed = backend, False

    def read(self, max_bytes, timeout=None):
        return b"HTTP/1.1 200 Connection Established\r\n\r\n"

    def write(self, buffer, timeout=None):
        pass

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        if ssl_context.verify_mode != ssl.CERT_REQUIRED or not ssl_context.check_hostname:
            raise AssertionError("Test must retain TLS verification")
        if self.backend.failures:
            self.backend.failures -= 1
            raise httpcore.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate")
        stream = OriginStream()
        self.backend.streams.append(stream)
        return stream

    def get_extra_info(self, name):
        return False if name == "is_readable" else None

    def close(self):
        self.closed = True


class OriginStream:
    def __init__(self):
        self.closed, self.sent = False, False

    def read(self, max_bytes, timeout=None):
        if self.sent:
            return b""
        self.sent = True
        return b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"

    def write(self, buffer, timeout=None):
        pass

    def get_extra_info(self, name):
        return False if name == "is_readable" else None

    def close(self):
        self.closed = True


class ProviderTransportTests(unittest.TestCase):
    def test_direct_policy_keeps_verification_and_pins_bundle(self):
        config = configuration()
        policy = transport_policy(config)
        self.assertFalse(policy["trust_env"])
        self.assertTrue(policy["tls_verify"])
        self.assertEqual(len(policy["ca_bundle_sha256"]), 64)
        config["TRANSPORT"]["ca_bundle_sha256"] = policy["ca_bundle_sha256"]
        self.assertEqual(transport_policy(config), policy)
        config["TRANSPORT"]["ca_bundle_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256"):
            build_provider_http_client(config)

    def test_unexpected_proxy_policy_is_rejected_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "trust_env=false"):
            build_provider_http_client(configuration(trust_env="true"))

    def test_invalid_limits_and_missing_bundle_fail_before_any_request(self):
        for settings in ({"max_connections": "0"},
                         {"max_connections": "2", "max_keepalive_connections": "3"},
                         {"keepalive_expiry": "nan"}):
            with self.assertRaises(ValueError):
                build_provider_http_client(configuration(**settings))
        with self.assertRaises(FileNotFoundError):
            build_provider_http_client(configuration(ca_bundle="/does/not/exist.pem"))

    def test_client_ignores_environment_and_system_proxies_only_by_explicit_policy(self):
        with patch.dict("os.environ", {"HTTPS_PROXY": "http://proxy.invalid:8888", "ALL_PROXY": "http://proxy.invalid:8888"}), \
                patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8888"}):
            client = build_provider_http_client(configuration())
        try:
            self.assertIsInstance(client, JournalHTTPClient)
            self.assertEqual(client._mounts, {})
            self.assertIsInstance(client._transport, RecoveringHTTPTransport)
            self.assertIs(type(client._transport._current.transport._pool), httpcore.ConnectionPool)
            self.assertEqual(client.timeout, httpx.Timeout(60))
        finally:
            client.close()

    def test_repeated_actual_proxy_tls_failures_do_not_exhaust_pool_then_recover(self):
        backend = TLSFailureBackend(failures=8)
        created = []
        def factory():
            transport = httpx.HTTPTransport(proxy="http://proxy.invalid:8080", retries=0,
                limits=httpx.Limits(max_connections=2, max_keepalive_connections=0))
            transport._pool._network_backend = backend
            created.append(transport)
            return transport
        recovering = RecoveringHTTPTransport(factory)
        with httpx.Client(transport=recovering, trust_env=False,
                          timeout=httpx.Timeout(1, pool=0.01)) as client:
            for _ in range(8):
                with self.assertRaises(httpx.ConnectError):
                    client.get("https://origin.invalid/models")
            # Eight failures exceed the actual two-slot pool. Every failed
            # TLS tunnel was closed and no retry became a PoolTimeout.
            self.assertTrue(all(s.closed for s in backend.streams))
            response = client.get("https://origin.invalid/models")
            self.assertEqual(response.text, "ok")
            self.assertEqual(recovering.statistics()["recycled_pools"], 8)
            self.assertEqual(len(created), 9)  # no hidden automatic retry

    def test_retiring_pool_does_not_close_other_inflight_response(self):
        old_body = BodyStream()
        old = ScriptTransport([httpx.Response(200, stream=old_body), httpx.ConnectError("TLS failure")])
        new = ScriptTransport([httpx.Response(200, stream=BodyStream(b"new"))])
        factory = iter([old, new])
        recovering = RecoveringHTTPTransport(lambda: next(factory))
        with httpx.Client(transport=recovering, trust_env=False) as client:
            pending = client.send(client.build_request("GET", "https://origin.invalid/a"), stream=True)
            with self.assertRaises(httpx.ConnectError):
                client.get("https://origin.invalid/b")
            self.assertFalse(old.closed)
            self.assertEqual(pending.read(), b"ok")
            self.assertTrue(old.closed)
            self.assertEqual(client.get("https://origin.invalid/c").text, "new")
            self.assertEqual(recovering.statistics()["outstanding_responses"], 0)

    def test_read_error_closes_stream_and_retires_generation(self):
        stream = BodyStream(error=httpx.ReadError("response interrupted"))
        old = ScriptTransport([httpx.Response(200, stream=stream)])
        new = ScriptTransport([httpx.Response(200, stream=BodyStream())])
        factory = iter([old, new])
        recovering = RecoveringHTTPTransport(lambda: next(factory))
        with httpx.Client(transport=recovering, trust_env=False) as client:
            with self.assertRaises(httpx.ReadError):
                client.get("https://origin.invalid/a")
            self.assertTrue(stream.closed)
            self.assertTrue(old.closed)
            self.assertEqual(client.get("https://origin.invalid/b").status_code, 200)

    def test_pool_timeout_is_returned_to_sdk_once_then_next_attempt_uses_new_pool(self):
        old = ScriptTransport([httpx.PoolTimeout("pool has no free slots")])
        new = ScriptTransport([httpx.Response(200, stream=BodyStream())])
        factory = iter([old, new])
        recovering = RecoveringHTTPTransport(lambda: next(factory))
        with httpx.Client(transport=recovering, trust_env=False) as client:
            with self.assertRaises(httpx.PoolTimeout):
                client.get("https://origin.invalid/a")
            self.assertEqual(len(old.requests), 1)
            self.assertEqual(len(new.requests), 0)
            self.assertEqual(client.get("https://origin.invalid/a").status_code, 200)

    def test_http_error_status_does_not_reset_healthy_pool_or_add_retries(self):
        raw = ScriptTransport([httpx.Response(429, stream=BodyStream(b"rate limited"))])
        recovering = RecoveringHTTPTransport(lambda: raw)
        with httpx.Client(transport=recovering, trust_env=False) as client:
            response = client.get("https://origin.invalid/a")
            self.assertEqual(response.status_code, 429)
            self.assertEqual(recovering.statistics()["recycled_pools"], 0)
            self.assertEqual(len(raw.requests), 1)

    def test_close_waits_for_response_release_and_is_idempotent(self):
        raw = ScriptTransport([httpx.Response(200, stream=BodyStream())])
        recovering = RecoveringHTTPTransport(lambda: raw)
        response = recovering.handle_request(httpx.Request("GET", "https://origin.invalid/a"))
        recovering.close()
        self.assertFalse(raw.closed)
        response.close()
        response.close()
        recovering.close()
        self.assertTrue(raw.closed)
        self.assertEqual(recovering.statistics()["outstanding_responses"], 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            recovering.handle_request(httpx.Request("GET", "https://origin.invalid/b"))


if __name__ == "__main__":
    unittest.main()
