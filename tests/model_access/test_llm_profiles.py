"""Regressions for provider selection, SSE tool calls, retry audits and limits."""
import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from language_models.profiles import DEFAULT_PROFILES, load_config, public_field
from language_models.call_audit import CallAudit
from language_models.managed_chat import ProviderChatOpenAI
from language_models.usage_metrics import Pricing, summarize_requests, token_usage
from language_models.request_tracking import ManagedAsyncHTTPClient, ManagedHTTPClient, RequestLimiter, RequestTracking


class Answer(BaseModel):
    ok: bool


USAGE = {"prompt_tokens": 250, "completion_tokens": 40, "total_tokens": 290,
         "prompt_tokens_details": {"cached_tokens": 100},
         "completion_tokens_details": {"reasoning_tokens": 10}}


def completion_chunk(model, delta, finish=None, usage=None):
    return {"id": "model-test", "object": "chat.completion.chunk", "created": 1, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "usage": usage}


def sse(model, *, valid=True, finished=True):
    partial = None if not valid else "true}"
    chunks = [
        completion_chunk(model, {"role": "assistant", "reasoning_content": "thinking"}),
        completion_chunk(model, {"tool_calls": [{"index": 0, "id": "tool-1", "type": "function",
                                                 "function": {"name": "Answer", "arguments": '{"ok":'}}]}),
    ]
    if partial:
        chunks.append(completion_chunk(model, {"tool_calls": [{"index": 0, "function": {"arguments": partial}}]}))
    if finished:
        chunks.append(completion_chunk(model, {}, "tool_calls", USAGE))
    data = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=data, headers={"Content-Type": "text/event-stream"})


class ProviderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.config = load_config(ROOT / "config/runtime.ini", DEFAULT_PROFILES)
        self.settings = self.config["LLM"]
        self.model = self.settings["deployment_name"]
        with patch("language_models.request_tracking.RequestLimiter",
                   side_effect=lambda section: RequestLimiter(section, self.folder)):
            self.tracking = RequestTracking(self.settings)

    def build_chat(self, handler, *, retries=0, asynchronous=False):
        mock = httpx.MockTransport(handler)
        audit = CallAudit(self.folder / "audit")
        if asynchronous:
            client = ManagedAsyncHTTPClient(tracking=self.tracking, transport=mock)
            kwargs = {"http_async_client": client}
        else:
            client = ManagedHTTPClient(tracking=self.tracking, transport=mock)
            self.addCleanup(client.close)
            kwargs = {"http_client": client}
        model = ProviderChatOpenAI(model=self.model, api_key="offline-test-key", max_retries=retries,
                                   base_url=self.settings["base_url"], provider_tracking=self.tracking,
                                   wire_stream=True, temperature=0, top_p=0.95, max_tokens=300,
                                   extra_body={"thinking": {"type": "disabled"}}, callbacks=[audit], **kwargs)
        return model, client

    def events(self, kind):
        rows = (self.folder / "audit/events.jsonl").read_text().splitlines()
        return [row for line in rows if (row := json.loads(line))["event"] == kind]

    def test_config_default_can_be_overridden_and_credentials_stay_local(self):
        profile = self.folder / "profile.ini"
        profile.write_text(DEFAULT_PROFILES.read_text().replace("default = flash", "default = economy"))
        economy = load_config(ROOT / "config/runtime.ini", profile)["LLM"]
        flash = load_config(ROOT / "config/runtime.ini", profile, "flash")["LLM"]
        official = load_config(ROOT / "config/runtime.ini", profile, "official")["LLM"]
        self.assertEqual(self.settings["llm_mode"], "flash")
        self.assertEqual(economy["llm_mode"], "economy")
        self.assertEqual(flash["api_key_file"], economy["api_key_file"])
        self.assertEqual(flash["api_key_env"], "ARK_API_KEY")
        self.assertGreater(economy.getint("request_timeout"), flash.getint("request_timeout"))
        self.assertEqual(official["deployment_name"], "deepseek-flash")
        self.assertFalse(public_field("api_key_file"))
        self.assertTrue(public_field("max_tokens"))

    def test_retry_stream_reasoning_usage_and_exact_tool_arguments(self):
        sent = []

        def handle(request):
            sent.append(json.loads(request.content))
            if len(sent) == 1:
                return httpx.Response(429, json={"error": {"message": "rate limited"}},
                                      headers={"Retry-After": "0.01"})
            return sse(self.model)

        chat, _ = self.build_chat(handle, retries=1)
        result = chat.with_structured_output(Answer, include_raw=True).invoke("same prompt")
        self.assertTrue(result["parsed"].ok)
        self.assertEqual(result["raw"].additional_kwargs["reasoning_content"], "thinking")
        self.assertEqual(sent[0], sent[1])
        self.assertEqual(sent[0]["max_tokens"], 300)
        self.assertEqual(sent[0]["temperature"], 0)
        self.assertEqual(sent[0]["top_p"], 0.95)
        self.assertEqual(sent[0]["thinking"], {"type": "disabled"})
        self.assertEqual(sent[0]["model"], self.model)
        rows = [event["request_metrics"] for event in self.events("http_end")]
        self.assertEqual([row["retry_count"] for row in rows], [0, 1])
        self.assertEqual([row["request_status"] for row in rows], ["http_error", "success"])
        self.assertEqual(rows[1]["total_tokens"], 290)
        self.assertEqual(rows[1]["cached_input_tokens"], 100)
        self.assertEqual(rows[1]["reasoning_tokens"], 10)
        self.assertIsNotNone(rows[1]["time_to_first_token_seconds"])
        self.assertEqual([event["success"] for event in self.events("structured_parse")], [True])
        self.assertNotIn("offline-test-key", (self.folder / "audit/events.jsonl").read_text())

    def test_invalid_tool_json_stays_invalid(self):
        chat, _ = self.build_chat(lambda _: sse(self.model, valid=False))
        result = chat.with_structured_output(Answer, include_raw=True).invoke("same prompt")
        self.assertIsNone(result["parsed"])
        self.assertEqual([event["success"] for event in self.events("structured_parse")], [False])

    def test_incomplete_sse_is_a_transport_failure_and_not_replayed(self):
        chat, _ = self.build_chat(lambda _: sse(self.model, finished=False), retries=2)
        with self.assertRaises(httpx.RemoteProtocolError):
            chat.invoke("same prompt")
        rows = self.events("http_end")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["request_metrics"]["request_status"], "stream_error")

    def test_async_calls_have_distinct_journals_and_share_the_concurrency_cap(self):
        self.tracking.limiter.concurrency = 2
        active = peak = 0

        async def handle(_):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.025)
            active -= 1
            return sse(self.model)

        async def run():
            chat, client = self.build_chat(handle, asynchronous=True)
            async with client:
                chain = chat.with_structured_output(Answer)
                return await asyncio.gather(*(chain.ainvoke(str(i)) for i in range(3)))

        self.assertTrue(all(result.ok for result in asyncio.run(run())))
        self.assertEqual(peak, 2)
        self.assertEqual(len({row["call_id"] for row in self.events("http_end")}), 3)
        self.assertEqual(len(self.events("structured_parse")), 3)

    def test_shared_minute_reservation_adjustment_and_slot(self):
        first = self.tracking.limiter
        second = RequestLimiter(self.settings, self.folder)
        first.concurrency = second.concurrency = 1
        first.rpm = second.rpm = 2
        first.tpm = second.tpm = 800
        with first.slot():
            self.assertIsNone(second._try_slot())
        with second.slot():
            ticket, wait = first._reserve(700)
            self.assertEqual(wait, 0)
            self.assertIsNone(second._reserve(400)[0])
            first.finish(ticket, 200, None)
            self.assertIsNotNone(second._reserve(400)[0])
            self.assertIsNone(first._reserve(1)[0])

    def test_beijing_cost_and_weighted_cache_hit_rate(self):
        usage = token_usage(USAGE)
        rates = Pricing(self.settings)
        peak = datetime(2026, 12, 3, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
        offpeak = peak.replace(hour=22)
        self.assertEqual(rates.estimate(usage, peak)["estimated_cost_cny"], 0.000624)
        self.assertEqual(rates.estimate(usage, offpeak)["estimated_cost_cny"], 0.000312)
        row = {**usage, "request_status": "success", "retry_count": 0, "request_latency_seconds": 1.0,
               "time_to_first_token_seconds": 0.1, "output_tokens_per_second": 50.0, **rates.estimate(usage, peak)}
        bigger = {**row, "input_tokens": 750, "cached_input_tokens": 0, "request_latency_seconds": 3.0}
        result = summarize_requests([row, bigger], [True, False], duration=30, wall=40, completed_cases=1)
        self.assertEqual(result["cache_hit_rate"], 0.1)
        self.assertEqual(result["json_parse_success_rate"], 0.5)
        self.assertEqual(result["p95_request_latency_seconds"], 3.0)
