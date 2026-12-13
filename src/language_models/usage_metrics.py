"""Provider usage, local list-price estimates, and batch telemetry."""
from __future__ import annotations

from datetime import datetime
import json
from math import ceil
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from language_models.profiles import offpeak_dates, parse_prices, peak_intervals


SHANGHAI = ZoneInfo("Asia/Shanghai")


def token_count(*values):
    return next((value for value in values if type(value) is int and value >= 0), None)


def token_usage(raw):
    raw = raw if isinstance(raw, dict) else {}
    prompt = raw.get("prompt_tokens_details") or {}
    completion = raw.get("completion_tokens_details") or {}
    input_tokens = token_count(raw.get("prompt_tokens"))
    output_tokens = token_count(raw.get("completion_tokens"))
    cached = token_count(prompt.get("cached_tokens"), raw.get("prompt_cache_hit_tokens"))
    uncached = token_count(raw.get("prompt_cache_miss_tokens"))
    if input_tokens is not None:
        if cached is None and uncached is not None:
            cached = input_tokens - uncached if uncached <= input_tokens else None
        if cached is not None:
            if cached <= input_tokens:
                uncached = input_tokens - cached
            else:
                cached, uncached = None, None
    total = token_count(raw.get("total_tokens"))
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    return {"input_tokens": input_tokens, "cached_input_tokens": cached, "uncached_input_tokens": uncached,
            "output_tokens": output_tokens, "reasoning_tokens": token_count(completion.get("reasoning_tokens")),
            "total_tokens": total, "cache_hit_rate": cached / input_tokens if cached is not None and input_tokens else None}


class Pricing:
    def __init__(self, section):
        self.peak = parse_prices(section, "peak_price")
        self.offpeak = parse_prices(section, "offpeak_price")
        self.intervals = peak_intervals(section)
        self.holidays = offpeak_dates(section)

    def estimate(self, usage, completed):
        local = completed.astimezone(SHANGHAI)
        peak = (local.weekday() < 5 and local.date() not in self.holidays
                and any(start <= local.time() < end for start, end in self.intervals))
        quantities = [usage[name] for name in ("uncached_input_tokens", "cached_input_tokens", "output_tokens")]
        rates = self.peak if peak else self.offpeak
        cost = (round(sum(number * rate for number, rate in zip(quantities, rates)) / 1_000_000, 12)
                if all(number is not None for number in quantities) else None)
        return {"price_window": "peak" if peak else "offpeak", "estimated_cost_cny": cost}


def _average(values):
    return mean(values) if values else None


def _peak_inflight(rows):
    changes = []
    for row in rows:
        start, end = row.get("started_at"), row.get("finished_at")
        if start and end and start < end:
            changes.extend(((start, 1), (end, -1)))
    active = peak = 0
    for _, change in sorted(changes):
        active += change
        peak = max(active, peak)
    return peak if changes else None


def summarize_requests(rows, parse_results, *, duration, wall, completed_cases):
    successes = [row for row in rows if row["request_status"] == "success"]
    latencies = sorted(row["request_latency_seconds"] for row in successes)
    speeds = [row["output_tokens_per_second"] for row in successes if row["output_tokens_per_second"] is not None]
    effective_speeds = [row["end_to_end_output_tokens_per_second"] for row in successes
                        if row.get("end_to_end_output_tokens_per_second") is not None]
    ttfts = [row["time_to_first_token_seconds"] for row in successes if row["time_to_first_token_seconds"] is not None]
    cache_rows = [row for row in rows if row["input_tokens"] is not None and row["cached_input_tokens"] is not None]
    total_cache_input = sum(row["input_tokens"] for row in cache_rows)
    priced = [row["estimated_cost_cny"] for row in rows if row["estimated_cost_cny"] is not None]
    totals = {}
    for key in ("input_tokens", "cached_input_tokens", "uncached_input_tokens",
                "output_tokens", "reasoning_tokens", "total_tokens"):
        known = [row[key] for row in rows if row[key] is not None]
        totals[key] = {"tokens": sum(known) if known else None, "reported_attempts": len(known)}

    def percentile(fraction):
        return latencies[ceil(fraction * len(latencies)) - 1] if latencies else None

    return {
        "http_attempts": len(rows), "http_successes": len(successes),
        "observed_peak_inflight_requests": _peak_inflight(rows),
        "api_request_success_rate": len(successes) / len(rows) if rows else None,
        "http_retries": sum(row["retry_count"] > 0 for row in rows),
        "structured_parse_attempts": len(parse_results), "structured_parse_successes": sum(parse_results),
        "json_parse_success_rate": sum(parse_results) / len(parse_results) if parse_results else None,
        "token_totals": totals, "cache_reported_attempts": len(cache_rows),
        "cache_reported_input_tokens": total_cache_input,
        "cache_hit_rate": (sum(row["cached_input_tokens"] for row in cache_rows) / total_cache_input
                           if total_cache_input and total_cache_input == totals["input_tokens"]["tokens"] else None),
        "mean_request_latency_seconds": _average(latencies),
        "p50_request_latency_seconds": percentile(0.50), "p95_request_latency_seconds": percentile(0.95),
        "mean_time_to_first_token_seconds": _average(ttfts), "ttft_samples": len(ttfts),
        "mean_output_tokens_per_second": _average(speeds), "generation_speed_samples": len(speeds),
        "mean_end_to_end_output_tokens_per_second": _average(effective_speeds),
        "completed_cases": completed_cases, "active_seconds": duration, "wall_seconds": wall,
        "cases_per_minute": completed_cases / duration * 60 if duration else None,
        "estimated_cost_cny": round(sum(priced), 12) if priced else None, "priced_attempts": len(priced),
    }


def _events(directory):
    for path in sorted(directory.glob("cases/*/attempts/*/call_audit/events.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # An interrupted writer can leave an incomplete final line.
                if line.endswith("\n"):
                    yield json.loads(line)


def _request_records(directory):
    pending, rows, parses = {}, [], []
    for event in _events(directory):
        if event["event"] == "http_start" and "request_metrics" in event:
            pending[event["id"]] = event["request_metrics"]
        elif event["event"] == "http_end" and "request_metrics" in event:
            pending.pop(event["id"], None)
            rows.append(event["request_metrics"])
        elif event["event"] == "structured_parse":
            parses.append(event["success"])
    return rows + list(pending.values()), parses


def batch_provider_metrics(batch, protocol, state, *, finished_at):
    """Read the durable per-attempt audit, including calls interrupted before a terminal sample."""
    batch = Path(batch)
    started = datetime.fromisoformat(state["started_at"])
    ended = datetime.fromisoformat(finished_at)
    current_start = datetime.fromisoformat(state.get("resumed_at", state["started_at"]))
    active = max(0, (ended - current_start).total_seconds())
    for path in (batch / "logs").glob("resume_*.json"):
        previous = json.loads(path.read_text())["previous_state"]
        if previous.get("finished_at"):
            previous_start = previous.get("resumed_at", previous["started_at"])
            active += max(0, (datetime.fromisoformat(previous["finished_at"])
                              - datetime.fromisoformat(previous_start)).total_seconds())
    wall = max(0, (ended - started).total_seconds())
    all_rows, all_parses, groups = [], [], {}
    for group in protocol["group_order"]:
        rows, parses = _request_records(batch / group)
        all_rows.extend(rows)
        all_parses.extend(parses)
        groups[group] = summarize_requests(rows, parses, duration=None, wall=None,
                                          completed_cases=state["groups"][group]["completed_cases"])
    section = protocol["public_config"]["LLM"]
    summary = summarize_requests(all_rows, all_parses, duration=active, wall=wall,
                                 completed_cases=sum(group["completed_cases"] for group in groups.values()))
    return {"provider": section["provider_name"], "model_id": section["deployment_name"],
            "llm_mode": section["llm_mode"], "state": state["state"],
            "configured_limits": {key: int(section[key]) for key in ("request_concurrency", "rpm", "tpm")},
            "throughput_unit": "terminal group–case executions per active minute",
            "price_basis": "CNY list price at local response completion, before resource package and invoice adjustments",
            "latency_basis": "successful HTTP attempts; excludes limiter and retry waits",
            "generation_speed_basis": "stream output tokens / first-to-last token interval; nonstream output tokens / full request latency",
            "json_parse_basis": "schema parses of returned structured responses",
            "summary": summary, "groups": groups}
