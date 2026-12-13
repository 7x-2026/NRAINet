"""Resolve the selected provider before freezing an experiment."""
from __future__ import annotations

import configparser
from datetime import date, time
import json
import math
from pathlib import Path


WORKTREE = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = WORKTREE / "config/llm_profiles.ini"
MODES = ("flash", "economy", "official")
ARK_URL = "https://ark.cn-beijing.volces.com/api/v3"
OFFICIAL_URL = "https://api.deepseek.com"

# Keep transport settings and non-secret inference parameters in the public
# identity, with the same filter in the launcher and native worker.
PUBLIC_TOKEN_FIELDS = {"max_tokens"}
SECRET_MARKERS = ("key", "secret", "token", "password", "credential", "authorization")


def public_field(name):
    return name in PUBLIC_TOKEN_FIELDS or not any(marker in name.lower() for marker in SECRET_MARKERS)


def has_credential_field(value):
    if isinstance(value, dict):
        for key, child in value.items():
            name = key.lower().replace("_", "").replace("-", "")
            if (name in {"token", "secret", "credential", "credentials"}
                    or name.endswith(("apikey", "accesstoken", "authtoken", "bearertoken",
                                      "clientsecret", "password", "authorization"))
                    or has_credential_field(child)):
                return True
    elif isinstance(value, list):
        return any(has_credential_field(child) for child in value)
    return False


def extra_body(section):
    def reject_constant(_):
        raise ValueError("Non-finite JSON constant")

    try:
        body = json.loads(section.get("extra_body", "{}") or "{}", parse_constant=reject_constant)
    except (TypeError, ValueError):
        raise ValueError("LLM.extra_body must be a JSON object") from None
    if not isinstance(body, dict) or has_credential_field(body):
        raise ValueError("LLM.extra_body must be a JSON object without credentials")
    return body


def _credential_path(filename):
    # The project keeps shared credentials in the main config folder. A
    # standalone checkout can maintain the same file name under its config.
    if WORKTREE.parent.name == ".worktrees":
        return WORKTREE.parent.parent / "config" / filename
    return WORKTREE / "config" / filename


def load_config(runtime_path, provider_path=DEFAULT_PROFILES, mode=None, *, strict=False):
    runtime = configparser.ConfigParser(interpolation=None)
    source = configparser.ConfigParser(interpolation=None)
    if not runtime.read(runtime_path, encoding="utf-8") and strict:
        raise ValueError("Missing public runtime config")
    if not source.read(provider_path, encoding="utf-8") and strict:
        raise ValueError("Missing LLM config")
    if not source.has_section("LLM_MODES"):
        if mode is not None:
            raise ValueError("--llm-mode requires a config with [LLM_MODES]")
        runtime.read_dict({section: dict(source.items(section)) for section in source.sections()})
        return runtime

    selected = mode or source["LLM_MODES"].get("default", "flash").strip()
    if selected not in MODES or not source.has_section("LLM." + selected):
        raise ValueError("Select a configured flash, economy or official mode")
    base = dict(source.items("LLM"))
    values = {**base, **dict(source.items("LLM." + selected))}
    official = selected == "official"
    identity = {
        "provider": "openai_compatible",
        "provider_name": "deepseek_official" if official else "volcengine_ark",
        "llm_mode": selected,
        "base_url": OFFICIAL_URL if official else ARK_URL,
        "api_key_env": "OPENAI_API_KEY" if official else "ARK_API_KEY",
        "api_key_file": str(_credential_path("llm.deepseek-flash.ini" if official else "llm.ark.local.ini")),
    }
    for key, value in identity.items():
        if key in values and values[key] != value:
            raise ValueError(f"LLM.{selected}.{key} conflicts with the selected provider")
    if values.get("api_key"):
        raise ValueError("Use the local credential file or environment variable for the selected mode")
    # Drop the frozen flattened LLM section before resolving again, so a key
    # removed from the source profile is detected on continuation.
    runtime.remove_section("LLM")
    runtime.read_dict({"LLM": {**values, **identity}})
    validate_mode(runtime["LLM"])
    return runtime


def parse_prices(section, field):
    value = tuple(float(part.strip()) for part in section.get(field, "").split(","))
    if len(value) != 3 or any(not math.isfinite(price) or price < 0 for price in value):
        raise ValueError(f"LLM.{field} requires three nonnegative prices")
    return value


def peak_intervals(section):
    return [tuple(time.fromisoformat(part.strip()) for part in window.split("-"))
            for window in section.get("peak_hours", "").split(",") if window.strip()]


def offpeak_dates(section):
    return {date.fromisoformat(value.strip()) for value in section.get("offpeak_dates", "").split(",")
            if value.strip()}


def validate_mode(section):
    if not section.get("llm_mode"):
        return
    for field in ("request_concurrency", "rpm", "tpm", "tpm_output_reserve", "max_tokens"):
        if field == "max_tokens" and field not in section:
            continue
        try:
            valid = int(section[field]) > 0
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"LLM.{field} must be a positive integer")
    if int(section.get("max_tokens", section["tpm_output_reserve"])) >= int(section["tpm"]):
        raise ValueError("LLM.tpm must exceed the reserved per-request output tokens")
    if "top_p" in section and not 0 <= float(section["top_p"]) <= 1:
        raise ValueError("LLM.top_p must be between 0 and 1")
    if section.get("wire_stream", "false").lower() not in {"true", "false"}:
        raise ValueError("LLM.wire_stream must be true or false")
    body = extra_body(section)
    thinking = body.get("thinking")
    if thinking is not None and (not isinstance(thinking, dict) or thinking.get("type") not in {"enabled", "disabled"}):
        raise ValueError("LLM thinking.type must be enabled or disabled")
    # Pass generation settings in their SDK fields and prevent converting an
    # extra_body override into an unrecorded model or request change.
    if set(body) - {"thinking", "reasoning_effort"}:
        raise ValueError("Managed LLM.extra_body accepts thinking and reasoning_effort")
    if "reasoning_effort" in body and body["reasoning_effort"] not in ("none", "low", "high", "max"):
        raise ValueError("LLM reasoning_effort must be none, low, high or max")
    parse_prices(section, "peak_price")
    parse_prices(section, "offpeak_price")
    if any(len(interval) != 2 or interval[0] >= interval[1] for interval in peak_intervals(section)):
        raise ValueError("LLM.peak_hours requires ordered HH:MM-HH:MM intervals")
    offpeak_dates(section)
