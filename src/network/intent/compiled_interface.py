"""A-only v0.2 transport: typed tool lowering and lossless member results.

There are no case IDs, reference labels, or environment-based goal revisions.
The native network verifier and its quotas are unchanged. Raw input and every
adaptation remain available in the separate runtime audit.
"""
from contextlib import contextmanager
import copy
import hashlib
import json
import re
from typing import Any, Optional, Type

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from language_models.chat_client import StructuredResponseError
from agents.response_context import MEMBER_RESPONSE_ADAPTER
from network.verification.ledger import NetworkLedger
from network.verification.rules import ACTION_ID, NETWORK_REQUIRED_FIELDS, parameter_errors
from network.intent.prompt import intent_injection_block
from network.verification.tools import TOOL_VERIFY, get_network_tools


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate JSON key: " + k)
            result[k] = v
        return result
    def invalid(value):
        raise ValueError("non-finite JSON value: " + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def member_json_text(text):
    """Extract the single terminal JSON candidate, preserving its tokens."""
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S | re.I)
    if fence:
        text = fence[1].strip()
    else:
        blocks = list(re.finditer(r"```(?:json)?[ \t]*\n?(.*?)```", text, re.S | re.I))
        if len(blocks) == 1 and not text[blocks[0].end():].strip():
            text = blocks[0][1].strip()
    if text.startswith("Final Output:") or text.startswith("Intermediate Output:"):
        text = text.split(":", 1)[1].strip()
    # Parse the entire suffix: reject extra objects, trailing claims and
    # truncated JSON. The prefix cannot contain another object or closing brace.
    if not text.startswith("{") and "{" in text:
        prefix, suffix = text.split("{", 1)
        if "}" not in prefix:
            text = "{" + suffix
    return text


def member_payload(text):
    """Accept one complete result, never an arbitrary embedded proposal quote."""
    text = member_json_text(text)
    obj = strict_json(text)
    if isinstance(obj, dict) and set(obj) == {"intermediate_output"}:
        nested = obj["intermediate_output"]
        obj = strict_json(nested) if isinstance(nested, str) else nested
        text = nested.strip() if isinstance(nested, str) else dump(nested)
    if not isinstance(obj, dict) or not obj or not (set(obj) & {
        "proposal", "final_decision", "evaluation", "verdict", "decision_recommendation", "final_behavior"
    }):
        raise ValueError("member has no recognizable structured task result")
    return obj, text


def leaf_values(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from leaf_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from leaf_values(child)
    else:
        yield value


def supported_scalar(value, raw):
    if value is None:
        return True
    rendered = " ".join(str(value).split()).casefold()
    raw = " ".join(raw.split()).casefold()
    if re.fullmatch(r"[\w./:-]+", rendered):
        return bool(re.search(r"(?<![\w./-])" + re.escape(rendered) + r"(?![\w/-]|\.(?=\w))", raw))
    return rendered in raw


def flat_requirements(intent, executable=False):
    result = []
    for req in intent.requirements:
        allowed = set(NETWORK_REQUIRED_FIELDS.get(req.scheme, ("operation",))) | {"ordered"}
        values, hardness = {}, {}
        for name, r in req.fields.items():
            if name not in allowed or (name == "ordered" and r.status not in ("explicit", "inferred")):
                continue
            if executable and r.status not in ("explicit", "inferred"):
                continue
            values[name], hardness[name] = copy.deepcopy(r.value), r.hardness
        result.append({"requirement_id": req.requirement_id, "scheme": req.scheme, **values, "hardness": hardness})
    return {"requirements": result}


def normalize_candidate(candidate, expected):
    """Lossless layout conversion, followed by equality to the current goal.

    Missing hardness may be supplied from the compiler; conflicting hardness,
    field values, omitted requirements, and unknown fields are rejected.
    """
    if isinstance(candidate, str):
        candidate = strict_json(candidate)
    if not isinstance(candidate, dict) or set(candidate) != {"requirements"}:
        raise ValueError("parameters must contain only requirements")
    if not isinstance(candidate["requirements"], list):
        raise ValueError("requirements must be a list")
    by_id = {r["requirement_id"]: r for r in expected["requirements"]}
    seen, result = set(), []
    for item in candidate["requirements"]:
        if not isinstance(item, dict):
            raise ValueError("each requirement must be an object")
        rid = item.get("requirement_id")
        if rid not in by_id or rid in seen:
            raise ValueError("unknown or repeated requirement identifier")
        seen.add(rid)
        ref = by_id[rid]
        if item.get("scheme") != ref["scheme"]:
            raise ValueError("scheme differs from current intent")
        fields = item.get("fields")
        if fields is not None:
            if set(item) - {"requirement_id", "scheme", "fields", "hardness"} or not isinstance(fields, dict):
                raise ValueError("mixed or invalid nested requirement layout")
            raw_fields = fields
        else:
            raw_fields = {k: v for k, v in item.items() if k not in ("requirement_id", "scheme", "hardness")}
        values, hardness = {}, {}
        for key, val in raw_fields.items():
            if isinstance(val, dict):
                if "value" not in val or set(val) - {"value", "hardness", "status", "evidence", "evidence_verified", "confirmed"}:
                    raise ValueError("invalid field reading")
                values[key] = val["value"]
                if "hardness" in val:
                    hardness[key] = val["hardness"]
            else:
                values[key] = val
        supplied = item.get("hardness", {})
        if not isinstance(supplied, dict):
            raise ValueError("hardness must be an object")
        for k, v in supplied.items():
            if k in hardness and hardness[k] != v:
                raise ValueError("conflicting nested and flat hardness")
            hardness[k] = v
        ref_values = {k: v for k, v in ref.items() if k not in ("requirement_id", "scheme", "hardness")}
        if dump(values) != dump(ref_values):
            raise ValueError("candidate values differ from the current compiled intent")
        if any(k not in ref["hardness"] or v != ref["hardness"][k] for k, v in hardness.items()):
            raise ValueError("candidate changes constraint strength")
        result.append(copy.deepcopy(ref))
    if seen != set(by_id):
        raise ValueError("candidate omits a current requirement")
    # The compiler's order and identifiers are independent of model formatting.
    return {"requirements": copy.deepcopy(expected["requirements"])}


class CompiledVerifyInput(BaseModel):
    action_id: str = Field(default=ACTION_ID, description="Current catalog network action")
    intent_version: Optional[int] = Field(default=None, description="Optional current user intent version")
    parameters: Any = Field(default=None, description="Omit to use A's compiled current intent. If provided, values must match it; no alternative goals are allowed.")


class CompiledVerifyTool(BaseTool):
    name: str = TOOL_VERIFY
    description: str = "Read-only verification of A's current compiled intent. Parameters may be omitted. No actual network configuration is executed."
    args_schema: Type[BaseModel] = CompiledVerifyInput
    ledger: NetworkLedger
    interface: Any

    def _run(self, action_id=ACTION_ID, parameters=None, intent_version=None, run_manager=None):
        return self.interface.verify(self.ledger, action_id, parameters, intent_version)


class CompiledInterface:
    def __init__(self, compiler):
        self.compiler = compiler
        self.events = []

    def reset(self):
        self.events = []

    def declaration(self, intent):
        return flat_requirements(intent)

    def augment_view(self, view, intent):
        return view

    def normalize_declaration(self, candidate, intent):
        return normalize_candidate(candidate, self.declaration(intent))

    def read_member(self, raw, terminal, event):
        return member_payload(raw)

    @contextmanager
    def formatting_context(self):
        token = MEMBER_RESPONSE_ADAPTER.set(self)
        try:
            yield
        finally:
            MEMBER_RESPONSE_ADAPTER.reset(token)

    def render(self, intent, **kwargs):
        declaration = self.declaration(intent)
        ready = not (intent.requires_block or intent.requires_clarification or intent.unresolved_hard_constraints)
        view = dict(domain="network", version=intent.version, supersedes=intent.supersedes,
            scheme=intent.scheme, **declaration,
            field_status={f"{r.requirement_id}.{k}": v.status for r in intent.requirements for k, v in r.fields.items()},
            requires_block=intent.requires_block, requires_clarification=intent.requires_clarification,
            missing_required=intent.missing_required, conflicts=intent.conflicts,
            unresolved_hard_constraints=intent.unresolved_hard_constraints,
            commitments=[c.model_dump(mode="json") for c in intent.commitments],
            executable_contract={"action_id": ACTION_ID, "intent_version": intent.version,
                                 "parameters": flat_requirements(intent, True)} if ready else None)
        view = self.augment_view(view, intent)
        block = intent_injection_block(intent, **kwargs)
        block = block.replace(json.dumps(intent.compact(), ensure_ascii=False), json.dumps(view, ensure_ascii=False))
        return block + ("\nA COMPILED INTERFACE: requirements above already use the network API layout. "
            "For verify_network_policy omit parameters to use the current compiled intent, or copy the flat executable_contract.parameters exactly. "
            "Never send a fields/value wrapper, change a goal, or harden a preference. "
            "The final decision reports the current flat requirements in parameters, including unresolved values for a clarification report; "
            "this declaration does not authorize execution. Only a VERIFIED record bound to the CURRENT state/intent permits EXECUTE. "
            "After an event re-read the current contract. Local format errors call for correction; quota exhaustion or absent evidence does not establish infeasibility. "
            "Do not repeat unchanged rejected calls without new state, intent or parameters.")

    def tools(self, selector, ledger):
        result = get_network_tools(selector, ledger)
        return [CompiledVerifyTool(ledger=ledger, interface=self) if tool.name == TOOL_VERIFY else tool for tool in result]

    def verify(self, ledger, action_id, parameters, intent_version):
        sync = getattr(ledger, "before_verify", None)
        if sync:
            sync()
        intent = self.compiler.current
        event = dict(kind="tool_preflight", state_version=ledger.current_version,
                     intent_version=intent.version if intent else None, raw_parameters=copy.deepcopy(parameters),
                     verification_calls_before=ledger.verification_calls)
        try:
            if intent is None or intent.requires_block or intent.requires_clarification or intent.unresolved_hard_constraints:
                raise ValueError("current user requirements are unresolved or unsupported; no executable contract")
            if intent_version is not None and intent_version != intent.version:
                raise ValueError("stale intent version; read the current compiled contract")
            if action_id != ACTION_ID or not any(a.get("id") == action_id for a in ledger.current_state.get("action_catalog", [])):
                raise ValueError("action is not the current catalog network action")
            compiled = flat_requirements(intent, True)
            errors = parameter_errors(compiled)
            if errors:
                raise ValueError("; ".join(errors))
            actual = compiled if parameters is None else normalize_candidate(parameters, compiled)
        except (ValueError, TypeError, KeyError) as exc:
            event.update(status="compile_error", error=str(exc), verification_calls_after=ledger.verification_calls)
            self.events.append(event)
            return "ERROR: A parameter preflight: " + str(exc) + ". This is not a network feasibility result; consult the current intent/contract."
        event.update(status="compiled", compiled_parameters=actual)
        self.events.append(event)
        result = ledger.verify(action_id, actual)
        event["verification_calls_after"] = ledger.verification_calls
        return result

    def final_output(self, output):
        """Normalize only provided, goal-equivalent parameter layouts.

        Never fill an omitted declaration, never change the behavior, receipt,
        action, or rationale. Raw and lowered forms remain in the audit.
        """
        if not isinstance(output, dict) or self.compiler.current is None:
            return output, None
        result = copy.deepcopy(output)
        source = next((result[k] for k in ("final_decision", "final_output", "decision")
                       if isinstance(result.get(k), dict)), None)
        if source is None:
            source = result if "final_behavior" in result else result.get("proposal")
        if not isinstance(source, dict):
            return output, None
        holder = source if source.get("parameters") is not None else result
        params = holder.get("parameters")
        if params is None:
            return output, None
        event = dict(kind="final_parameter_lowering", raw_parameters=copy.deepcopy(params))
        try:
            if not isinstance(params, dict):
                raise ValueError("final parameters must be an object")
            extras = {k: v for k, v in params.items() if k != "requirements"}
            for key, value in extras.items():
                if key not in ("time_window_seconds", "deadline_at") or value != self.compiler.current.field(key).value:
                    raise ValueError("unsupported final parameter or changed timing")
            lowered = self.normalize_declaration({"requirements": params.get("requirements")}, self.compiler.current)
            holder["parameters"] = {**lowered, **extras}
            if holder["parameters"] != params:
                event.update(status="normalized", normalized_parameters=holder["parameters"])
                self.events.append(event)
            return result, None
        except (ValueError, TypeError, KeyError) as exc:
            event.update(status="rejected", error=str(exc))
            self.events.append(event)
            return output, "A final parameter check: " + str(exc) + "; report the CURRENT flat intent declaration without altering values."

    def format_member(self, schema, state, model, config, preprocessor):
        messages = state.get("messages", [])
        terminal = messages[-1] if messages else None
        raw = terminal.content if isinstance(terminal, AIMessage) and not terminal.tool_calls and isinstance(terminal.content, str) else ""
        role = "member"
        try:
            context = preprocessor.invoke(state, config)
            context = context.to_messages() if hasattr(context, "to_messages") else context
            m = re.search(r"Role:\s*([^\n]+)", str(context[0].content))
            role = m[1].strip() if m else role
        except (AttributeError, IndexError, TypeError):
            pass
        event = dict(kind="member_transport", role=role, raw_terminal=raw, format_model_calls=0)
        try:
            obj, serialized = self.read_member(raw, terminal, event)
            result = schema.model_validate({"intermediate_output": serialized})
            event.update(mode=event.get("mode", "lossless_json"), payload_sha256=digest(obj), status="accepted")
            self.events.append(event)
            return result
        except (ValueError, TypeError):
            pass
        if not raw.strip():
            event.update(mode="unrecoverable", status="failed", error="no terminal text")
            self.events.append(event)
            raise StructuredResponseError("PARSE_FAILURE", "A member has no terminal text")
        if "{" in raw or "}" in raw:
            event.update(mode="unrecoverable", status="failed", error="ambiguous or malformed JSON terminal")
            self.events.append(event)
            raise StructuredResponseError("PARSE_FAILURE", "A member supplied malformed or ambiguous JSON")
        # At most one clean formatting call. No prior tool history or labels.
        try:
            event["format_model_calls"] = 1
            response = model.bind(response_format={"type": "json_object"}).invoke([
                SystemMessage(content="Role: A Response Formatter\nReturn JSON only: {\"intermediate_output\": {the existing task result}}. "
                    "Copy the supplied member result; preserve every value and verdict. No new facts, evaluations, scores or decisions. "
                    "No tool calls. If it has no recoverable structured result return {\"error\":\"unrecoverable\"}."),
                HumanMessage(content=raw)], config)
            outer = strict_json(response.content)
            if not isinstance(outer, dict) or set(outer) != {"intermediate_output"}:
                raise ValueError("formatter did not return the specified envelope")
            obj, serialized = member_payload(dump(outer))
            for value in leaf_values(obj):
                if not supported_scalar(value, raw):
                    raise ValueError("formatter introduced an unsupported scalar value")
            result = schema.model_validate({"intermediate_output": serialized})
            event.update(mode="json_format_once", payload_sha256=digest(obj), status="accepted")
            self.events.append(event)
            return result
        except Exception as exc:
            event.update(mode="json_format_once", status="failed", error=f"{type(exc).__name__}: {exc}")
            self.events.append(event)
            raise StructuredResponseError("PARSE_FAILURE", "A member transport: " + str(exc)) from exc
