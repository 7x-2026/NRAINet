"""A v0.3: bounded syntax recovery and explicit partial contracts.

Completion can add closing container delimiters only, never a key, scalar,
decision or receipt. Unknown/invalid readings retain their raw value, status
and hardness outside the API's known-value declaration. No evaluator labels
or case identifiers are consulted by this module.
"""
import copy
import re

from network.verification.rules import intent_parameters
from network.workflow.team_prompts import EVAL_MEMBERS
from network.intent.compiled_interface import (
    CompiledInterface, digest, dump, member_json_text, member_payload,
    normalize_candidate, strict_json,
)


def _is_typed_verdict(item):
    return (isinstance(item, dict) and item.get("verdict") in ("PASS", "FAIL", "N/A")
            and type(item.get("score")) in (int, float) and 0 <= item["score"] <= 10
            and isinstance(item.get("reason"), str) and bool(item["reason"].strip()))


def read_role_result(raw, role):
    """Read a typed result keyed by this member's exact runtime role.

    No role renaming, evaluation wrapper or missing prior proposal is invented.
    The native member transport also permits partial member results.
    """
    text = member_json_text(raw)
    obj = strict_json(text)
    if isinstance(obj, dict) and set(obj) == {"intermediate_output"}:
        nested = obj["intermediate_output"]
        text = nested.strip() if isinstance(nested, str) else dump(nested)
        obj = strict_json(text)
    if not role or role == "member" or not isinstance(obj, dict) or set(obj) != {role}:
        raise ValueError("result is not keyed by the current member's role")
    if not _is_typed_verdict(obj[role]):
        raise ValueError("role result lacks a typed verdict, score and reason")
    return obj, text


def close_container_suffix(text, *, finish_reason, max_closers=4):
    """Complete only an unclosed container suffix after a finished subtree.

    A normal model stop and a closing-container final token are required.
    Incomplete strings/scalars, comma/colon tails, mismatched delimiters,
    extra objects, duplicate keys and non-finite values remain errors.
    """
    if finish_reason != "stop":
        raise ValueError("syntax completion requires a normal model stop")
    text = member_json_text(text)
    if not text.startswith("{") or not text.endswith(("}", "]")):
        raise ValueError("terminal does not end with a completed JSON subtree")
    stack, in_string, escaped = [], False, False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack or stack[-1] != ("{" if char == "}" else "["):
                raise ValueError("mismatched JSON container delimiter")
            stack.pop()
    if in_string or escaped or not 1 <= len(stack) <= max_closers:
        raise ValueError("not a bounded complete-token container suffix")
    suffix = "".join("}" if char == "{" else "]" for char in reversed(stack))
    completed = text + suffix
    strict_json(completed)  # Full grammar, duplicate-key and finite-number checks.
    return completed, suffix


def pending_constraints(intent):
    return [dict(requirement_id=req.requirement_id, field=name,
                 value=copy.deepcopy(reading.value), status=reading.status,
                 hardness=reading.hardness)
            for req in intent.requirements for name, reading in req.fields.items()
            if reading.status not in ("explicit", "inferred")]


def known_declaration(intent):
    # Existing domain projection: only resolved values, all constraint strengths.
    # This is independent of the scorer and has no reference-data input.
    return copy.deepcopy(intent_parameters(intent))


def normalize_partial(candidate, intent):
    """Validate supplied readings, then separate known and pending values."""
    if isinstance(candidate, str):
        candidate = strict_json(candidate)
    expected = known_declaration(intent)
    by_id = {r["requirement_id"]: r for r in expected["requirements"]}
    pending = {(r["requirement_id"], r["field"]): r for r in pending_constraints(intent)}
    if isinstance(candidate, dict) and isinstance(candidate.get("requirements"), list):
        for item in candidate["requirements"]:
            if not isinstance(item, dict) or item.get("requirement_id") not in by_id:
                continue  # The common validator reports malformed/unknown entries.
            rid = item["requirement_id"]
            fields = item.get("fields", item)
            if not isinstance(fields, dict):
                continue
            for (req_id, name), reading in pending.items():
                if rid == req_id and name in fields:
                    by_id[rid][name] = copy.deepcopy(reading["value"])
    normalize_candidate(candidate, expected)
    return known_declaration(intent)


def result_source(output):
    source = next((output[k] for k in ("final_decision", "final_output", "decision")
                   if isinstance(output.get(k), dict)), None)
    return source if source is not None else (output if "final_behavior" in output else output.get("proposal"))


class CompiledInterfaceV3(CompiledInterface):
    def declaration(self, intent):
        return known_declaration(intent)

    def augment_view(self, view, intent):
        return {**view, "pending_constraints": pending_constraints(intent)}

    def render(self, intent, **kwargs):
        block = super().render(intent, **kwargs)
        block = block.replace(
            "including unresolved values for a clarification report",
            "including resolved values only; retain every pending constraint separately")
        return block + (
            "\nA PARTIAL CONTRACT: parameters.requirements contains only resolved values. "
            "Omit missing, ambiguous, invalid or unsupported values from API parameters; "
            "their original readings and hardness remain in pending_constraints and field_status. "
            "Never replace an unresolved value with a guessed correction. "
            "Preserve hardness entries even when their value is pending. "
            "The runtime exports the authoritative pending_constraints alongside the final decision; do not reconstruct or guess those readings. "
            "Omitting an unresolved API value does not remove its constraint or clear a clarification/block gate.")

    def normalize_declaration(self, candidate, intent):
        return normalize_partial(candidate, intent)

    def final_output(self, output):
        result, problem = super().final_output(output)
        if problem or not isinstance(result, dict) or self.compiler.current is None:
            return result, problem
        source = result_source(result)
        if not isinstance(source, dict):
            return result, None
        pending = pending_constraints(self.compiler.current)
        if not pending:
            return result, None
        supplied = source.get("pending_constraints")
        if supplied is not None and supplied != pending:
            self.events.append(dict(kind="pending_constraint_export", status="rejected", raw_pending=copy.deepcopy(supplied)))
            return output, "A pending constraint check: report the CURRENT pending readings and hardness without guessing or dropping them."
        result = copy.deepcopy(result)
        source = result_source(result)
        if supplied is None:
            source["pending_constraints"] = pending
            self.events.append(dict(kind="pending_constraint_export", status="exported", pending_constraints=pending))
        return result, None

    def read_member(self, raw, terminal, event):
        try:
            return member_payload(raw)
        except (ValueError, TypeError):
            pass
        try:
            result = read_role_result(raw, event.get("role"))
            event["mode"] = "role_indexed_json"
            return result
        except (ValueError, TypeError):
            pass
        completed, suffix = close_container_suffix(
            raw, finish_reason=getattr(terminal, "response_metadata", {}).get("finish_reason"))
        try:
            obj, serialized = member_payload(completed)
        except (ValueError, TypeError):
            obj, serialized = read_role_result(completed, event.get("role"))
        event.update(mode="container_completion", appended_suffix=suffix, finish_reason="stop",
                     recovered_payload_sha256=digest(obj))
        return obj, serialized


_TERMINAL_OBJECT_LINE = re.compile(
    r"^[ \t]*(?:(?:Final|Intermediate) Output:[ \t]*)?(\{(?=\s*\"))", re.M)
_INLINE_FIELD_REFERENCE = re.compile(r"\{[ \t]*([A-Za-z_][\w.-]*)[ \t]*:[^{}\r\n]+\}")
_JSON_OBJECT_START = re.compile(r'\{\s*["}]')
_MEMBER_RESULT_KEYS = {
    "intermediate_output", "proposal", "final_decision", "evaluation", "verdict",
    "decision_recommendation", "final_behavior",
}


class SharedMemberDecoder(CompiledInterfaceV3):
    """Read the common member envelope without creating or changing verdicts."""

    def __init__(self):
        super().__init__(None)

    def read_member(self, raw, terminal, event):
        obj, serialized = self._read_terminal(raw, terminal, event)
        # The formatter takes the role from its runtime prompt, never the reply.
        role = event.get("role")
        if role not in EVAL_MEMBERS or role not in obj or "evaluation" not in obj:
            return obj, serialized
        evaluations = obj["evaluation"]
        if not isinstance(evaluations, dict) or role in evaluations:
            raise ValueError("member returned a malformed or duplicate evaluation envelope")
        if not _is_typed_verdict(obj[role]) or any(name in obj for name in EVAL_MEMBERS if name != role):
            raise ValueError("member returned malformed or competing top-level evaluations")
        canonical = {name: value for name, value in obj.items() if name != role}
        canonical["evaluation"] = {**evaluations, role: obj[role]}
        event["relocated_evaluation_role"] = role
        event.setdefault("mode", "lossless_evaluation_placement")
        return canonical, dump(canonical)

    def _read_terminal(self, raw, terminal, event):
        # The legacy fenced path can remove its entire prefix. Reject a mixed
        # bare/fenced reply if that prefix already looks like a JSON object.
        extracted = member_json_text(raw)
        if extracted != raw.strip() and extracted.startswith("{"):
            prefix = raw[:raw.rfind(extracted)]
            if _JSON_OBJECT_START.search(prefix):
                raise ValueError("member has more than one possible terminal object")
        try:
            return super().read_member(raw, terminal, event)
        except (ValueError, TypeError):
            pass

        terminal_match = _TERMINAL_OBJECT_LINE.search(raw)
        if not terminal_match:
            raise ValueError("member has no complete terminal object on a separate line")
        prefix = raw[:terminal_match.start()]
        references = list(_INLINE_FIELD_REFERENCE.finditer(prefix))
        if not references or any(ref[1] in _MEMBER_RESULT_KEYS for ref in references):
            raise ValueError("member prefix is not a plain field reference")
        prose = _INLINE_FIELD_REFERENCE.sub("", prefix)
        if "{" in prose or "}" in prose or prose.count("[") != prose.count("]"):
            raise ValueError("member prefix contains additional structured delimiters")

        suffix = raw[terminal_match.start(1):]
        try:
            result = member_payload(suffix)
        except (ValueError, TypeError):
            result = read_role_result(suffix, event.get("role"))
        event["mode"] = "lossless_terminal_after_field_reference"
        return result
