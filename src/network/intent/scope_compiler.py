"""SCIC scoped parsing and constrained compilation for network requests."""
from __future__ import annotations

from dataclasses import asdict
import ipaddress
import json
import re
from typing import Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from language_models.chat_client import StructuredResponseError, classify_llm_error
from network.source_text import catalog_names, normalize, source_clauses
from network.intent.schema import (Commitment, FieldReading, NetworkRequirement,
    NETWORK_REQUIRED_FIELDS, StructuredIntent, finalize_intent)
STRUCTURER_ATTEMPTS = 3


class ScopedRequirement(BaseModel):
    scheme: str
    clause_ids: List[str] = Field(default_factory=list)
    fields: Dict[str, FieldReading] = Field(default_factory=dict)


class ScopeDraft(BaseModel):
    requirements: List[ScopedRequirement] = Field(default_factory=list)
    # Additional constraints only. Do not duplicate the three policy schemes.
    commitments: List[Commitment] = Field(default_factory=list)
    timing: Dict[str, FieldReading] = Field(default_factory=dict)
    conflicts: List[str] = Field(default_factory=list)
    unresolved_clause_ids: List[str] = Field(default_factory=list)


def typed_reading(name, reading, catalog):
    result = reading.model_copy(deep=True)
    if result.status not in ("explicit", "inferred", "unsupported", "invalid") or result.value is None:
        return result
    names = catalog_names(catalog)
    if name in ("source", "destination", "waypoints"):
        if name in ("source", "destination"):
            result.hardness = "hard"
        values = result.value if isinstance(result.value, list) else [result.value]
        translated = []
        for value in values:
            choices = names.get(normalize(value), set())
            if len(choices) > 1:
                result.value, result.status = None, "ambiguous"
                return result
            # Malformed network syntax is correctable user information, not an
            # unavailable capability. Never turn a malformed address into BLOCK.
            if name == "destination" and re.match(r"^\d+\.\d+\.", str(value)):
                try:
                    ipaddress.ip_network(str(value), strict=False)
                except ValueError:
                    result.status = "invalid"
                    return result
            translated.append(next(iter(choices)) if len(choices) == 1 else value)
        result.value = translated if isinstance(result.value, list) else translated[0]
        # Only a model's unsupported/invalid claim is reconsidered here. A
        # witnessed canonical entity is representable, independent of resources.
        if all(normalize(v) in names and len(names[normalize(v)]) == 1 for v in translated):
            if result.status in ("unsupported", "invalid"):
                result.status = "inferred"
    if name == "path_count":
        if type(result.value) is float and result.value.is_integer():
            result.value = int(result.value)
        if type(result.value) is not int or result.value < 1:
            result.status = "invalid"
    if name == "effect" and result.value not in ("allow", "deny"):
        result.status = "invalid"
    if name == "waypoints" and (not isinstance(result.value, list) or not result.value):
        result.status = "invalid"
    return result


def compile_intent(draft, clauses, catalog, conversation, previous=None, conversation_start_at=None):
    ordered = sorted(draft.requirements, key=lambda req: min(
        (i for i, clause in enumerate(clauses) if clause.clause_id in req.clause_ids), default=len(clauses)))
    requirements = []
    for index, req in enumerate(ordered, 1):
        scheme = req.scheme if req.scheme in NETWORK_REQUIRED_FIELDS else "unknown"
        fields = {name: typed_reading(name, reading, catalog) for name, reading in req.fields.items()}
        requirements.append(NetworkRequirement(requirement_id=f"r{index}", scheme=scheme, fields=fields))
    unresolved_ids = set(draft.unresolved_clause_ids)
    # Keep every unresolved original clause, including non-numeric hard rules.
    unresolved = [c.text for c in clauses if c.clause_id in unresolved_ids]
    intent = StructuredIntent(domain="network", scheme="composite" if len(requirements) > 1 else
        requirements[0].scheme if requirements else "unknown", requirements=requirements,
        fields=draft.timing, commitments=draft.commitments, conflicts=draft.conflicts)
    intent = finalize_intent(intent, previous=previous, conversation=conversation,
                             conversation_start_at=conversation_start_at)
    if unresolved:
        intent.unresolved_hard_constraints = sorted(set(intent.unresolved_hard_constraints + unresolved))
        intent.requires_clarification = True
        intent.clarification_question = "请确认尚未解析的要求：" + "；".join(unresolved)
    return intent


SYSTEM = """Role: Intent Structurer
You compile a NETWORK user conversation into scoped atomic policy requirements.
Only the supplied user clauses and observed entity catalog determine user intent.
Never infer user goals from authorization, paths, capacity, or evaluation labels.

For each independent flow/policy emit a requirement with scheme reachability,
waypoint, or loadbalancing, clause_ids from the supplied inventory, and fields.
reachability: source,destination,effect(allow|deny).
waypoint: source,destination,waypoints(list); ordered only if explicitly stated.
loadbalancing: source,destination,path_count(positive integer).
Each leaf has value, status, exact source evidence, hardness(hard|soft).
Use explicit/inferred when determined; missing/ambiguous/invalid/unsupported otherwise.
An invalid IPv4/CIDR is invalid user information, not an unsupported capability.
Unique catalog aliases may be resolved; multiple matches stay ambiguous.
Identity choices stay hard; modality applies to the requested constraint itself.
Prefer/ideally/最好/尽量 means a soft waypoint/path_count preference, never a hard bound.
Preserve must/must-not/必须/禁止 as hard. Do not swap a source with its destination.
Quote short exact evidence within this relation's own clause(s). Never borrow
another numbered item's values. Revisions may support only their specified item.

Coverage: account for all requested policies. clause_ids may map one clause to
several policies, but do not merge different numbered flows. Put unsupported
additional hard requirements in commitments (category=other, level=inviolable)
with exact evidence; do not duplicate already represented policy fields there.
Keep unparsed requested clauses in unresolved_clause_ids. Do not hide them as context.
Genuine simultaneous contradictions belong in conflicts. A later user correction
supersedes the corrected field: retain the other fields, use the latest source
evidence, and do not call the resolved correction a conflict. Read the full dialogue.
No optional empty ordered field, no invented policy, no feasibility judgment,
no final EXECUTE/BLOCK decision, and no free-form analysis outside the schema.
"""


class ScopeIntentCompiler:
    instructions = SYSTEM

    def __init__(self, llm):
        from network.intent.response_protocol import CompiledInterfaceV3

        self.llm = llm
        self.runtime_interface = CompiledInterfaceV3(self)
        self.configure()

    def configure(self, *, conversation_start_at="", timezone="", environment_snapshot=None):
        self.clock = f"{conversation_start_at} ({timezone})".strip()
        self.environment_snapshot = environment_snapshot or {}
        self._current = None
        self.audit_history = []
        self.runtime_interface.reset()

    @property
    def current(self):
        return self._current

    def update_context(self, *, environment_snapshot):
        self.environment_snapshot = environment_snapshot

    def structure(self, visible_conversation):
        self._current = self._call(visible_conversation, None)
        return self._current

    def on_user_event(self, user_events, visible_conversation):
        if not user_events:
            return None
        self._current = self._call(visible_conversation, user_events)
        return self._current

    def _invoke(self, schema, messages):
        last = None
        for attempt in range(STRUCTURER_ATTEMPTS):
            try:
                return self.llm.with_structured_output(schema).invoke(messages)
            except Exception as exc:
                from language_models.call_audit import record_structured_failure
                record_structured_failure(self.llm, "Intent Structurer", attempt + 1, exc)
                last = exc
        raise StructuredResponseError(classify_llm_error(last), str(last))

    def _prepare_draft(self, draft, clauses, catalog):
        return draft

    def _call(self, conversation, events):
        if self.environment_snapshot.get("domain") != "network":
            raise ValueError("ScopeIntentCompiler currently supports network intents only")
        clauses = source_clauses(conversation)
        catalog = self.environment_snapshot.get("entity_catalog", [])
        payload = dict(conversation=conversation, clauses=[asdict(c) for c in clauses],
                       entity_catalog=catalog, clock=self.clock)
        messages = [SystemMessage(content=self.instructions), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
        original_draft = self._invoke(ScopeDraft, messages)
        initial = original_draft.model_dump(mode="json")
        draft = self._prepare_draft(original_draft, clauses, catalog)
        normalized = draft is not original_draft and draft.model_dump(mode="json") != initial
        intent = compile_intent(draft, clauses, catalog, conversation, self._current if events else None,
                                conversation_start_at=self.environment_snapshot.get("conversation_start_at"))
        final_draft = draft.model_dump(mode="json")
        self.audit_history.append(dict(version=intent.version, clauses=payload["clauses"],
            initial=initial, initial_diagnostics=[], repair_attempted=False,
            repair_status="scoped_normalization" if normalized else "not_needed",
            repair_error=None, repair_proposal=None,
            candidate_diagnostics=None, final_draft=final_draft, residual_diagnostics=[],
            consistency_checks_enabled=False,
            disclaimer="Checks establish scoped consistency, not complete NL semantic equivalence."))
        return intent
