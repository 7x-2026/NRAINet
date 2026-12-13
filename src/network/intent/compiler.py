"""Scope-grounded distinctions between a field's value, role and modality."""
from collections import Counter
import re

from network.source_text import normalize
from network.intent.schema import FieldReading
from network.intent.endpoint_roles import align_endpoint_roles
from network.intent.scope_compiler import SYSTEM, ScopeIntentCompiler, compile_intent


PATH_POLICY = re.compile(r"路径|负载均衡|\bpaths?\b|\bload[- ]balanc\w+", re.I)
PHRASE_BOUNDARY = re.compile(r"[，,。!?！？]|\.(?=\s)")
CONDITIONAL = re.compile(r"如果条件允许|若可行|if (?:possible|feasible)", re.I)
OPTIONAL_COUNT = re.compile(
    r"最好|尽量|如果条件允许|若可行|(?:自行|自动)(?:选择|决定|确定)|"
    r"(?:路径数(?:量)?\s*(?:由|交给)\s*(?:系统|你|你们)|由(?:系统|你|你们)\s*(?:选择|决定|确定))|"
    r"\b(?:prefer(?:red|ably)?|ideally|if (?:possible|feasible)|"
    r"(?:the system|you) (?:can|may) (?:choose|decide|select)|"
    r"(?:let|allow) (?:the system|you) (?:to )?(?:choose|decide|select)|"
    r"(?:any|whatever) (?:suitable )?(?:number|count) of paths)\b", re.I,
)
HARD_COUNT = re.compile(r"必须|务必|一定要|\b(?:must|required|mandatory)\b", re.I)
CARRY_FORWARD = re.compile(
    r"(?:其余|其他)(?:的)?(?:要求|需求|约束|条件|字段)?(?:均|都)?(?:保持|维持)?不变|"
    r"(?:retain|keep|leave) (?:all )?(?:the )?(?:other|remaining) "
    r"(?:requirements|constraints|fields|settings)(?: unchanged| as (?:is|they are))?",
    re.I,
)


def _carry_forward_text(text):
    return bool(CARRY_FORWARD.fullmatch(normalize(text).rstrip(".。!！")))


def _apply_pending_count(requirement, clauses):
    if requirement.scheme != "loadbalancing":
        return
    reading = requirement.fields.get("path_count", FieldReading())
    if reading.status != "missing" or reading.value is not None:
        return
    witnesses = []
    for clause in clauses:
        preceding = ""
        for phrase in PHRASE_BOUNDARY.split(clause.text):
            if PATH_POLICY.search(phrase):
                optional = OPTIONAL_COUNT.search(phrase) or CONDITIONAL.fullmatch(preceding)
                witnesses.append((phrase.strip(), bool(optional)))
            preceding = phrase.strip()
    if not witnesses:
        return
    # Only an actual modality in this policy's clauses can make a required but
    # unresolved parameter optional. A count-only revision carries modality.
    hardness = "hard"
    for witness, optional in witnesses:
        if optional:
            hardness = "soft"
        elif HARD_COUNT.search(witness):
            hardness = "hard"
    evidence = reading.evidence or witnesses[-1][0]
    requirement.fields["path_count"] = reading.model_copy(update={"hardness": hardness, "evidence": evidence})


def prepare_draft_v2(draft, clauses, catalog):
    prepared = draft.model_copy(deep=True)
    clause_uses = Counter(clause_id for requirement in prepared.requirements
                         for clause_id in set(requirement.clause_ids))
    for index, requirement in enumerate(prepared.requirements):
        scoped = [clause for clause in clauses if clause.clause_id in requirement.clause_ids]
        unique_scope = [clause for clause in scoped if clause_uses[clause.clause_id] == 1]
        prepared.requirements[index] = align_endpoint_roles(requirement, clauses, catalog)
        _apply_pending_count(prepared.requirements[index], unique_scope)

    unresolved = set(prepared.unresolved_clause_ids)
    revision_turns = set()
    carry_forward_ids = set()
    for clause in clauses:
        if clause.revision and clause_uses[clause.clause_id] == 1 and clause.clause_id not in unresolved:
            revision_turns.add(clause.turn)
        if clause.turn in revision_turns and _carry_forward_text(clause.text):
            carry_forward_ids.add(clause.clause_id)
    prepared.unresolved_clause_ids = [clause_id for clause_id in prepared.unresolved_clause_ids
                                      if clause_id not in carry_forward_ids]
    carry_forward_spans = {normalize(clause.text).rstrip(".。!！")
                           for clause in clauses if clause.clause_id in carry_forward_ids}
    prepared.commitments = [commitment for commitment in prepared.commitments
                            if not (_carry_forward_text(commitment.rule)
                                    and normalize(commitment.evidence).rstrip(".。!！") in carry_forward_spans)]
    return prepared


def compile_intent_v2(draft, clauses, catalog, conversation, previous=None, conversation_start_at=None):
    prepared = prepare_draft_v2(draft, clauses, catalog)
    return compile_intent(prepared, clauses, catalog, conversation, previous, conversation_start_at)


class ScopeIntentCompilerV2(ScopeIntentCompiler):
    instructions = SYSTEM + """
Separate whether the user supplied a value from how binding the constraint is.
A required path count can be missing and hard. A preference or a choice
explicitly delegated to the system may stay soft. Never guess an undecided count.
Assign source/destination by the relation before resolving an alias or address.
“X 对 Y 可达” and “X is reachable from Y” name Y as source and X as destination.
In a scoped correction, “其余要求保持不变” or “retain all other requirements”
preserves the earlier contract. It is a revision directive with no added policy.
"""

    def _prepare_draft(self, draft, clauses, catalog):
        return prepare_draft_v2(draft, clauses, catalog)
