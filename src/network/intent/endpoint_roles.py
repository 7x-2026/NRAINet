"""Bind endpoint roles to explicit, current user clauses before typing values."""
from __future__ import annotations

from itertools import groupby
import re

from network.source_evidence import _malformed_prefixes
from network.source_text import (
    Clause, catalog_names, contains, endpoint_witnesses, entity_mentions, normalize, revised_endpoint,
)
from network.intent.schema import FieldReading
from network.intent.scope_compiler import ScopedRequirement


_FIELDS = ("source", "destination")
_REACHABLE_FROM = re.compile(r"\b(?:is|can be|should be|must be)\s+(?=reachable\s+from\b)", re.I)
_EXAMPLE = re.compile(r"\bfor example\b|\be\.g\.|\bexamples?\s*:|例如|比如|举例|示例", re.I)
_ALTERNATIVE = re.compile(r"\s*(?:or|或者?|还是|/)\s*", re.I)


def align_endpoint_roles(
    requirement: ScopedRequirement, clauses: list[Clause], catalog: list[dict]
) -> ScopedRequirement:
    scope = set(requirement.clause_ids)
    items = {clause.item for clause in clauses if clause.clause_id in scope and clause.item is not None}
    if not scope or len(items) > 1:
        return requirement
    scoped = [clause for clause in clauses
              if clause.clause_id in scope or (clause.revision and clause.item in items)]
    names = catalog_names(catalog)
    spellings = {name: {name} for name in names}
    current: dict[str, tuple[str, Clause, bool]] = {}
    for _, turn_clauses in groupby(scoped, key=lambda clause: clause.turn):
        pairs = {}
        revisions = {field: {} for field in _FIELDS}
        unordered = False
        for clause in turn_clauses:
            statement = _EXAMPLE.split(clause.text, maxsplit=1)[0]
            malformed = _malformed_prefixes(statement)
            witnesses = {**spellings, **{value: {value} for value in malformed}}
            mentions = entity_mentions(statement, witnesses)
            alternative = any(_ALTERNATIVE.fullmatch(statement[left[1]:right[0]])
                              for left, right in zip(mentions, mentions[1:]))
            directed, undirected = endpoint_witnesses(
                _REACHABLE_FROM.sub("", statement), witnesses, allow_reverse=True
            )
            unordered |= bool(undirected) or alternative
            for pair in directed:
                pairs[tuple(pair[field] for field in _FIELDS)] = clause
            if clause.revision:
                for field in _FIELDS:
                    changed, value = revised_endpoint(field, statement, witnesses)
                    if changed:
                        revisions[field][None if alternative else value] = clause
        if pairs or unordered:
            current.clear()
            if len(pairs) == 1 and not unordered:
                (pair, clause), = pairs.items()
                for field, value in zip(_FIELDS, pair):
                    current[field] = (value, clause, False)
        for field, readings in revisions.items():
            if not readings:
                continue
            current.pop(field, None)
            if len(readings) == 1 and None not in readings:
                (value, clause), = readings.items()
                current[field] = (value, clause, True)

    fields = dict(requirement.fields)
    for field, (spelling, clause, revision) in current.items():
        reading = fields.get(field)
        if reading and reading.evidence and any(
            other.turn > clause.turn and (other.item is None or other.item in items)
            and contains(normalize(other.text), normalize(reading.evidence)) for other in clauses
        ):
            # A later reply may resolve an alias using grammar outside the
            # witness recognizer. Never replace evidence from a newer turn.
            continue
        choices = names.get(normalize(spelling), set())
        matches_choice = reading and isinstance(reading.value, str) and reading.value in choices
        if len(choices) > 1 and matches_choice and reading.evidence:
            # An explicit disambiguation within the same clause has priority
            # over its alias, provided both are visible in that user clause.
            if contains(clause.text, reading.value) and contains(reading.evidence, reading.value):
                continue
        malformed = spelling in _malformed_prefixes(clause.text)
        status = "invalid" if malformed else "ambiguous" if len(choices) > 1 else "explicit"
        # Preserve the original exact spelling when its source uses capitals.
        match = re.search(re.escape(spelling), clause.text, re.I)
        value = match[0] if match else spelling
        status_matches = reading and (reading.status == status
                                      or status == "explicit" and reading.status == "inferred")
        value_matches = reading and (reading.value == value or matches_choice)
        evidence_matches = reading and reading.evidence and contains(clause.text, reading.evidence)
        if not (status_matches and value_matches and (not revision or evidence_matches)):
            fields[field] = FieldReading(value=None if status == "ambiguous" else value,
                                         status=status, hardness="hard", evidence=clause.text)
    return requirement.model_copy(update={"fields": fields})
