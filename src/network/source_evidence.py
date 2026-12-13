"""Check the user evidence for the endpoint and count fields of a proposal."""

from copy import deepcopy
import ipaddress
import re

from network.source_text import (
    catalog_names, contains, endpoint_witnesses, entity_mentions, normalize, revised_endpoint, source_clauses,
)


SOURCE_EVIDENCE_INSTRUCTIONS = """
For each demand, include findings for source and destination, and for path_count if
the scheme is loadbalancing. Each finding contains the candidate's requirement_id,
the field, and a verbatim quote from a current user turn as evidence. Quote the
relevant clause, not the candidate or tool output. For a correction, cite the
current user choice. An alias that denotes multiple entities is unresolved unless
the user explicitly makes a unique choice. A path count has to be stated for the
current demand. A rule number, environment capacity or example count is not a user
choice. Use issue="UNRESOLVED" for a genuinely unresolved user value, and
disposition="USER_UNRESOLVED" when it requires a question to the user. Use
disposition="CANDIDATE_MISMATCH" when a known user choice differs from the
candidate. If the review cannot find a quote, leave the evidence absent.
"""

_SUPPORTED_SCHEMES = {"reachability", "waypoint", "loadbalancing"}
_WORD_COUNTS = dict(zip(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"),
    range(1, 13),
))
_WORD_COUNTS.update(dict(zip("一二三四五六七八九十", range(1, 11))))
_WORD_COUNTS["两"] = 2
_COUNT = r"(?:[1-9][0-9]*|" + "|".join(_WORD_COUNTS) + r")"
_PATH_UNIT = r"(?:\s*(?:条|个)\s*路径|\s+(?:network\s+)?paths?\b)"
_BEFORE_PATH = re.compile(rf"(?<![\w./+-])({_COUNT}){_PATH_UNIT}|(?<=[\u4e00-\u9fff])({_COUNT}){_PATH_UNIT}", re.I)
_AFTER_COUNT = re.compile(
    rf"(?:\b(?:path\s+count|number\s+of\s+paths)\s*(?:is|of|=|:|to)\s*"
    rf"|路径(?:数量|数目|数)\s*(?:为|是|设为|改为|[:：=])\s*)({_COUNT})(?![0-9A-Za-z.])", re.I,
)
_ALTERNATIVE_COUNT = re.compile(rf"({_COUNT})\s*(?:或|或者|到|至|-|\bor\b|\bto\b)\s*({_COUNT}){_PATH_UNIT}", re.I)
_COUNT_SCOPE = re.compile(r"负载均衡|路径(?:数量|数目|数)|\bload[\s-]?balanc\w*|\bpath\s+count\b|\bnumber\s+of\s+paths\b", re.I)
_UNDECIDED = re.compile(r"未定|未(?:指定|确定)|没(?:确定|决定|指定|给)|不确定|待定|尚不明确|"
                        r"\b(?:undecided|unknown|unspecified|not\s+(?:yet\s+)?(?:specified|decided|determined|chosen|provided))\b", re.I)
_EXPLICIT_CHOICE = re.compile(r"\b(?:means|specifically|i mean|choose|use)\b|指的是|具体指|选择|改为|即", re.I)
_IPV4_ADDRESS = r"[0-9]+(?:\.[0-9]+){3}"
_IPV4_PREFIX = re.compile(rf"(?<![A-Za-z0-9_./-]){_IPV4_ADDRESS}/[+-]?[0-9]+"
                          r"(?![A-Za-z0-9_/]|-(?!>)|\.[A-Za-z0-9_])")
_INITIAL_IPV4_ADDRESS = re.compile(rf"{_IPV4_ADDRESS}(?![0-9]|\.[0-9])")
_EXAMPLE = re.compile(r"\bfor example\b|\be\.g\.|\bexamples?\s*:|例如|比如|举例|示例", re.I)


_UNCHANGED_SCOPE = re.compile(r"retain all other requirements[.。]?|其余要求保持不变[.。]?", re.I)


def _count_value(text):
    return int(text) if text.isdecimal() else _WORD_COUNTS[text.casefold()]


def _path_counts(text):
    counts = {_count_value(first or second) for first, second in _BEFORE_PATH.findall(text)}
    counts.update(_count_value(match[1]) for match in _AFTER_COUNT.finditer(text))
    for match in _ALTERNATIVE_COUNT.finditer(text):
        counts.update((_count_value(match[1]), _count_value(match[2])))
    return counts


def _latest_field_revision(clauses, requirement_id, field, names):
    index = re.fullmatch(r"r([1-9][0-9]*)", requirement_id)
    if index is None:
        return None
    for clause in reversed(clauses):
        if not clause.revision or clause.item != int(index[1]):
            continue
        if field == "path_count":
            changed = bool(_COUNT_SCOPE.search(clause.text) or _path_counts(clause.text))
        else:
            changed, _ = revised_endpoint(field, clause.text, names)
        if changed:
            return clause
    return None


def _malformed_prefixes(quote):
    malformed = set()
    for prefix in _IPV4_PREFIX.findall(quote):
        try:
            ipaddress.IPv4Network(prefix, strict=False)
        except ValueError:
            malformed.add(prefix)
    return malformed


def _malformed_endpoint_quote(row, field, findings, clauses, names):
    """Identify an invalid literal only in the current requirement's endpoint slot."""
    index = re.fullmatch(r"r([1-9][0-9]*)", row["requirement_id"])
    item = int(index[1]) if index else None
    other = "destination" if field == "source" else "source"
    counterpart = row.get(other)
    spellings = {name: {name} for name in names}
    for finding in findings:
        quote = finding.get("evidence")
        if not isinstance(quote, str):
            continue
        malformed = _malformed_prefixes(quote) - names.keys()
        if not malformed:
            continue
        # The invalid strings serve as lexical witnesses only. They are not
        # valid endpoint choices and are never added to the catalog.
        witnesses = {**spellings, **{value: {value} for value in malformed}}
        for clause in clauses:
            # The shared scanner also reads the first octet of a leading IPv4
            # address as an item number. Here it is an unnumbered clause.
            clause_item = None if _INITIAL_IPV4_ADDRESS.match(clause.text) else clause.item
            if clause_item is not None and clause_item != item:
                continue
            statement = _EXAMPLE.split(clause.text, maxsplit=1)[0]
            if quote not in statement:
                continue
            if clause.revision:
                revised, spelling = revised_endpoint(field, statement, witnesses)
                if revised:
                    if spelling in malformed:
                        return quote
                    continue
            pairs, _ = endpoint_witnesses(statement, witnesses, allow_reverse=True)
            choices = {
                pair[field] for pair in pairs
                if clause_item is not None
                or (isinstance(counterpart, str) and counterpart in names.get(pair[other], {pair[other]}))
            }
            if len(choices) == 1 and choices <= malformed:
                return quote
    return None


def _endpoint_choices(field, quote, clause, names):
    # Keep the spelling in the grammatical position even when it has multiple
    # catalog matches; canonicalizing first would drop ambiguous mentions.
    spellings = {name: {name} for name in names}
    revised, spelling = revised_endpoint(field, clause, spellings)
    if revised:
        candidates = {spelling} if spelling and contains(normalize(quote), spelling) else set()
    else:
        directed, _ = endpoint_witnesses(clause, spellings, allow_reverse=True)
        if directed:
            candidates = {pair[field] for pair in directed if contains(normalize(quote), pair[field])}
        else:
            tokens = {spelling for _, _, spelling in entity_mentions(normalize(quote), spellings)}
            if len(tokens) > 1:
                return set()
            candidates = tokens
    choices = set().union(*(names.get(spelling, set()) for spelling in candidates))
    if len(choices) > 1 and len(candidates) == 1 and _EXPLICIT_CHOICE.search(clause):
        chosen = set().union(*(names[spelling] for _, _, spelling in entity_mentions(normalize(quote), spellings)
                               if spelling in names and len(names[spelling]) == 1))
        if len(chosen) == 1 and chosen <= choices:
            return chosen
    return choices


def _observed_choices(field, quote, clauses, names, finding):
    if field == "path_count":
        counts = set().union(*(_path_counts(clause) for clause in clauses))
        quoted_counts = _path_counts(quote)
        if len(counts) == 1 and counts == quoted_counts:
            return counts, False
        unresolved = (len(counts) > 1 and bool(quoted_counts)
                      or not counts and bool(_COUNT_SCOPE.search(quote))
                      and (_UNDECIDED.search(quote) or finding.get("issue") == "UNRESOLVED"))
        return set(), bool(unresolved)
    choices = set().union(*(_endpoint_choices(field, quote, clause, names) for clause in clauses))
    field_label = r"源(?:端点|位置|节点)?|\bsource\b" if field == "source" else r"目标|目的|\bdestination\b"
    omitted = not choices and _UNDECIDED.search(quote) and re.search(field_label, quote, re.I)
    return choices, len(choices) > 1 or bool(omitted)


def _scoped_revision_quote(quote, latest_revision, turns):
    """Reduce a verified full revision quote to its one field-setting clause."""
    if latest_revision is None or latest_revision.turn > len(turns) or quote not in turns[latest_revision.turn - 1]:
        return quote
    parts = re.split(r"[；;]", quote, maxsplit=1)
    if (len(parts) == 2 and parts[0].strip() == latest_revision.text
            and _UNCHANGED_SCOPE.fullmatch(parts[1].strip())):
        return latest_revision.text
    return quote


def _field_status(row, field, findings, turns, clauses, names, *, recognize_malformed_prefixes,
                  allow_full_revision_quote):
    latest_revision = _latest_field_revision(clauses, row["requirement_id"], field, names)
    revision = latest_revision.turn if latest_revision else 0
    if recognize_malformed_prefixes and field != "path_count":
        current = clauses[clauses.index(latest_revision):] if latest_revision else clauses
        malformed_quote = _malformed_endpoint_quote(row, field, findings, current, names)
        if malformed_quote is not None:
            return "USER_UNRESOLVED", {"requirement_id": row["requirement_id"], "field": field,
                                       "evidence": malformed_quote, "issue": "UNRESOLVED"}
    for finding in findings:
        quote = finding.get("evidence")
        if not isinstance(quote, str) or not quote.strip() or not any(quote in turn for turn in turns):
            continue
        scoped_quote = _scoped_revision_quote(quote, latest_revision, turns) if allow_full_revision_quote else quote
        cited = [clause.text for clause in clauses if clause.turn >= revision and scoped_quote in clause.text]
        if not cited and revision:
            continue
        choices, unresolved = _observed_choices(field, scoped_quote, cited or [scoped_quote], names, finding)
        verified = {"requirement_id": row["requirement_id"], "field": field, "evidence": quote}
        if unresolved:
            return "USER_UNRESOLVED", {**verified, "issue": "UNRESOLVED"}
        if len(choices) == 1:
            value = row.get(field)
            matching = value in choices if isinstance(value, str) or type(value) is int else False
            return ("SUPPORTED" if matching else "CANDIDATE_MISMATCH"), verified
    return "EVIDENCE_MISSING", {"requirement_id": row["requirement_id"], "field": field, "evidence": ""}


def check_source_evidence(ledger, proposal, review, *, recognize_malformed_prefixes=False,
                          allow_full_revision_quote=False):
    """Check only the source-sensitive values in the existing candidate."""
    parameters = proposal.get("parameters") if isinstance(proposal, dict) else None
    rows = parameters.get("requirements") if isinstance(parameters, dict) else None
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or not isinstance(row.get("scheme"), str) or row["scheme"] not in _SUPPORTED_SCHEMES
        or not isinstance(row.get("requirement_id"), str) or not row["requirement_id"] for row in rows
    ) or len({row["requirement_id"] for row in rows}) != len(rows):
        return {"status": "EVIDENCE_MISSING", "findings": []}
    raw = review.get("findings") if isinstance(review, dict) else None
    findings_by_field = {}
    for finding in raw if isinstance(raw, list) else ():
        if (isinstance(finding, dict) and isinstance(finding.get("requirement_id"), str)
                and isinstance(finding.get("field"), str)):
            findings_by_field.setdefault((finding["requirement_id"], finding["field"]), []).append(finding)

    turns = ledger.visible_user_turns()
    clauses = source_clauses("\n".join(f"user: {turn}" for turn in turns))
    names = catalog_names(ledger.current_state.get("entity_catalog", []))
    categorized = {status: [] for status in ("USER_UNRESOLVED", "CANDIDATE_MISMATCH", "EVIDENCE_MISSING", "SUPPORTED")}
    for row in rows:
        fields = ("source", "destination", "path_count") if row["scheme"] == "loadbalancing" else ("source", "destination")
        for field in fields:
            candidates = findings_by_field.get((row["requirement_id"], field), ())
            status, verified = _field_status(
                row, field, candidates, turns, clauses, names,
                recognize_malformed_prefixes=recognize_malformed_prefixes,
                allow_full_revision_quote=allow_full_revision_quote,
            )
            categorized[status].append(verified)
    status = next(key for key, findings in categorized.items() if findings)
    return {"status": status, "findings": categorized[status]}


def without_unresolved_fields(parameters, findings):
    """Preserve the declaration and remove only the verified unresolved values."""
    result = deepcopy(parameters)
    by_id = {row["requirement_id"]: row for row in result["requirements"]}
    for finding in findings:
        row = by_id.get(finding["requirement_id"])
        if row is not None:
            row.pop(finding["field"], None)
    return result
