"""Lexical scope and endpoint witnesses from visible network requests."""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import re


@dataclass(frozen=True)
class Clause:
    clause_id: str
    text: str
    item: int | None
    revision: bool
    required: bool
    turn: int


POLICY = re.compile(r"流量|访问|可达|连通|连接|经过|路径|负载|隔离|必须|禁止|不得|"
                    r"\b(?:traffic|access|reach|reachable|connect|via|through|paths?|balance|isolate|must|never)\b", re.I)
REVISION = re.compile(r"(?:更正|修改|取消|撤销)\s*第\s*(\d+)\s*项|"
                      r"(?:correct(?:ion)?|revise|update|cancel)\s+(?:to\s+)?(?:requirement|rule|item)\s*#?\s*(\d+)", re.I)
DIRECTED_LINK = re.compile(
    r"到|至|→|->|访问|可达|"
    r"to(?:\s+(?:access|reach|connect\s+to))?|"
    r"from\s+(?:reaching|accessing)|"
    r"(?:(?:can|cannot|must|must\s+not|should|may|shall)\s+)?(?:access|reach)", re.I)
REVERSE_LINK = re.compile(r"reachable from|from traffic originating at", re.I)


def source_clauses(conversation: str) -> list[Clause]:
    """Preserve full user item text; never split IPv4 addresses at periods.

    Explicit numbered items create independent scopes. Unnumbered semicolon/
    newline-separated independent requests are separate scopes. Sentence-level
    conditions inside one item stay together to preserve local context.
    """
    result, role, turn = [], None, 0
    for line in conversation.splitlines():
        match = re.match(r"^\s*(user|assistant|system|environment)\s*:\s*(.*)$", line, re.I)
        if match:
            role, line = match[1].lower(), match[2]
            turn += 1
        if role != "user" or not line.strip():
            continue
        for part in re.split(r"[；;]\s*|(?<=。)\s*(?=\d+[.、)])", line):
            part = part.strip()
            if not part:
                continue
            revision = REVISION.search(part)
            number = re.match(r"^\s*(\d+)\s*[.、)]\s*", part)
            item = int(next(g for g in revision.groups() if g)) if revision else int(number[1]) if number else None
            result.append(Clause(f"c{len(result) + 1}", part, item, bool(revision), bool(POLICY.search(part)), turn))
    return result


def normalize(text):
    return " ".join(str(text).split()).casefold()


def contains(text, value):
    """Keep ASCII IDs intact while allowing adjacent Chinese grammar."""
    return bool(re.search(r"(?<![A-Za-z0-9_./-])" + re.escape(str(value))
                          + r"(?![A-Za-z0-9_/]|-(?!>)|\.(?=[A-Za-z0-9_]))", text, re.I))


def catalog_names(catalog):
    names = {}
    for entity in catalog:
        for spelling in [entity["id"], *entity.get("aliases", [])]:
            names.setdefault(normalize(spelling), set()).add(entity["id"])
    return names


def mentioned_aliases(user_turns, catalog):
    """List current catalog identities for aliases actually mentioned by the user."""
    names = catalog_names(catalog)
    spellings = {name: {name} for name in names}
    mentioned = {name for turn in user_turns for _, _, name in entity_mentions(normalize(turn), spellings)}
    return {alias: sorted(ids) for alias, ids in sorted(names.items())
            if alias in mentioned and (len(ids) > 1 or alias != normalize(next(iter(ids))))}


def canonical(value, names):
    choices = names.get(normalize(value), set())
    return next(iter(choices)) if len(choices) == 1 else value


def entity_mentions(text, names):
    """Only unique catalog names and literal IP addresses can be witnesses.

    ASCII identifier boundaries also allow unspaced Chinese entity names.
    Unknown words, including verbs such as 'access', never become endpoints.
    This is deliberately a partial recognizer, not a fallback NL parser.
    """
    spellings = sorted((n for n, ids in names.items() if n and len(ids) == 1),
                       key=lambda n: (-len(n), n))
    alternatives = [re.escape(n) for n in spellings]
    alternatives += [r"\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,3})?",
                     r"[0-9a-f]*:[0-9a-f:.]+(?:/\d{1,3})?"]
    pattern = re.compile(r"(?<![A-Za-z0-9_./-])(?:" + "|".join(alternatives)
                         + r")(?![A-Za-z0-9_/]|-(?!>)|\.[A-Za-z0-9_])", re.I)
    result = []
    for match in pattern.finditer(text):
        value = match[0].rstrip('.')
        if normalize(value) not in names:
            try:
                ipaddress.ip_network(value, strict=False)
            except ValueError:
                continue
        result.append((match.start(), match.start() + len(value), canonical(value, names)))
    return result


def endpoint_witnesses(text, names, *, allow_reverse=False):
    directed, unordered = [], []
    mentions = entity_mentions(text, names)
    # A catalog may itself contain a node called 'access' or 'reach'. In the
    # complete 'X to access Y' grammar that occurrence is still a verb.
    mentions = [mention for i, mention in enumerate(mentions)
                if not (0 < i < len(mentions) - 1
                        and normalize(text[mention[0]:mention[1]]) in ("access", "reach")
                        and normalize(text[mentions[i - 1][1]:mention[0]]) == "to"
                        and not text[mention[1]:mentions[i + 1][0]].strip())]
    for left, right in zip(mentions, mentions[1:]):
        link = normalize(text[left[1]:right[0]])
        if DIRECTED_LINK.fullmatch(link):
            directed.append({"source": left[2], "destination": right[2]})
        elif allow_reverse and (REVERSE_LINK.fullmatch(link)
                                or link == "对" and text[right[1]:].lstrip().startswith("可达")):
            directed.append({"source": right[2], "destination": left[2]})
        elif ((link == "and" and re.search(r"\bbetween\s*$", text[:left[0]], re.I))
              or (link in ("与", "和") and text[right[1]:].lstrip().startswith("之间"))):
            unordered.append(frozenset((left[2], right[2])))
    return directed, unordered


def revised_endpoint(field, text, names):
    label = "源(?:位置|节点)?|source" if field == "source" else "目标(?:网段|节点)?|目的(?:地)?|destination"
    update = re.search(rf"(?:{label})\s*(?:改为|修改为|设为|to|=)\s*", text, re.I)
    if update is None:
        return False, None
    tail = text[update.end():]
    mentions = entity_mentions(tail, names)
    # A revision with an unrecognized/ambiguous value invalidates the old
    # witness; it must not force a model back to the superseded endpoint.
    return True, mentions[0][2] if mentions and mentions[0][0] == 0 else None
