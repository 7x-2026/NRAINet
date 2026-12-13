from copy import deepcopy
from types import SimpleNamespace
import unittest

from network.source_evidence import check_source_evidence, without_unresolved_fields


CATALOG = [
    {"id": "warsaw", "aliases": ["branch-office", "office-warsaw"]},
    {"id": "munich", "aliases": ["branch-office", "office-munich"]},
    {"id": "lyon", "aliases": ["office-lyon"]},
    {"id": "10.0.4.0/24"},
]


def assess(turns, row, quotes, *, catalog=CATALOG, **options):
    ledger = SimpleNamespace(current_state={"entity_catalog": deepcopy(catalog)}, visible_user_turns=lambda: turns)
    findings = [{"requirement_id": row["requirement_id"], "field": field, "evidence": quote}
                for field, quote in quotes.items()]
    return check_source_evidence(ledger, {"parameters": {"requirements": [row]}}, {"findings": findings}, **options)


class SourceEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.row = {"requirement_id": "r1", "scheme": "loadbalancing", "source": "warsaw",
                    "destination": "10.0.4.0/24", "path_count": 2,
                    "hardness": {"path_count": "hard", "source": "hard"}}

    def test_unique_alias_and_named_path_count(self):
        for text in ("Traffic from office-warsaw to 10.0.4.0/24 must be load-balanced across two paths.",
                     "office-warsaw 到 10.0.4.0/24 的流量必须分散到两条路径。"):
            with self.subTest(text=text):
                outcome = assess([text], self.row, dict.fromkeys(("source", "destination", "path_count"), text))
                self.assertEqual(outcome["status"], "SUPPORTED")

    def test_ambiguous_alias_triggers_clarification_and_removes_only_source(self):
        text = "Traffic from branch-office to 10.0.4.0/24 must use 2 paths."
        outcome = assess([text], self.row, dict.fromkeys(("source", "destination", "path_count"), text))
        self.assertEqual(outcome, {"status": "USER_UNRESOLVED", "findings": [
            {"requirement_id": "r1", "field": "source", "evidence": text, "issue": "UNRESOLVED"}]})
        revised = without_unresolved_fields({"requirements": [self.row]}, outcome["findings"])
        self.assertEqual(revised["requirements"], [{key: val for key, val in self.row.items() if key != "source"}])
        self.assertEqual(self.row["source"], "warsaw")

    def test_exact_count_is_not_item_number(self):
        text = "2. 请为 office-warsaw 到 10.0.4.0/24 启用多路径负载均衡，具体路径数量还没确定。"
        outcome = assess([text], self.row, dict.fromkeys(("source", "destination", "path_count"), text))
        self.assertEqual(outcome["status"], "USER_UNRESOLVED")
        self.assertEqual(outcome["findings"][0]["field"], "path_count")

    def test_wrong_value_and_missing_review_evidence_are_distinct(self):
        text = "Traffic from office-warsaw to 10.0.4.0/24 must use 3 paths."
        fields = dict.fromkeys(("source", "destination", "path_count"), text)
        self.assertEqual(assess([text], self.row, fields)["status"], "CANDIDATE_MISMATCH")
        fields["path_count"] = "The environment has 2 paths."
        self.assertEqual(assess([text], self.row, fields)["status"], "EVIDENCE_MISSING")

    def test_scope_of_explicit_later_endpoint_correction(self):
        initial = "1. office-warsaw 到 10.0.4.0/24 的流量必须分散到 2 条路径。"
        later = "更正第 1 项：源位置改为 office-lyon，其余要求保持不变。"
        fields = dict.fromkeys(("source", "destination", "path_count"), initial)
        self.assertEqual(assess([initial, later], self.row, fields)["status"], "EVIDENCE_MISSING")
        fields["source"] = later
        self.assertEqual(assess([initial, later], self.row, fields)["status"], "CANDIDATE_MISMATCH")
        self.assertEqual(assess([initial, later], {**self.row, "source": "lyon"}, fields)["status"], "SUPPORTED")

    def test_ambiguous_path_count_alternative(self):
        text = "Traffic from office-warsaw to 10.0.4.0/24 should use 2 or 3 paths."
        outcome = assess([text], self.row, dict.fromkeys(("source", "destination", "path_count"), text))
        self.assertEqual(outcome["status"], "USER_UNRESOLVED")

    def test_invalid_scheme_does_not_raise(self):
        self.assertEqual(assess([], {**self.row, "scheme": []}, {})["status"], "EVIDENCE_MISSING")

    def test_cited_malformed_endpoint_is_unresolved_when_enabled(self):
        malformed = "192.0.299.0/24"
        text = f"1. Traffic from office-warsaw to {malformed} must use 2 paths."
        row = {**self.row, "destination": malformed}
        row["hardness"] = {**row["hardness"], "destination": "hard"}
        fields = {"source": text, "destination": malformed, "path_count": text}
        outcome = assess([text], row, fields, recognize_malformed_prefixes=True)
        self.assertEqual(outcome, {"status": "USER_UNRESOLVED", "findings": [
            {"requirement_id": "r1", "field": "destination", "evidence": malformed, "issue": "UNRESOLVED"}]})
        self.assertEqual(without_unresolved_fields({"requirements": [row]}, outcome["findings"]),
                         {"requirements": [{key: value for key, value in row.items() if key != "destination"}]})
        self.assertEqual(assess([text], row, fields)["status"], "EVIDENCE_MISSING")

    def test_unnumbered_malformed_endpoint_needs_other_endpoint_of_candidate(self):
        malformed = "192.0.2.0/33"
        text = f"{malformed} 到 office-warsaw 的流量必须经过 transit-kiev。"
        row = {**self.row, "scheme": "waypoint", "source": malformed, "destination": "warsaw"}
        fields = {"source": malformed, "destination": text}
        outcome = assess([text], row, fields, recognize_malformed_prefixes=True)
        self.assertEqual(outcome["status"], "USER_UNRESOLVED")
        self.assertEqual([finding["field"] for finding in outcome["findings"]], ["source"])
        for other in ("lyon", ["warsaw"]):
            with self.subTest(other=other):
                self.assertNotEqual(assess([text], {**row, "destination": other}, fields,
                                           recognize_malformed_prefixes=True)["status"], "USER_UNRESOLVED")

    def test_malformed_prefix_needs_correct_field_scope_and_original_quote(self):
        malformed = "192.0.299.0/24"
        for text, field, quote in (
            (f"1. Traffic from office-warsaw to {malformed} must use 2 paths.", "source", malformed),
            (f"2. Traffic from office-warsaw to {malformed} must use 2 paths.", "destination", malformed),
            (f"1. Example: traffic from office-warsaw to {malformed} uses 2 paths.", "destination", malformed),
            (f"1. Traffic from office-warsaw to 10.0.4.0/24 must use 2 paths, for example {malformed}.",
             "destination", malformed),
            (f"1. Traffic from office-warsaw to {malformed} must use 2 paths.", "destination",
             f"Destination is {malformed}"),
        ):
            with self.subTest(text=text, field=field, quote=quote):
                self.assertNotEqual(assess([text], self.row, {field: quote},
                                           recognize_malformed_prefixes=True)["status"], "USER_UNRESOLVED")

    def test_revision_accepts_new_malformed_prefix_and_ignores_superseded_evidence(self):
        malformed = "192.0.299.0/24"
        initial = "1. office-warsaw 到 10.0.4.0/24 的流量必须分散到 2 条路径。"
        newer = f"更正第 1 项：目标网段改为 {malformed}"
        latest = "更正第 1 项：目标网段改为 10.0.4.0/24"
        fields = {"source": initial, "destination": malformed, "path_count": initial}
        outcome = assess([initial, newer], self.row, fields, recognize_malformed_prefixes=True)
        self.assertEqual(outcome["status"], "USER_UNRESOLVED")
        for turns in ([initial, newer, latest], [initial, newer + "；" + latest]):
            with self.subTest(turns=turns):
                self.assertEqual(assess(turns, self.row, fields,
                                        recognize_malformed_prefixes=True)["status"], "EVIDENCE_MISSING")
                self.assertEqual(assess(turns, self.row, {**fields, "destination": latest},
                                        recognize_malformed_prefixes=True)["status"], "SUPPORTED")

    def test_valid_prefix_retains_normal_evidence_handling(self):
        prefix = "198.51.100.42/24"
        text = f"1. Traffic from office-warsaw to {prefix} must use 2 paths."
        fields = dict.fromkeys(("source", "destination", "path_count"), text)
        row = {**self.row, "destination": prefix}
        absent = assess([text], row, fields, recognize_malformed_prefixes=True)
        self.assertEqual(absent, assess([text], row, fields))
        self.assertEqual(absent["status"], "EVIDENCE_MISSING")
        catalog = [*CATALOG, {"id": prefix}]
        valid = assess([text], row, fields, catalog=catalog, recognize_malformed_prefixes=True)
        mismatch = assess([text], self.row, fields, catalog=catalog, recognize_malformed_prefixes=True)
        self.assertEqual(valid["status"], "SUPPORTED")
        self.assertEqual(mismatch["status"], "CANDIDATE_MISMATCH")

    def test_cataloged_alias_is_an_endpoint_even_if_it_looks_malformed(self):
        alias = "192.0.299.0/24"
        text = f"1. Traffic from office-warsaw to {alias} must use 2 paths."
        fields = dict.fromkeys(("source", "destination", "path_count"), text)
        catalog = [*CATALOG, {"id": "remote-site", "aliases": [alias]}]
        outcome = assess([text], {**self.row, "destination": "remote-site"}, fields,
                         catalog=catalog, recognize_malformed_prefixes=True)
        self.assertEqual(outcome["status"], "SUPPORTED")
