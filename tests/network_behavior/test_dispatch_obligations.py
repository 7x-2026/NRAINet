"""Regression for transitive invalidation of evidence obligations."""

import unittest

from network.dispatch.obligations import Frontier, Obligation


class FrontierTests(unittest.TestCase):
    def test_transitive_invalidation_reopens_only_affected_work(self):
        graph = Frontier()
        origin = Obligation("a", "1")
        unaffected = Obligation("b", "1")
        candidate = Obligation("candidate", "1", ("a", "b"))
        receipt = Obligation("receipt", "1", ("candidate",))
        graph.update([origin, unaffected, candidate, receipt])
        self.assertEqual([node.key for node in graph.ready()], ["a", "b"])
        graph.evidence.update(a="a proof", b="b proof", candidate="proposal", receipt="current receipt")
        self.assertTrue(graph.start(candidate))
        self.assertFalse(graph.start(candidate))
        new_origin = Obligation("a", "2")
        self.assertEqual(graph.update([new_origin, unaffected, candidate, receipt]), ["a", "candidate", "receipt"])
        self.assertEqual(graph.evidence, {"b": "b proof"})
        self.assertEqual(graph.ready(), [new_origin])
        graph.evidence["a"] = "new a proof"
        self.assertTrue(graph.start(candidate))
