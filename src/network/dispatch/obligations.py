"""Evidence obligations and dependency tracking shared by H2.7."""
from dataclasses import dataclass

from network.intent.compiled_interface import digest


@dataclass(frozen=True)
class Obligation:
    key: str
    version: str
    prerequisites: tuple[str, ...] = ()
    cost: int = 0


class Frontier:
    """Retain accepted results until their own input or a prerequisite changes."""

    def __init__(self):
        self.nodes = {}
        self.evidence = {}
        self.attempted = set()

    def update(self, obligations):
        nodes = {node.key: node for node in obligations}
        invalidated = {key for key, previous in self.nodes.items() if nodes.get(key) != previous}
        while True:
            affected = {key for key, node in nodes.items()
                        if invalidated.intersection(node.prerequisites)}
            if affected <= invalidated:
                break
            invalidated.update(affected)
        discarded = sorted(self.evidence.keys() & invalidated)
        for key in discarded:
            del self.evidence[key]
        self.nodes = nodes
        return discarded

    def ready(self):
        return sorted(
            (node for node in self.nodes.values()
             if node.key not in self.evidence and all(key in self.evidence for key in node.prerequisites)),
            key=lambda node: (node.cost, node.key),
        )

    def start(self, node):
        # Include the transitive predecessor versions. An unrelated state update
        # cannot unlock the same unsuccessful scoped audit.
        versions = {}
        remaining = [node.key]
        while remaining:
            key = remaining.pop()
            if key not in versions:
                dependency = self.nodes[key]
                versions[key] = dependency.version
                remaining.extend(dependency.prerequisites)
        attempt = node.key, digest(versions)
        if attempt in self.attempted:
            return False
        self.attempted.add(attempt)
        return True
