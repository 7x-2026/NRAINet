"""Route ready obligations using accepted evidence from the workflow."""
from language_models.chat_client import StructuredResponseError
from network.dispatch.obligations import Frontier, Obligation
from network.intent.compiled_interface import digest


class DispatchFrontier:
    method = "frontier-2.2"

    def configure(self, **case_context):
        self.progress = Frontier()
        self.audit = []

    def choose(self, context, candidate, accepted, *, needs_revision=False):
        downstream = "revision" if needs_revision else "decision"
        snapshot = digest(context)
        tasks = [
            Obligation("environment", snapshot),
            Obligation("proposal", snapshot, ("environment",)),
            Obligation("assessment", candidate or snapshot, ("proposal",)),
            Obligation(downstream, candidate or snapshot, ("assessment",)),
        ]
        discarded = self.progress.update(tasks)
        self.progress.evidence = {key: True for key in accepted}
        ready = self.progress.ready()
        for task in ready:
            if self.progress.start(task):
                self.audit.append({
                    "event": "dispatch", "target": task.key, "context": context,
                    "candidate": candidate, "prerequisites": task.prerequisites,
                    "frontier": [item.key for item in ready], "invalidated": discarded,
                    "accepted": sorted(accepted),
                })
                return task.key
        raise StructuredResponseError(
            "INCOMPLETE", "No untried ready obligation with the current evidence: "
            + ", ".join(task.key for task in ready),
        )
