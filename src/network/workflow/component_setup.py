"""Wire baseline passthroughs and the current SCIC, H2 and H3 components."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Protocol

if TYPE_CHECKING:
    from network.dispatch.dispatcher import DispatchFrontier27
    from network.verification.joint_feasibility import JointEvidencePolicy35


SCIC_V2 = "scope-compiler-v2"
DISPATCH_H27 = "frontier-2.7"
JOINT_EVIDENCE_35 = "joint-evidence-3.5"


def scic_options(overrides=None):
    options = {"repair_limit": 0, "interface": "compiled-v3", "consistency_checks": False}
    if any(name not in options or options[name] != value for name, value in (overrides or {}).items()):
        raise ValueError("SCIC requires compiled-v3, consistency checks off, and repair limit 0")
    return options


class IntentStructurer(Protocol):
    def configure(self, **case_context) -> None: ...

    def structure(self, visible_conversation: str) -> Any: ...

    def on_user_event(
        self, user_events: List[str], visible_conversation: str
    ) -> Optional[Any]: ...


class NoOpIntentStructurer:
    def configure(self, **case_context) -> None:
        return None

    def structure(self, visible_conversation: str) -> Any:
        return visible_conversation

    def on_user_event(self, user_events, visible_conversation):
        return None


@dataclass(frozen=True)
class HookSet:
    h1: IntentStructurer
    h2: DispatchFrontier27 | None
    h3: JointEvidencePolicy35 | None
    response_adapter: Any = None


def condition_name(h1: bool, h2: bool, h3: bool) -> str:
    return "B" + ("1" if h1 else "0") + ("1" if h2 else "0") + ("1" if h3 else "0")


def validate_implementations(h1, h2, h3, intent_impl, h2_impl, h3_impl):
    expected_implementations = (
        SCIC_V2 if h1 else "sira",
        DISPATCH_H27 if h2 else "original",
        JOINT_EVIDENCE_35 if h3 else "original",
    )
    if (intent_impl, h2_impl, h3_impl) != expected_implementations:
        raise ValueError("Each enabled component requires its current implementation")


def build_hooks(h1: bool = False, h2: bool = False, h3: bool = False, llm=None,
                *, intent_impl="sira", intent_options=None, member_transport="default",
                h2_impl="original", h2_options=None, h3_impl="original") -> HookSet:
    """Build per-case state for the selected components."""
    validate_implementations(h1, h2, h3, intent_impl, h2_impl, h3_impl)
    if not h2 and h2_options:
        raise ValueError("Disabled H2 does not accept method options")
    if (h1 or h2) and llm is None:
        raise ValueError("SCIC v2 and H2.7 require an LLM")

    h1_obj: IntentStructurer = NoOpIntentStructurer()
    if h1:
        from network.intent.compiler import ScopeIntentCompilerV2

        scic_options(intent_options)
        h1_obj = ScopeIntentCompilerV2(llm)

    h2_obj = None
    if h2:
        from network.dispatch.dispatcher import DispatchFrontier27

        h2_obj = DispatchFrontier27()

    h3_obj = None
    if h3:
        from network.verification.joint_feasibility import JointEvidencePolicy35

        h3_obj = JointEvidencePolicy35()
    if member_transport not in ("default", "shared-v3"):
        raise ValueError("Unknown member transport")
    response_adapter = None
    if member_transport == "shared-v3":
        from network.workflow.member_responses import SharedMemberTransport
        response_adapter = SharedMemberTransport()
    return HookSet(h1=h1_obj, h2=h2_obj, h3=h3_obj, response_adapter=response_adapter)
