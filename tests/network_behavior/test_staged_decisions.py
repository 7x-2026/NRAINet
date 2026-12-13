import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from agents.team import AgentTeam, FinalizationDirective, MainDecisionRequest, MainReplanRequest


def initial_state():
    return {"history": {}, "intermediate_output": {}, "background": AIMessage(content=""), "next": ""}


class ScriptedSupervisor:
    def __init__(self, replies=()):
        self.replies = iter(replies)
        self.schemas = []

    def with_structured_output(self, schema):
        self.schemas.append(schema.__name__)

        def respond(_):
            recipient, output = next(self.replies)
            return schema(next=recipient, intermediate_output=output, thoughts="", messages="", background="")

        return RunnableLambda(respond)


class StagedFinishTests(unittest.TestCase):
    def test_malformed_finish_does_not_consume_update_and_valid_finish_replans(self):
        proposal = {"final_decision": {"final_behavior": "BLOCK"}}
        next_proposal = {"final_decision": {"final_behavior": "REQUEST_CLARIFICATION"}}
        last_proposal = {"final_decision": {"final_behavior": "BLOCK", "rationale": "latest evidence"}}
        llm = ScriptedSupervisor([
            ("FINISH", "malformed output"),
            ("FINISH", json.dumps(proposal)),
            ("Worker", json.dumps({"assignment": "first update"})),
            ("FINISH", json.dumps(next_proposal)),
            ("Worker", json.dumps({"assignment": "second update"})),
            ("FINISH", json.dumps(last_proposal)),
        ])
        checkpoints = []
        runtime_updates = []
        dispatched = []

        def validate(output):
            if output is None:
                checkpoints.append(None)
                return "Return a valid decision."
            checkpoints.append(output)
            if len(checkpoints) <= 3:
                return MainReplanRequest("An update was published.")
            return None

        def plan(state):
            if isinstance(state.get("messages"), HumanMessage):
                runtime_updates.append(state["intermediate_output"])
                return None
            return MainDecisionRequest(proposal, "Decide for the active evidence.")

        def worker(state):
            dispatched.append(state["intermediate_output"])
            return {"messages": AIMessage(content="Worker reviewed the current update.")}

        run = AgentTeam(llm, member_list=[worker], member_names=["Worker"], member_info=["Review updates"],
                        is_main=True, plan_route=plan, final_validator=validate,
                        strict_final_output=True).createStateGraph()
        result = run(initial_state(), {"recursion_limit": 15})

        self.assertEqual(checkpoints, [None, proposal, next_proposal, last_proposal])
        self.assertEqual(runtime_updates, [{}, {}])
        self.assertEqual(dispatched, [{"assignment": "first update"}, {"assignment": "second update"}])
        self.assertEqual(llm.schemas, ["DecisionResponse", "RouteResponse", "DecisionResponse",
                                       "RouteResponse", "DecisionResponse"])
        self.assertEqual(result["next"], "FINISH")
        self.assertEqual(result["intermediate_output"], last_proposal)

    def test_direct_planned_finish_can_reenter_main_after_publication(self):
        llm = ScriptedSupervisor()
        decisions = [{"stage": 0}, {"stage": 1}]
        validated = []
        incoming = []

        def plan(state):
            incoming.append(state["intermediate_output"])
            return FinalizationDirective(decisions[len(validated)])

        def validate(output):
            validated.append(output)
            if len(validated) == 1:
                return MainReplanRequest("An update was published.")
            return None

        run = AgentTeam(llm, is_main=True, plan_route=plan, final_validator=validate).createStateGraph()
        result = run(initial_state(), {"recursion_limit": 8})

        self.assertEqual(incoming, [{}, {}])
        self.assertEqual(validated, decisions)
        self.assertEqual(llm.schemas, [])
        self.assertEqual(result["next"], "FINISH")
        self.assertEqual(result["intermediate_output"], decisions[-1])
