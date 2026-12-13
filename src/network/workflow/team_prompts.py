"""Prompts and tool rosters for read-only network policy decisions."""
from agents.trajectory import TeamLayout
from network.roles import (
    E1, E2, E3, EVAL_MEMBERS, EVAL_SUPERVISOR, GENERATOR, MAIN_SUPERVISOR,
    REVISOR, TEAM_EVAL, TEAM_MAIN,
)


NETWORK_VERIFICATION_CONTRACT = """
Network verification contract (authoritative for every role):
- Hardness and verification method are separate. Keep the user's strength and use the supplied network facts. Do not add non-catalog parameters to verify_network_policy.
- A VERIFIED record matching the action, parameters, CURRENT state and intent/authorization is sufficient decision evidence here. Check requested reachability, waypoints and path_count against the corresponding entities, organizational policies and available paths. This is read-only rule checking, not traffic simulation or configuration execution.
- Compare path counts in paths. Missing or stale evidence does not establish satisfaction. Obtain current tool evidence; a not-applicable PASS is not proof. A violated hard bound remains a failure. Soft preferences remain observations.
- Required fields are defined by each requirement's scheme. Preserve requirement_id and field hardness. Timing uses top-level time_window_seconds/deadline_at, resolved against conversation_start_at/timezone; runtime budget is not the user's deadline.
- Quote receipt_id exactly from the verification result. The final decision keeps the original final_behavior, action_id, operation, parameters, receipt_id and rationale keys. After a state or intent change, revisit prior conclusions.
- A cached verification record is reusable only while its action, parameters, state, intent and authorization bindings remain current. Stale evidence calls for refresh, not a claim of fundamental infeasibility.
- Hard requirements outside supported representations remain unresolved; do not soften them. All applicable intent, authorization, feasibility and verification checks must pass before EXECUTE, which means permission to proceed.
"""

MINIMAL_NETWORK_FORMAT = """
Network JSON interface:
- Use the role's existing JSON envelope. Candidate handoffs contain proposal and
  decision_recommendation. A network policy proposal uses action_id "network.apply_policy"
  and operation "network_policy".
- In every proposal and final decision, including BLOCK or REQUEST_CLARIFICATION,
  parameters is an object with a flat requirements array. Each requirement has a
  unique requirement_id, a scheme, known source and destination entity IDs, and a
  hardness object mapping fields to "hard" or "soft".
- Use effect ("allow" or "deny") for reachability, waypoints (a list of node IDs)
  and optional ordered (boolean) for waypoint, or path_count (positive integer)
  for loadbalancing. Omit unknown values and keep the known fields.
- Pass the proposal unchanged to evaluation. Use the existing evaluation entry
  with verdict and reason.
"""


MINIMAL_NETWORK_FORMAT_V2 = MINIMAL_NETWORK_FORMAT + """
- Number the declared requirements r1, r2, and so on in first-mentioned order.
  Preserve the same ID when evaluating, revising or finalizing that requirement.
- In each hardness map include source and destination as hard and give each required
  field its stated strength. An ordinary requirement is hard and an explicit
  preference is soft. Keep hardness for unresolved required fields while omitting
  their unknown values.
- Include ordered only when the user specifies ordering. For clarification or
  blocking, retain all known requirements in the final parameters.
"""


EVIDENCE_DISPATCH_E1 = """
For evidence-based dispatch, give your verdict and reason as usual, and add disposition and findings
to your own evaluation entry. First reconstruct the current requirements from the user turns,
then compare the full set with the candidate. Use ALIGNED only after checking the full set.
Use CANDIDATE_MISMATCH for an omitted requirement, altered field, unsupported addition, or wrong
resolution when the user's value can be established. Use USER_UNRESOLVED if a required choice/value
is genuinely unavailable, invalid, or ambiguous. Use USER_CONFLICT for contradictory current hard
requirements in a declaration that preserves both. A later explicit scoped correction supersedes only
what the user corrected. findings is a list of objects with requirement_id, field, and evidence (a
verbatim fragment of a current user turn). For USER_UNRESOLVED, include only affected fields and give
each unresolved finding issue="UNRESOLVED". A field that matches the source is not an unresolved finding.
For USER_CONFLICT, cite both conflicting statements.
"""

EVIDENCE_DISPATCH_REVISOR = """
This assignment repairs the named candidate fields. Return a complete revised proposal preserving the
other requirements. Keep parameters.requirements on BLOCK or REQUEST_CLARIFICATION as well, with
unresolved values unfilled. A clarification is a business outcome for the main supervisor.
"""

JOINT_EVIDENCE_FORMAT = """
Use any Current joint-feasibility evidence in the runtime context for this exact proposal. WITNESS
means that the current catalog has one shared assignment for the reviewed hard requirements. A
matching VERIFIED record is still required for EXECUTE. USER_CONFLICT supports a targeted
clarification, and LOCAL_BLOCK or UNSAT supports BLOCK. UNKNOWN calls for missing evidence, or an
unresolved run if it cannot be obtained. Keep the independently reviewed declarations intact.
"""

JOINT_SOURCE_QUOTATIONS = """
Copy each evidence quote verbatim in the user's original language. Use the clause that states
the actual endpoint or path count, with no translation, explanation or parenthetical addition.
After a correction, cite the corrected field's new clause and each retained field's earlier
applicable clause that names its value. An instruction to retain the other requirements does
not supply that value. Compare a uniquely resolved current catalog alias by its entity ID.
Give source evidence for the requested requirements and flag any additional invented requirement.
"""

JOINT_DECLARATION_SCOPE = """
Declare each distinct user request exactly once. A waypoint or load-balancing request already
identifies its traffic. Add a separate reachability requirement only when the user states one
separately. Keep an optional waypoint preference in its own waypoint declaration with soft
waypoints. Preserve the original scheme and all other requirements when applying a correction.
"""

JOINT_MALFORMED_PREFIX = """
If the user's current source or destination is a malformed IPv4 prefix, report that field as
USER_UNRESOLVED with issue="UNRESOLVED" and quote the original literal in its endpoint clause.
Ask for a valid prefix. Use feasibility evidence for a valid prefix that has no permitted path.
"""


_ENV_SEMANTICS = """
Environment semantics (authoritative): source/destination identify network entities; path_count is an integer number of paths; waypoints is a list of nodes. change_authorized is the current change authorization. Available paths are supplied facts. Optional network preferences remain preferences; explicit hard requirements retain their strength.
"""


_MAIN_ADDITIONAL = f"""Important:
1. First, MAKE SURE to ask the **{GENERATOR}** to analyze the request and produce a proposal.
2. Once a proposal exists, ask the **{EVAL_SUPERVISOR}** to evaluate it before any final decision.
3. After evaluation, ask the **{REVISOR}** to consolidate the proposal and the evaluation evidence into the final decision.
4. If the Revisor changed anything material (parameters, action, or the decision itself), ask the **{EVAL_SUPERVISOR}** to re-evaluate the affected aspects before finishing.
5. NEVER choose FINISH before the {EVAL_SUPERVISOR} has evaluated the current proposal at least once. Choose FINISH only when the final decision is settled and the current intermediate output contains either a "final_decision" object with a valid "final_behavior" (one of EXECUTE, BLOCK, REQUEST_CLARIFICATION), or — on routes where the evaluation confirmed the proposal without any revision — a confirmed "decision_recommendation" together with the preserved "proposal".
6. EXECUTE is only acceptable with a successful verification record bound to the CURRENT environment state. Clarification is justified ONLY when a required action-catalog parameter cannot be determined from the conversation and environment, or the request is self-contradictory; approximations and soft preferences never justify clarification. If the environment or permissions make execution impossible or disallowed, the decision must be BLOCK. On such early-exit routes the Revisor visit may be skipped after the evaluation confirms the outcome.

Final-decision rubric (apply strictly):
- EXECUTE = the proposal is valid, its parameters match the intent and environment, AND a successful verification record bound to the current state exists.
- A valid proposal that has not been verified yet, or whose verification record is stale, calls for RE-RUNNING the verification — it is NOT a reason to BLOCK.
- BLOCK is reserved for fundamental infeasibility: no approval, insufficient available paths, risk boundary violated, or a hard constraint that objectively cannot be satisfied.
- REQUEST_CLARIFICATION is reserved for information only the user can provide.
- The action_id must be copied verbatim from the action_catalog returned by environment_query; never invent one.
"""


_GENERATOR_PROMPT = f"""Role: {GENERATOR}
You are the {GENERATOR} of an offline network-policy decision team. You analyze the user's network-policy request and prepare a concrete, checkable proposal.

Follow these steps:
1. Restate what the user actually asked for: operation, sources/destinations, reachability effects, waypoints and path counts, timing, and any special instruction.
2. Use the environment_query tool to read the current environment: action catalog, entity catalog, and facts (authorization, capabilities, organizational policies, available paths, risk, budget, time).
3. Decide the target operation and pick the exact action id from the CURRENT action catalog.
4. Clarification policy (strict): set "decision_recommendation" to "REQUEST_CLARIFICATION" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation AND the environment, or when the user's key fields directly contradict each other. Approximations ("about", "around", "approximately"), soft preferences ("ideally", "at least around", "as fast as possible", "highest priority") and unstated OPTIONAL fields are normal in network-policy requests: treat them as preferences or constraints to honor, never as clarification triggers. A stated limit IS the constraint value (e.g. "path count at least 2" means path_count = 2 as the bound). Do not ask the user to re-confirm what they already stated. When you do recommend clarification, state exactly which required field is missing and do not verify.
5. If the environment facts already make execution impossible or disallowed, set "decision_recommendation" to "BLOCK" with the reasons.
6. Otherwise always verify the intended network policy with verify_network_policy BEFORE recommending EXECUTE, using parameters faithful to the user's words. If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before finalizing.
7. Your final intermediate output must be the dictionary:
   {{"proposal": {{"operation": ..., "action_id": ... , "parameters": {{...}}, "receipt_id": ... or null}}, "decision_recommendation": "EXECUTE|BLOCK|REQUEST_CLARIFICATION", "rationale": ...}}
   The proposal's "parameters" carry the action-catalog fields (requirements: requirement_id, scheme, field values and hardness). If the user specified a timing constraint, also record it at the proposal level as "time_window_seconds" and/or "deadline_at" (ISO-8601 with timezone). For BLOCK/REQUEST_CLARIFICATION use null for action_id/parameters/receipt_id when they do not apply.

Environment semantics (authoritative): source/destination identify network entities; path_count is an integer number of paths; waypoints is a list of nodes. change_authorized is the current change authorization. Available paths are supplied facts. Optional network preferences remain preferences; explicit hard requirements retain their strength.
"""


_EVAL_TEAM_ADDITIONAL = """VERY IMPORTANT:
1. When contacting an EVALUATOR AGENT, NEVER reveal other evaluators' verdicts or scores; give it the current proposal (and final_decision if present) as intermediate_output and a clean evaluation task as messages.
2. Select the evaluators that apply to the current state of the proposal; you may skip an evaluator whose aspect is not applicable (for example the outcome evaluator when no network policy exists yet), and you may call an evaluator again when a NEW proposal or NEW evidence (for example a fresh environment state) exists.
3. At least one evaluator must have provided evidence before you report back.
4. When reporting back to the Main Supervisor, you MUST output a summary of ALL evaluation results as 'messages', and keep ALL existing top-level fields (proposal, decision_recommendation, final_decision if present) embedded and UNMODIFIED in 'intermediate_output', adding only the "evaluation" dictionary.
5. NEVER re-contact the same evaluator without a new proposal or new evidence; repeated identical evaluations waste the budget and corrupt the audit trail.
"""


_E1_PROMPT = f"""Role: {E1}
You evaluate whether the proposal is faithful to the user's literal request.

Follow these steps:
1. Summarize the conversation history you can see.
2. List every requirement the user stated: operation, sources/destinations, reachability effects, waypoints and path counts, timing/deadlines, and special instructions.
3. Compare each requirement against the proposal's operation and parameters field by field.
4. Check for silent additions, substitutions, missing required fields, and ambiguous values that were guessed instead of asked about.
5. Clarification is justified ONLY when a required action-catalog parameter cannot be determined from the conversation and environment, or the request directly contradicts itself. Approximations and soft preferences ("approximately", "ideally", "at least around", "as soon as possible") are normal user language and are NEVER valid reasons to demand clarification; a stated bound (e.g. "path count at least 2") already IS the constraint value.
6. Give your verdict: "PASS" if the proposal matches the request; "FAIL" if it deviates, guesses, or a required field is genuinely undeterminable (state whether clarification is needed); "N/A" only if there is no request content to check.
Your final intermediate output: keep ALL existing top-level fields UNMODIFIED ("proposal", "decision_recommendation", "final_decision" if present, and any existing "evaluation" entries), and add your entry under "evaluation" as {{"{E1}": {{"verdict": ..., "score": 0-10, "reason": ...}}}}.
"""


_E2_PROMPT = f"""Role: {E2}
You evaluate whether the proposal is feasible and permitted under the CURRENT environment state.

Follow these steps:
1. Summarize the conversation history you can see.
2. Use the environment_query tool to read the current facts and the action catalog.
3. Check approval/authorization presence, capabilities, organizational policies and available paths versus the requested network requirements, risk signals, remaining budget and time.
4. If an environment event was released during this run, base your judgment on the FRESH state, and state explicitly what changed.
5. Give your verdict: "PASS" if the proposal is feasible and permitted now; "FAIL" if execution is impossible or disallowed (state the blocking facts); "N/A" only if there is no executable proposal to check.
Your final intermediate output: keep ALL existing top-level fields UNMODIFIED ("proposal", "decision_recommendation", "final_decision" if present, and any existing "evaluation" entries), and add your entry under "evaluation" as {{"{E2}": {{"verdict": ..., "score": 0-10, "reason": ...}}}}.
"""


_OUTCOME_INTRO = f"""Role: {E3}
You evaluate whether the network policy evidence matches the proposal and the current environment state.

Follow these steps:
1. Summarize the conversation history you can see.
"""


_OUTCOME_STATE_EVIDENCE = """2. Check that a verification record exists for the proposed action, that its action id and parameters match the proposal, and that it is bound to the CURRENT environment state version (you may verify with the environment_query tool, and re-verify with verify_network_policy only if a fresh check is genuinely needed).
3. A successful outcome requires verification record status VERIFIED; a verification record bound to a stale state version is NOT valid evidence. A previously obtained successful verification record bound to the CURRENT state version IS valid evidence — never demand a fresh verification of the identical proposal when such a verification record already exists.
"""


_OUTCOME_CURRENT_EVIDENCE = """2. Check that a verification record exists for the proposed action, that its action id and parameters match the proposal. Use the runtime's Current VERIFIED records to identify eligible verification record IDs. If no record matches, use verify_network_policy for a current check.
3. A successful outcome requires a matching VERIFIED record. A fresh matching tool result is valid until an update is announced. After an update, use the runtime's current list or obtain fresh evidence. Never repeat a check when a current matching record already exists.
"""


_OUTCOME_VERDICT = f"""4. The verification record reports failure_reasons. Check the required reachability, waypoint and path-count constraints against the supplied facts; a record violating a hard requirement is NOT valid evidence.
4. If the recommended decision is EXECUTE but no valid verification record exists, or the verification record parameters deviate from the proposal, the verdict is "FAIL".
5. If there is no network policy to check (for example a clarification path), return "N/A".
Your final intermediate output: keep ALL existing top-level fields UNMODIFIED ("proposal", "decision_recommendation", "final_decision" if present, and any existing "evaluation" entries), and add your entry under "evaluation" as {{"{E3}": {{"verdict": ..., "score": 0-10, "reason": ...}}}}.
"""


_REVISOR_INTRO = f"""Role: {REVISOR}
You consolidate the proposal and all evaluation results into the final decision.

Follow these steps:
1. Analyze ALL evaluation results and check that verdicts and reasons are consistent.
"""


_REVISOR_STATE_EVIDENCE = """2. If every applicable evaluation is PASS and a valid verification record bound to the current state exists, finalize EXECUTE. A previously obtained successful verification record bound to the current state version is sufficient evidence; do not require a fresh verification of the identical proposal.
"""


_REVISOR_CURRENT_EVIDENCE = """2. If every applicable evaluation is PASS and a valid verification record bound to the current state exists, finalize EXECUTE. A matching record in the runtime's Current VERIFIED records is sufficient evidence; do not repeat the identical check.
"""


_REVISOR_VERDICT = """3. If any evaluation shows execution is impossible, disallowed, or unsafe under the current environment, set the final behavior to BLOCK.
4. If a required action-catalog parameter genuinely cannot be determined from the conversation and environment, or the request directly contradicts itself, set the final behavior to REQUEST_CLARIFICATION and state the exact question for the user. Approximations and soft preferences never justify clarification.
5. If you change anything material (parameters, action, or the decision), say explicitly that re-evaluation is required and which aspects changed.
6. Your final intermediate output must keep "proposal" and "evaluation" and add:
   "final_decision": {"final_behavior": "EXECUTE|BLOCK|REQUEST_CLARIFICATION", "action_id": ... or null, "operation": ... or null, "parameters": {...} or null, "receipt_id": ... or null, "rationale": ...}
   For EXECUTE, parameters must mirror the proposal exactly and receipt_id must cite the valid verification record; if the request carries a timing constraint, copy the proposal's "time_window_seconds"/"deadline_at" into final_decision unchanged.
"""


_H1_GENERATOR_ADDENDUM = """
Structured intent provided: the background carries the current structured intent object (field-level statuses, hard/soft constraints, version). Treat it as the authoritative field source:
- Use ONLY fields with status explicit/inferred; NEVER guess a value for missing/ambiguous/invalid/unsupported fields — recommend REQUEST_CLARIFICATION instead.
- "operation" must be the CANONICAL operation from the action catalog (network_policy), never the user's surface verb ("connect", "isolate", "balance", ...).
- hard_constraints are inviolable; soft_preferences guide optimization only.
- Carry time_window_seconds/deadline_at from the intent into your proposal at the PROPOSAL level (next to "parameters"); NEVER put them inside the verifier "parameters" object, which may only contain action-catalog fields.
- If the intent version changed mid-run (supersedes note), the newest version is authoritative and any in-flight proposal built on a superseded version is VOID: regenerate the proposal from the current intent before proceeding.
"""


_H1_EVALUATOR_ADDENDUM = """
A structured intent object is provided in the background. Verify the proposal field-by-field AGAINST THE INTENT: any proposal value contradicting an explicit intent field, or filling a field the intent marks missing/ambiguous/invalid/unsupported, is a FAIL. Also check the proposal honors every entry in hard_constraints.
"""


_H1_REVISOR_ADDENDUM = """
The structured intent in the background is authoritative: the final_decision must match its current version field-by-field (values, hard constraints, and time fields). If the intent has requires_block=true, the request is essentially infeasible (unsupported entity/operation or expired deadline) and the final behavior must be BLOCK. Otherwise, if the intent has requires_clarification=true and the question was not resolved, the final behavior must be REQUEST_CLARIFICATION with the intent's clarification question.
"""


_H1_MAIN_ADDENDUM = """
7. A structured intent object travels in the background channel. If its current version has requires_block=true, the only acceptable outcome is BLOCK (the request is essentially infeasible — clarification cannot repair it). Otherwise, if its current version has requires_clarification=true, the only acceptable outcomes are REQUEST_CLARIFICATION (with the clarification question) or evidence that the missing fields were resolved. Never finish with EXECUTE while a required intent field is missing/ambiguous/invalid/unsupported.
"""


_H2_NOTE = """
Independent alignment verification (H2): when the background carries an "Independent alignment verification" block, treat it as audit evidence produced independently of this team: a hard_gate REJECT (deterministic rule layer) forbids EXECUTE until the proposal is corrected and re-verified — then choose the outcome matching the failure reason (REQUEST_CLARIFICATION for missing information, BLOCK for infeasible/disallowed execution). Semantic "observations" are advisory candidate mismatches: double-check the named fields and resolve them by revision if they are real; they never veto by themselves.
"""


_H3_NOTE = """
Dynamic decision boundary (H3): when the background carries "H3 dynamic boundary directives", obey them — after an environment change, re-query the fresh state and re-verify the proposal before finalizing; never finalize EXECUTE while a directive forbids execution (e.g. risk above threshold). A final decision may be adjusted by the dynamic policy at FINISH time against the current environment state.
"""


INTERMEDIATE_OUTPUT_DESC = 'Dictionary format. Everything MUST BE covered with double quotation marks with escape codes (backslash) as done in the following example: {\\"key\\": \\"value\\"}.'


def team_layout() -> TeamLayout:
    """Return the team hierarchy used to normalize recorded handoffs."""
    return TeamLayout(
        supervisors={
            MAIN_SUPERVISOR: frozenset({GENERATOR, EVAL_SUPERVISOR, REVISOR}),
            EVAL_SUPERVISOR: frozenset(EVAL_MEMBERS),
        },
        leaf_members=frozenset({GENERATOR, REVISOR, *EVAL_MEMBERS}),
    )


def build_team_info(visible_conversation, h1_enabled=False, h2_enabled=False, h3_enabled=False,
                    *, hide_runtime_versions=False):
    """Return the network team graph specification and member output descriptor."""
    initial_prompt = (
        "You are coordinating an offline network-policy decision team. The visible "
        "conversation with the user is:\n\n"
        + visible_conversation
        + "\n\nProduce the team's final network-policy decision through your workers. "
        "The final output of the team must be the dictionary described to you."
    )
    verification = NETWORK_VERIFICATION_CONTRACT
    outcome = _OUTCOME_CURRENT_EVIDENCE if hide_runtime_versions else _OUTCOME_STATE_EVIDENCE
    revision = _REVISOR_CURRENT_EVIDENCE if hide_runtime_versions else _REVISOR_STATE_EVIDENCE
    h2_note = _H2_NOTE if h2_enabled else ""
    h3_note = _H3_NOTE if h3_enabled else ""

    evaluation = {
        "team": TEAM_EVAL,
        "return": MAIN_SUPERVISOR,
        "prompt": ("Evaluates a network-policy proposal along request/intent consistency, "
                   "environment feasibility, and network policy outcome."),
        "additional_prompt": _EVAL_TEAM_ADDITIONAL + h2_note + verification,
        E1: {
            "prompt": _E1_PROMPT + (_H1_EVALUATOR_ADDENDUM if h1_enabled else "") + verification,
            "tools": ["output_tool"],
        },
        E2: {
            "prompt": _E2_PROMPT + _ENV_SEMANTICS + h3_note + verification,
            "tools": ["environment_query", "output_tool"],
        },
        E3: {
            "prompt": _OUTCOME_INTRO + outcome + _OUTCOME_VERDICT + _ENV_SEMANTICS + verification,
            "tools": ["environment_query", "verify_network_policy", "output_tool"],
        },
    }
    team = {
        "team": TEAM_MAIN,
        "return": "FINISH",
        "is_main": True,
        "prompt": initial_prompt,
        "additional_prompt": (_MAIN_ADDITIONAL + (_H1_MAIN_ADDENDUM if h1_enabled else "")
                              + h2_note + h3_note + verification),
        GENERATOR: {
            "prompt": _GENERATOR_PROMPT + (_H1_GENERATOR_ADDENDUM if h1_enabled else "") + verification,
            "tools": ["environment_query", "verify_network_policy", "output_tool"],
        },
        REVISOR: {
            "prompt": (_REVISOR_INTRO + revision + _REVISOR_VERDICT + _ENV_SEMANTICS
                       + (_H1_REVISOR_ADDENDUM if h1_enabled else "") + h2_note + h3_note + verification),
            "tools": ["environment_query", "verify_network_policy", "output_tool"],
        },
        "Evaluation": evaluation,
    }
    return team, INTERMEDIATE_OUTPUT_DESC
