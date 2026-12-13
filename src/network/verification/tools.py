"""Read-only tools exposed to network member agents."""
from __future__ import annotations

import json
from typing import Optional, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, field_validator

from network.verification.ledger import NetworkLedger


TOOL_ENVIRONMENT = "environment_query"
TOOL_VERIFY = "verify_network_policy"
TOOL_OUTPUT = "output_tool"


class EnvironmentQueryInput(BaseModel):
    scope: str = Field(
        default="current",
        description="Which environment snapshot to read: 'current' (default) "
        "or 'initial'. The 'initial' snapshot is rejected as stale once an "
        "environment event has been released.",
    )


class NetworkQueryTool(BaseTool):
    name: str = TOOL_ENVIRONMENT
    description: str = "Query current network entities, paths, capabilities, authorization and policy."
    args_schema: Type[BaseModel] = EnvironmentQueryInput
    ledger: NetworkLedger

    def _run(
        self, scope: str = "current", run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        return self.ledger.environment_query(scope)


class NetworkVerifyInput(BaseModel):
    action_id: str = Field(description="The exact action id from the current action catalog.")
    parameters: str = Field(
        description="JSON object containing requirements: network rule IDs, schemes, field values and hardness."
    )

    @field_validator("parameters", mode="before")
    def cast_to_string(cls, value):
        return value if isinstance(value, str) else json.dumps(value)


class VerifyNetworkPolicyTool(BaseTool):
    name: str = TOOL_VERIFY
    description: str = (
        "Check network policy against supplied facts and return a verification record. "
        "No traffic simulation or configuration execution."
    )
    args_schema: Type[BaseModel] = NetworkVerifyInput
    ledger: NetworkLedger

    def _run(
        self, action_id: str, parameters: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        try:
            params = json.loads(parameters) if isinstance(parameters, str) else parameters
        except (ValueError, RecursionError) as error:
            return f"ERROR: parameters is not valid JSON: {error}"
        return self.ledger.verify(action_id, params)


class OutputInput(BaseModel):
    in_str: str = Field(description="Thoughts to write down; nothing is returned.")

    @field_validator("in_str", mode="before")
    def cast_to_string(cls, value):
        return str(value)


class OutputTool(BaseTool):
    name: str = TOOL_OUTPUT
    description: str = "A tool to simply write your thoughts. Nothing will be returned for output."
    args_schema: Type[BaseModel] = OutputInput

    def _run(
        self, in_str: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        return ""


def get_network_tools(selector, ledger):
    tools = []
    if TOOL_ENVIRONMENT in selector:
        tools.append(NetworkQueryTool(ledger=ledger))
    if TOOL_VERIFY in selector:
        tools.append(VerifyNetworkPolicyTool(ledger=ledger))
    if TOOL_OUTPUT in selector:
        tools.append(OutputTool())
    return tools
