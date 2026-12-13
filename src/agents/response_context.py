"""Optional member-response transport extension; default behavior is unchanged."""
from contextvars import ContextVar

MEMBER_RESPONSE_ADAPTER = ContextVar("member_response_adapter", default=None)
