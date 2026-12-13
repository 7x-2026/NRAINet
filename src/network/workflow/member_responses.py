"""Goal-independent member decoding shared by every five-group condition."""
from contextlib import contextmanager

from agents.response_context import MEMBER_RESPONSE_ADAPTER


class SharedMemberTransport:
    """No tool resolver, intent rendering, parameter filling or final policy."""
    def __init__(self):
        from network.intent.response_protocol import SharedMemberDecoder
        self._decoder = SharedMemberDecoder()

    @property
    def events(self):
        return self._decoder.events

    @contextmanager
    def formatting_context(self):
        token = MEMBER_RESPONSE_ADAPTER.set(self)
        try:
            yield
        finally:
            MEMBER_RESPONSE_ADAPTER.reset(token)

    def format_member(self, *args, **kwargs):
        return self._decoder.format_member(*args, **kwargs)
