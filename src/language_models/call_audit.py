"""Per-case model-call timing/usage with an optional durable local journal."""
from datetime import datetime, timezone
import threading
import time
from langchain_core.callbacks import BaseCallbackHandler
from language_models.call_journal import ACTIVE_CALL, CallJournal
from network.roles import role_from_messages


class CallAudit(BaseCallbackHandler):
    def __init__(self, directory=None, secrets=()):
        self.calls = {}
        self.structured_failures = []
        self.lock = threading.Lock()
        self.journal = CallJournal(directory, secrets) if directory else None
        self.local = threading.local()
        self.raise_error = True

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        role = role_from_messages(messages[0]) if messages else None
        tool_choice = kwargs.get('invocation_params', {}).get('tool_choice', {})
        function_name = tool_choice.get('function', {}).get('name', '') if isinstance(tool_choice, dict) else ''
        role_name = role[:100] if role else function_name or 'team'
        with self.lock:
            self.calls[str(run_id)] = {'role': role_name,
                'started_at': datetime.now(timezone.utc).isoformat(), '_start': time.monotonic(),
                'status': 'running', 'tokens': None, 'observed_retries': 0}
        self.local.last_call = str(run_id)
        if self.journal:
            self.journal.start(str(run_id), role_name, messages, kwargs.get('invocation_params', {}))
            ACTIVE_CALL.set((self.journal, str(run_id)))

    def on_retry(self, retry_state, *, run_id, **kwargs):
        with self.lock:
            if str(run_id) in self.calls:
                self.calls[str(run_id)]['observed_retries'] += 1

    def _finish(self, run_id, status, tokens=None, error=None):
        with self.lock:
            call = self.calls.get(str(run_id))
            if call is None: return
            call.update(status=status, tokens=tokens, error_type=error,
                finished_at=datetime.now(timezone.utc).isoformat(),
                wall_seconds=round(time.monotonic()-call['_start'],6))

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = (response.llm_output or {}).get('token_usage')
        if not usage:
            for group in response.generations:
                for generation in group:
                    usage = getattr(getattr(generation,'message',None),'usage_metadata',None)
                    if usage: break
                if usage: break
        self._finish(run_id, 'completed', usage)
        if self.journal:
            self.journal.finish(str(run_id), self.records_for(run_id), response=response)
            ACTIVE_CALL.set(None)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, 'error', error=type(error).__name__)
        if self.journal:
            self.journal.finish(str(run_id), self.records_for(run_id), error=error)
            ACTIVE_CALL.set(None)

    def structured_failure(self, role, attempt, error):
        with self.lock:
            self.structured_failures.append(dict(role=role, attempt=attempt,
                error_type=type(error).__name__, recorded_at=datetime.now(timezone.utc).isoformat()))
        if self.journal:
            self.journal.failure(getattr(self.local, 'last_call', None), role, attempt, error)

    def records_for(self, run_id):
        return {k:v for k,v in self.calls[str(run_id)].items() if not k.startswith('_')}

    def records(self):
        return [{k:v for k,v in call.items() if not k.startswith('_')} for call in self.calls.values()]


def attach_call_audit(llm, hooks, directory=None):
    key = getattr(llm, 'openai_api_key', None)
    secrets = [key.get_secret_value()] if hasattr(key, 'get_secret_value') else []
    audit = CallAudit(directory, secrets)
    instrumented = (hasattr(llm, 'model_copy') and
                    (getattr(llm, 'callbacks', None) is None or isinstance(llm.callbacks, list)))
    if instrumented:
        original = llm
        llm = llm.model_copy(update={'callbacks': list(llm.callbacks or [])+[audit]})
        for hook in (hooks.h1, hooks.h2):
            hook_model = getattr(hook, 'llm', None)
            if hook_model is original or any(isinstance(c, CallAudit) for c in (getattr(hook_model, 'callbacks', None) or [])):
                hook.llm = llm
    return llm, audit, instrumented


def record_structured_failure(llm, role, attempt, error):
    callbacks = getattr(llm, 'callbacks', None)
    for callback in callbacks if isinstance(callbacks, list) else []:
        if isinstance(callback, CallAudit):
            callback.structured_failure(role, attempt, error)
