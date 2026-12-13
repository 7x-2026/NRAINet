"""OpenAI-compatible transport for the frozen DeepSeek provider profiles."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import time
from typing import Any

import httpx
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import _convert_chunk_to_generation_chunk
from pydantic import Field

from language_models.call_audit import CallAudit
from language_models.call_journal import ACTIVE_CALL
from language_models.request_tracking import ACTIVE_STREAM


class StreamedCompletion:
    """Reassemble SSE into the same answer and tool-call schema as a JSON response."""
    def __init__(self):
        self.attempt = self.response = None
        self.merged = self.first = self.last = self.usage = self.model = self.finish_reason = None

    def add(self, chunk):
        data = chunk if isinstance(chunk, dict) else chunk.model_dump(exclude_none=True)
        if data.get("error"):
            raise httpx.RemoteProtocolError("Provider returned an error during completion streaming")
        self.model = data.get("model") or self.model
        self.usage = data.pop("usage", None) or self.usage
        if not data.get("choices"):
            return
        choice = data["choices"][0]
        self.finish_reason = choice.get("finish_reason") or self.finish_reason
        delta = choice.get("delta") or {}
        choice["delta"] = delta
        reasoning = delta.get("reasoning_content")
        if any(delta.get(field) for field in ("content", "reasoning_content", "tool_calls", "function_call")):
            self.last = time.monotonic()
            if self.first is None:
                self.first = self.last
        packet = _convert_chunk_to_generation_chunk(data, AIMessageChunk, None)
        if reasoning:
            packet.message.additional_kwargs["reasoning_content"] = reasoning
        self.merged = packet if self.merged is None else self.merged + packet

    def completion(self):
        if not self.finish_reason or self.merged is None:
            raise httpx.RemoteProtocolError("Provider stream ended before a complete choice")
        message = self.merged.message
        # Use raw tool arguments joined from SSE. The nonstreaming LangChain
        # parser then validates the complete JSON instead of accepting an
        # incrementally repaired tool-call fragment.
        return {"choices": [{"message": {**message.additional_kwargs, "role": "assistant",
                                          "content": message.content},
                             "finish_reason": self.finish_reason}],
                "usage": self.usage, "model": self.model}

    def finish(self, error=None):
        if self.attempt is not None:
            self.attempt.finish(self.response, error, usage=self.usage, model=self.model,
                                first=self.first, last=self.last)


class ProviderChatOpenAI(ChatOpenAI):
    """Keep existing LangChain tool binding and schema validation for every mode."""
    provider_tracking: Any = Field(exclude=True, repr=False)
    wire_stream: bool = False

    @contextmanager
    def _attempt_scope(self, run_manager, streamed):
        # Async LangChain callbacks can run on separate tasks. Bind the active
        # audit to the request coroutine using its actual LangChain run ID.
        audit = next((handle for handle in run_manager.handlers
                      if isinstance(handle, CallAudit) and handle.journal), None) if run_manager else None
        call_id = str(run_manager.run_id) if audit else None
        active = ACTIVE_CALL.set((audit.journal, call_id) if audit else None)
        stream = ACTIVE_STREAM.set(streamed)
        try:
            yield call_id
        except Exception as error:
            # Keep the original exception class for failure categorization.
            key = self.openai_api_key.get_secret_value()
            if key in str(error):
                error.args = (str(error).replace(key, "[REDACTED]"),)
            raise
        finally:
            ACTIVE_STREAM.reset(stream)
            ACTIVE_CALL.reset(active)

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        thinking = (payload.get("extra_body") or {}).get("thinking") or {}
        if thinking.get("type") == "enabled":
            for native, message in zip(payload["messages"], self._convert_input(input_).to_messages()):
                if native["role"] == "assistant" and message.additional_kwargs.get("reasoning_content"):
                    native["reasoning_content"] = message.additional_kwargs["reasoning_content"]
        return payload

    def _create_chat_result(self, response, generation_info=None):
        data = response if isinstance(response, dict) else response.model_dump()
        result = super()._create_chat_result(response, generation_info)
        for choice, generation in zip(data["choices"], result.generations):
            reasoning = choice["message"].get("reasoning_content")
            if reasoning is not None:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    @staticmethod
    def _tag(result, call_id):
        if call_id is not None:
            for generation in result.generations:
                generation.message.response_metadata["tapay_call_id"] = call_id
        return result

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        streamed = StreamedCompletion() if self.wire_stream and "response_format" not in kwargs else None
        with self.provider_tracking.limiter.slot(), self._attempt_scope(run_manager, streamed) as call_id:
            if streamed is None:
                result = super()._generate(messages, stop, run_manager, **kwargs)
            else:
                try:
                    payload = self._get_request_payload(messages, stop=stop, **{**kwargs, "stream": True})
                    with self.client.create(**payload) as response:
                        for chunk in response:
                            streamed.add(chunk)
                    result = self._create_chat_result(streamed.completion())
                except BaseException as error:
                    streamed.finish(error)
                    raise
                streamed.finish()
            return self._tag(result, call_id)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        streamed = StreamedCompletion() if self.wire_stream and "response_format" not in kwargs else None
        async with self.provider_tracking.limiter.async_slot():
            with self._attempt_scope(run_manager, streamed) as call_id:
                if streamed is None:
                    result = await super()._agenerate(messages, stop, run_manager, **kwargs)
                else:
                    try:
                        payload = self._get_request_payload(messages, stop=stop, **{**kwargs, "stream": True})
                        async with await self.async_client.create(**payload) as response:
                            async for chunk in response:
                                streamed.add(chunk)
                        result = self._create_chat_result(streamed.completion())
                    except BaseException as error:
                        await asyncio.to_thread(streamed.finish, error)
                        raise
                    await asyncio.to_thread(streamed.finish)
                return self._tag(result, call_id)

    def with_structured_output(self, schema=None, *, include_raw=False, **kwargs):
        chain = super().with_structured_output(schema, include_raw=True, **kwargs)

        def parsed(response):
            call_id = response["raw"].response_metadata.get("tapay_call_id")
            error = response["parsing_error"]
            value = response["parsed"]
            for callback in self.callbacks or []:
                if isinstance(callback, CallAudit) and callback.journal and call_id in callback.journal.calls:
                    callback.journal.structured_parse(call_id, error is None and value is not None)
            if include_raw:
                return response
            if error is not None:
                raise error
            return value

        return chain | RunnableLambda(parsed)
