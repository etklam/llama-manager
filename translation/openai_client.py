"""
OpenAI Client Adapter - Production adapter wrapping OpenAI SDK.

This module provides the production implementation of the LLMClient port,
wrapping the OpenAI SDK. The SDK client is built with ``max_retries=0``:
transport retries have exactly one owner, the centralized policy in
``translation.transport``.
"""
import logging
import time
from typing import Callable, List, Dict, Optional

import httpx
from openai import OpenAI, LengthFinishReasonError

from translation.llm_client import CompletionResult
from translation import transport
from translation.transport import (
    ProviderUnavailableError,
    TransportCancelledError,
    TransportStats,
    request_with_retry,
)

logger = logging.getLogger(__name__)

# Kept for callers that report the retry ceiling; the policy owns the value.
RETRY_NUMS = transport.MAX_ATTEMPTS


class OpenAIClient:
    """
    Production adapter: wraps the OpenAI SDK behind the LLMClient port.

    Transport retries, error classification, the elapsed budget and
    cancel-aware backoff all live in translation.transport; this adapter
    only builds the SDK client (with SDK retries disabled) and normalizes
    responses.
    """

    def __init__(
        self,
        api_url: str,
        model: str,
        api_key: str = '',
        proxy: str = None,
        timeout: float = 180.0,
        http_client: Optional[httpx.Client] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        redact_errors: bool = False,
        trust_env: Optional[bool] = None,
        analysis_controls: bool = True,
        disable_thinking: bool = False,
    ):
        """
        Initialize the OpenAI client adapter.

        Args:
            api_url: API endpoint URL
            model: Model name (stored for reference, passed to complete())
            api_key: API key if required (default: empty string)
            proxy: Proxy URL for HTTP client (default: None)
            timeout: Request timeout in seconds (default: 180.0)
            http_client: Pre-built httpx client (tests, shared transports).
                When given, this adapter never closes it; proxy is ignored.
            cancel_check: Run cancellation token checked before every HTTP
                dispatch and transport retry (may also be set as an
                attribute between runs).
            sleep_fn: Backoff waiter (injectable fake clock for tests).
            clock_fn: Elapsed-time clock (injectable fake for tests).
            trust_env: Whether httpx may read proxy/certificate environment
                variables. ``False`` is required for a local llama-server so
                an HTTP_PROXY cannot capture loopback traffic.
            analysis_controls: Whether analysis requests may send
                llama.cpp-specific controls (``chat_template_kwargs`` and a
                strict JSON schema). Remote OpenAI-compatible providers often
                reject them; local llama-server builds understand them.
            disable_thinking: Ask a local model's chat template for no
                reasoning block. Qwen3.5/Gemma 4 otherwise spend hundreds of
                tokens thinking before the first translated line.
        """
        self.redact_errors = redact_errors
        self.api_url = api_url
        self.model = model
        self.api_key = api_key
        self.proxy = proxy
        self.timeout = timeout
        self.trust_env = trust_env
        self.analysis_controls = analysis_controls
        self.disable_thinking = disable_thinking
        self.cancel_check = cancel_check
        self.stats = TransportStats()
        self._sleep = sleep_fn or time.sleep
        self._clock = clock_fn or time.monotonic
        self._injected_http_client = http_client is not None

        # Deterministic initialization: the SDK client (and its connection
        # pool) exists from construction, not on first use.
        client_kwargs = {
            'api_key': self.api_key or 'local-only',
            'base_url': self.api_url,
            'timeout': self.timeout,
            # One retry owner: the transport policy in translation.transport.
            'max_retries': 0,
        }
        self._owns_http_client = False
        if http_client is not None:
            client_kwargs['http_client'] = http_client
        elif self.proxy:
            client_kwargs['http_client'] = httpx.Client(
                proxy=self.proxy,
                timeout=httpx.Timeout(self.timeout, connect=30.0),
                trust_env=True if trust_env is None else trust_env,
            )
            self._owns_http_client = True
        elif trust_env is False:
            # Own the transport so environment proxy settings cannot route a
            # localhost llama-server request through a system proxy.
            client_kwargs['http_client'] = httpx.Client(
                timeout=httpx.Timeout(self.timeout, connect=30.0),
                trust_env=False,
            )
            self._owns_http_client = True

        self._client = OpenAI(**client_kwargs)
        self._closed = False

    def _get_client(self) -> OpenAI:
        """Return the SDK client built at construction time."""
        return self._client

    def close(self) -> None:
        """Close the clients this adapter created.

        Idempotent. The SDK's close() also closes the httpx client riding
        inside it, so with an injected http_client the SDK close is skipped
        entirely: the injected transport's owner decides its lifetime.
        """
        if self._closed:
            return
        self._closed = True
        if self._injected_http_client:
            return
        try:
            self._client.close()
        except Exception:  # pragma: no cover - defensive on SDK changes
            logger.debug('[OpenAIClient] close ignored an SDK error', exc_info=True)

    def _counted_dispatch(self, kwargs: dict):
        """One logical request through the transport retry policy."""
        self.stats.record_logical()
        client = self._get_client()
        return request_with_retry(
            lambda: client.chat.completions.create(**kwargs),
            cancel_check=self.cancel_check,
            sleeper=self._sleep,
            clock=self._clock,
            stats=self.stats,
            on_event=self._log_attempt,
        )

    @staticmethod
    def _log_attempt(event: dict) -> None:
        # Attempt diagnostics only: status, error type, timing. Never the
        # request body, credentials, or the provider's response payload.
        level_name = event.pop('level', 'DEBUG')
        level = getattr(logging, level_name if level_name in ('DEBUG', 'INFO') else 'WARNING')
        logger.log(level, '[OpenAIClient] %s', event)

    # Retries exist for transient faults (connection drops, rate limits). A
    # length stop is not transient: the same prompt at the same temperature
    # produces the same over-long generation, so re-sending it only adds the
    # backoff delay before failing identically. The transport policy
    # classifies it as context-length and never retries it.
    def complete(
        self,
        messages: List[Dict[str, object]],
        model: str,
        max_tokens: int,
        temperature: float
    ) -> str:
        """
        Send messages and return the raw text response.

        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            model: Model name to use for generation
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-2)

        Returns:
            Raw text content from the LLM response

        Raises:
            RuntimeError: If the response has no usable shape
            LengthFinishReasonError: If the response was truncated with no
                usable content
            ProviderUnavailableError: Transport retries exhausted
            FatalProviderError: The provider rejected the request outright
            TransportCancelledError: The run was cancelled before dispatch
        """
        return self._request_completion(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            allow_empty_length=False,
        ).content

    def complete_with_metadata(
        self,
        messages: List[Dict[str, object]],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> CompletionResult:
        """Complete a request while retaining its finish reason.

        Translation callers keep using ``complete`` and therefore retain the
        existing partial-content salvage behavior. Strict structured callers,
        such as story analysis, can reject a length-stopped JSON document.
        """
        return self._request_completion(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            allow_empty_length=True,
        )

    def complete_analysis(
        self,
        messages: List[Dict[str, object]],
        model: str,
        max_tokens: int,
        temperature: float,
        response_schema: Optional[Dict] = None,
    ) -> CompletionResult:
        """Reserve structured-analysis output for JSON instead of reasoning.

        Supporting llama-server templates honor this per-request control.
        Other completion callers retain their existing template settings, and
        a template that ignores the control still faces strict length checks.

        ``analysis_controls`` is False for remote profiles: an OpenAI-compatible
        provider may reject the llama.cpp-only ``chat_template_kwargs`` field or
        the strict JSON schema. If a local build does not advertise the schema
        either, the 400/422 rejection is retried once without the controls so
        the JSON prompt and local validation still have a chance to work.
        """
        controls = self.analysis_controls
        extra_body = (
            {'chat_template_kwargs': {'enable_thinking': False}}
            if controls else None
        )
        response_format = (
            {'type': 'json_schema', 'json_schema': {
                'name': 'story_context', 'strict': True, 'schema': response_schema,
            }} if controls and response_schema is not None else None
        )
        try:
            return self._request_completion(
                messages=messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                allow_empty_length=True,
                extra_body=extra_body,
                response_format=response_format,
            )
        except transport.FatalProviderError as error:
            if not controls:
                raise
            message = str(error).lower()
            rejected_controls = any(marker in message for marker in (
                '400', '422', 'unrecognized', 'unsupported', 'unknown',
                'invalid',
            ))
            if not rejected_controls:
                raise
            logger.warning(
                '[OpenAIClient] analysis controls were rejected; retrying '
                'without chat_template_kwargs/response_format'
            )
            return self._request_completion(
                messages=messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                allow_empty_length=True,
                include_thinking_control=False,
            )

    def _request_completion(
        self,
        messages: List[Dict[str, object]],
        model: str,
        max_tokens: int,
        temperature: float,
        allow_empty_length: bool,
        extra_body: Optional[Dict] = None,
        response_format: Optional[Dict] = None,
        include_thinking_control: bool = True,
    ) -> CompletionResult:
        kwargs = {
            'model': model,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'frequency_penalty': 0,
            'messages': messages,
        }
        if self.disable_thinking and include_thinking_control:
            # Merge instead of replacing: analysis callers already send
            # chat_template_kwargs for their own controls. The analysis
            # retry opts out so a server that rejected the field is not
            # handed it again on the fallback request.
            merged = dict(extra_body or {})
            template_kwargs = dict(merged.get('chat_template_kwargs') or {})
            template_kwargs.setdefault('enable_thinking', False)
            merged['chat_template_kwargs'] = template_kwargs
            extra_body = merged
        if extra_body is not None:
            kwargs['extra_body'] = extra_body
        if response_format is not None:
            kwargs['response_format'] = response_format

        length_error = None

        try:
            response = self._counted_dispatch(kwargs)
        except LengthFinishReasonError as error:
            # SDK parsing paths can raise before returning a chat completion
            # when finish_reason is "length". The completion is
            # still attached to the exception, including any partial content.
            # Normalize that SDK behavior so metadata callers can shrink a
            # structured request instead of failing before seeing the reason.
            response = error.completion
            length_error = error
            logger.warning(
                '[OpenAIClient] SDK reported a length-stopped response; '
                'recovering its completion metadata'
            )
        except (ProviderUnavailableError, TransportCancelledError) as error:
            # The endpoint rides along so a remote-profile failure names the
            # provider instead of surfacing as a bare "connection error".
            detail = type(error).__name__ if self.redact_errors else error
            logger.error(f'[OpenAIClient] API call failed ({self.api_url}): {detail}')
            raise
        except Exception as e:
            detail = type(e).__name__ if self.redact_errors else e
            logger.error(f'[OpenAIClient] API call failed ({self.api_url}): {detail}')
            if self.redact_errors:
                if isinstance(e, (transport.FatalProviderError, transport.ContextLengthError)):
                    raise type(e)(f'Provider rejected request ({type(e).__name__}); check runtime/model settings') from e
                raise RuntimeError(f'Invalid provider response ({type(e).__name__})') from e
            raise

        # Validate response. A malformed body is a content problem for the
        # caller's recovery path, not a transport fault, so it is never
        # retried here.
        if isinstance(response, str):
            raise RuntimeError(f'Invalid response type: {type(response).__name__}')

        if not hasattr(response, 'choices') or not response.choices:
            raise RuntimeError('Invalid response - no choices')

        content = response.choices[0].message.content

        # A truncated response is not automatically a failed one. Local models
        # often prepend commentary and then emit the YAML we asked for, so by
        # the time the token budget runs out there is usually a complete entry
        # or two in hand. Returning that partial text lets the caller's parser
        # salvage what arrived; discarding it here caused fully translated lines
        # to fall back to their untranslated source. Only raise when nothing
        # usable came back, since then there is genuinely nothing to parse.
        if response.choices[0].finish_reason == 'length':
            if content and content.strip():
                logger.warning(
                    '[OpenAIClient] Response hit the token limit; returning '
                    'the partial content for parsing'
                )
                return CompletionResult(content.strip(), "length")
            if allow_empty_length:
                return CompletionResult('', "length")
            if length_error is not None:
                raise length_error
            raise LengthFinishReasonError(completion=response)

        if content is None:
            raise RuntimeError(
                f"[OpenAIClient] None content - finish_reason: "
                f"{response.choices[0].finish_reason}"
            )

        if not content or not content.strip():
            return CompletionResult('', response.choices[0].finish_reason)

        return CompletionResult(content.strip(), response.choices[0].finish_reason)

    def __repr__(self) -> str:
        """String representation of the client (never includes the key)."""
        return (
            f"OpenAIClient("
            f"api_url='{self.api_url}', "
            f"model='{self.model}', "
            f"timeout={self.timeout})"
        )
