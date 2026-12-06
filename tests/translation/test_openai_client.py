"""
TDD tests for OpenAI client adapter.
These tests define the behavior of the LLM client port and adapter.

Transport-level retry behavior (attempt bounds, classification, budgets,
cancellation) lives in test_transport_retry.py, which exercises the real
SDK over a mocked HTTP transport. The tests here cover the adapter's
response handling around the transport seam.
"""
import pytest
from unittest.mock import patch, MagicMock
from openai import APIConnectionError, RateLimitError

# These imports will FAIL until we create the modules
from translation.llm_client import LLMClient
from translation.openai_client import OpenAIClient, RETRY_NUMS
from translation.transport import FatalProviderError, ProviderUnavailableError

import httpx


def _connection_error(message='Connection error'):
    """A typed transient failure the retry policy recognizes."""
    return APIConnectionError(
        request=httpx.Request('POST', 'http://localhost:8080/v1/chat/completions'),
    )


def _fake_time(mock_time):
    """No sleeps and a still clock: budgets and backoffs play out instantly."""
    mock_time.sleep = lambda seconds: None
    mock_time.monotonic = lambda: 0.0


class TestLLMClientProtocol:
    """Test that LLMClient is a valid Protocol."""

    def test_llm_client_is_protocol(self):
        """Test that LLMClient is defined as a Protocol."""
        from typing import Protocol
        # Check if LLMClient is a Protocol
        assert issubclass(LLMClient, Protocol)


class TestOpenAIClientInitialization:
    """Test OpenAI client adapter initialization."""

    @pytest.mark.parametrize('key, expected', [('', 'local-only'), ('secret', 'secret')])
    @patch('translation.openai_client.OpenAI')
    def test_sdk_receives_nonempty_key(self, sdk, key, expected):
        OpenAIClient('http://127.0.0.1:8080/v1', 'local', api_key=key)
        assert sdk.call_args.kwargs['api_key'] == expected

    def test_initialization_with_basic_params(self):
        """Test client initialization with basic parameters."""
        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            model="llama-3.2-3b-instruct"
        )
        assert client.api_url == "http://localhost:8080/v1"
        assert client.model == "llama-3.2-3b-instruct"

    def test_initialization_with_all_params(self):
        """Test client initialization with all parameters."""
        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            api_key="test-key",
            proxy="http://proxy:8080",
            timeout=120.0,
            model="llama-3.2-3b-instruct"
        )
        assert client.api_url == "http://localhost:8080/v1"
        assert client.api_key == "test-key"
        assert client.proxy == "http://proxy:8080"
        assert client.timeout == 120.0

    def test_default_values(self):
        """Test default parameter values."""
        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            model="llama-3.2-3b-instruct"
        )
        assert client.api_key == ''
        assert client.proxy is None
        assert client.timeout == 180.0

    @patch('translation.openai_client.OpenAI')
    @patch('translation.openai_client.httpx.Client')
    def test_local_trust_env_false_builds_an_explicit_transport(self, http_client, sdk):
        OpenAIClient('http://localhost:8080/v1', 'm', trust_env=False)

        assert http_client.call_args.kwargs['trust_env'] is False
        assert sdk.call_args.kwargs['http_client'] is http_client.return_value

    @patch('translation.openai_client.OpenAI')
    def test_remote_analysis_controls_are_not_sent(self, mock_openai):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.return_value = MagicMock(choices=[MagicMock(
            message=MagicMock(content='{"summary":"x"}'), finish_reason='stop',
        )])

        OpenAIClient(
            'https://api.example.com/v1', 'm', analysis_controls=False,
        ).complete_analysis(
            messages=[{'role': 'user', 'content': 'Analyze'}],
            model='m', max_tokens=768, temperature=0.2,
            response_schema={'type': 'object'},
        )

        request = sdk.chat.completions.create.call_args.kwargs
        assert 'extra_body' not in request
        assert 'response_format' not in request


class TestOpenAIClientComplete:
    """Test the complete() method of OpenAIClient."""

    @patch('translation.openai_client.OpenAI')
    def test_complete_basic_call(self, mock_openai):
        """Test basic API call through complete()."""
        # Setup mock
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = 'Test response'
        mock_client.chat.completions.create.return_value = mock_response

        # Create client and call
        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            model="llama-3.2-3b-instruct"
        )

        messages = [
            {'role': 'system', 'content': 'You are a translator.'},
            {'role': 'user', 'content': 'Translate hello.'}
        ]

        result = client.complete(
            messages=messages,
            model="llama-3.2-3b-instruct",
            max_tokens=1000,
            temperature=0.5
        )

        # Verify result
        assert result == 'Test response'

        # Verify API was called correctly
        mock_client.chat.completions.create.assert_called_once()
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs['model'] == 'llama-3.2-3b-instruct'
        assert call_args.kwargs['max_tokens'] == 1000
        assert call_args.kwargs['temperature'] == 0.5
        assert 'messages' in call_args.kwargs

    @patch('translation.openai_client.OpenAI')
    def test_complete_keeps_model_thinking_by_default(self, mock_openai):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.return_value = MagicMock(choices=[MagicMock(
            message=MagicMock(content='ok'), finish_reason='stop',
        )])

        OpenAIClient('http://localhost:8080/v1', 'm').complete(
            messages=[{'role': 'user', 'content': 'hi'}],
            model='m', max_tokens=32, temperature=0.2,
        )

        request = sdk.chat.completions.create.call_args.kwargs
        assert 'extra_body' not in request

    @patch('translation.openai_client.OpenAI')
    def test_complete_can_disable_model_thinking(self, mock_openai):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.return_value = MagicMock(choices=[MagicMock(
            message=MagicMock(content='ok'), finish_reason='stop',
        )])

        OpenAIClient(
            'http://localhost:8080/v1', 'm', disable_thinking=True,
        ).complete(
            messages=[{'role': 'user', 'content': 'hi'}],
            model='m', max_tokens=32, temperature=0.2,
        )

        request = sdk.chat.completions.create.call_args.kwargs
        assert request['extra_body'] == {
            'chat_template_kwargs': {'enable_thinking': False}}

    @patch('translation.openai_client.time')
    @patch('translation.openai_client.OpenAI')
    def test_complete_with_retry_on_error(self, mock_openai, mock_time):
        """Test that complete() retries on transient errors."""
        _fake_time(mock_time)
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Fail once with a typed transient error, then succeed
        responses = [
            _connection_error(),
            MagicMock(choices=[MagicMock(message=MagicMock(content='Success'))]),
        ]
        mock_client.chat.completions.create.side_effect = responses

        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            model="llama-3.2-3b-instruct"
        )

        messages = [{'role': 'user', 'content': 'Test'}]

        result = client.complete(
            messages=messages,
            model="llama-3.2-3b-instruct",
            max_tokens=1000,
            temperature=0.5
        )

        assert result == 'Success'
        assert mock_client.chat.completions.create.call_count == 2

    @patch('translation.openai_client.time')
    @patch('translation.openai_client.OpenAI')
    def test_complete_raises_after_max_retries(self, mock_openai, mock_time):
        """Test that complete() raises after the transport budget is spent."""
        _fake_time(mock_time)
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Always fail with a typed transient error
        mock_client.chat.completions.create.side_effect = _connection_error()

        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            model="llama-3.2-3b-instruct"
        )

        messages = [{'role': 'user', 'content': 'Test'}]

        with pytest.raises(ProviderUnavailableError):
            client.complete(
                messages=messages,
                model="llama-3.2-3b-instruct",
                max_tokens=1000,
                temperature=0.5
            )

        # Should have retried up to the policy bound (RETRY_NUMS = 3)
        assert mock_client.chat.completions.create.call_count == RETRY_NUMS

    @patch('translation.openai_client.OpenAI')
    def test_complete_with_rate_limit_retry(self, mock_openai):
        """Test retry on rate limit errors."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # Rate limit once, then succeed
        responses = [
            RateLimitError('Rate limit exceeded', response=MagicMock(), body=None),
            MagicMock(choices=[MagicMock(message=MagicMock(content='Success'))]),
        ]
        mock_client.chat.completions.create.side_effect = responses

        client = OpenAIClient(
            api_url="http://localhost:8080/v1",
            model="llama-3.2-3b-instruct"
        )

        messages = [{'role': 'user', 'content': 'Test'}]

        result = client.complete(
            messages=messages,
            model="llama-3.2-3b-instruct",
            max_tokens=1000,
            temperature=0.5
        )

        assert result == 'Success'
        assert mock_client.chat.completions.create.call_count == 2


def _truncated_response(content):
    """Build a response that stopped because it hit the token limit."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.choices[0].finish_reason = 'length'
    return response


class TestTruncatedResponseHandling:
    """A length stop keeps whatever usable text arrived.

    Local models often emit a preamble before the YAML we asked for, so a
    request that runs out of budget usually still contains complete entries.
    Discarding that text made fully translated lines fall back to their
    untranslated source, and retrying it only repeated an identical failure
    because generation is deterministic at a fixed temperature.
    """

    @patch('translation.openai_client.OpenAI')
    def test_partial_content_is_returned_for_parsing(self, mock_openai):
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.return_value = _truncated_response(
            "- id: 1\n  translation: 完整的一行"
        )

        result = OpenAIClient(
            api_url="http://localhost:8080/v1", model="m"
        ).complete(
            messages=[{'role': 'user', 'content': 'Test'}],
            model="m", max_tokens=1024, temperature=0.2,
        )

        assert result == "- id: 1\n  translation: 完整的一行"

    @patch('translation.openai_client.OpenAI')
    def test_sdk_length_error_is_normalized_for_metadata_callers(self, mock_openai):
        """OpenAI 2.x may raise before returning the completion object."""
        from openai import LengthFinishReasonError

        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        response = _truncated_response('{"summary": "partial')
        response.usage = None
        mock_client.chat.completions.create.side_effect = (
            LengthFinishReasonError(completion=response)
        )

        result = OpenAIClient(
            api_url="http://localhost:8080/v1", model="m"
        ).complete_with_metadata(
            messages=[{'role': 'user', 'content': 'Test'}],
            model="m", max_tokens=768, temperature=0.2,
        )

        assert result.content == '{"summary": "partial'
        assert result.finish_reason == 'length'
        assert mock_client.chat.completions.create.call_count == 1

    @patch('translation.openai_client.OpenAI')
    def test_sdk_length_error_without_content_is_metadata_not_retry(self, mock_openai):
        from openai import LengthFinishReasonError

        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        response = _truncated_response(None)
        response.usage = None
        mock_client.chat.completions.create.side_effect = (
            LengthFinishReasonError(completion=response)
        )

        result = OpenAIClient(
            api_url="http://localhost:8080/v1", model="m"
        ).complete_with_metadata(
            messages=[{'role': 'user', 'content': 'Test'}],
            model="m", max_tokens=768, temperature=0.2,
        )

        assert result.content == ''
        assert result.finish_reason == 'length'
        assert mock_client.chat.completions.create.call_count == 1

    @patch('translation.openai_client.OpenAI')
    def test_truncation_is_not_retried(self, mock_openai):
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.return_value = _truncated_response(
            "- id: 1\n  translation: 部分"
        )

        OpenAIClient(api_url="http://localhost:8080/v1", model="m").complete(
            messages=[{'role': 'user', 'content': 'Test'}],
            model="m", max_tokens=1024, temperature=0.2,
        )

        assert mock_client.chat.completions.create.call_count == 1

    @patch('translation.openai_client.OpenAI')
    def test_empty_truncated_response_still_raises_without_retrying(
        self, mock_openai
    ):
        """Nothing usable came back, so there is genuinely nothing to parse.

        It still must not retry: the identical prompt would truncate again.
        """
        from openai import LengthFinishReasonError

        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.return_value = _truncated_response('   ')

        with pytest.raises(LengthFinishReasonError):
            OpenAIClient(api_url="http://localhost:8080/v1", model="m").complete(
                messages=[{'role': 'user', 'content': 'Test'}],
                model="m", max_tokens=1024, temperature=0.2,
            )

        assert mock_client.chat.completions.create.call_count == 1

    @patch('translation.openai_client.time')
    @patch('translation.openai_client.OpenAI')
    def test_transient_errors_are_still_retried(self, mock_openai, mock_time):
        """Excluding length stops must not disable retries in general."""
        _fake_time(mock_time)
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.side_effect = [
            _connection_error('Connection reset'),
            MagicMock(choices=[MagicMock(
                message=MagicMock(content='ok'), finish_reason='stop')]),
        ]

        result = OpenAIClient(
            api_url="http://localhost:8080/v1", model="m"
        ).complete(
            messages=[{'role': 'user', 'content': 'Test'}],
            model="m", max_tokens=1024, temperature=0.2,
        )

        assert result == 'ok'
        assert mock_client.chat.completions.create.call_count == 2


class TestAnalysisCompletion:
    @patch('translation.openai_client.OpenAI')
    def test_analysis_sends_schema_constraints_to_the_same_completion_endpoint(self, mock_openai):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.return_value = MagicMock(choices=[MagicMock(
            message=MagicMock(content='{"glossary":[]}'), finish_reason='stop',
        )])
        schema = {'type': 'object', 'properties': {'glossary': {
            'type': 'array', 'maxItems': 6, 'items': {'type': 'object'},
        }}}

        result = OpenAIClient('http://localhost:8080/v1', 'm').complete_analysis(
            messages=[{'role': 'user', 'content': 'Analyze subtitle data'}],
            model='m', max_tokens=768, temperature=0.2, response_schema=schema,
        )

        assert result.content == '{"glossary":[]}'
        request = sdk.chat.completions.create.call_args.kwargs
        assert request['response_format'] == {'type': 'json_schema', 'json_schema': {
            'name': 'story_context', 'strict': True, 'schema': schema,
        }}
        assert request['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
        assert sdk.chat.completions.create.call_count == 1

    @patch('translation.openai_client.OpenAI')
    def test_analysis_requests_json_without_template_thinking(self, mock_openai):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.return_value = MagicMock(choices=[MagicMock(
            message=MagicMock(content='{"summary":"A greeting"}'), finish_reason='stop',
        )])

        result = OpenAIClient('http://localhost:8080/v1', 'm').complete_analysis(
            messages=[{'role': 'user', 'content': 'Analyze subtitle data'}],
            model='m', max_tokens=768, temperature=0.2,
        )

        assert result.content == '{"summary":"A greeting"}'
        assert result.finish_reason == 'stop'
        request = sdk.chat.completions.create.call_args.kwargs
        assert request['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
        assert request['max_tokens'] == 768
        assert sdk.chat.completions.create.call_count == 1

    @pytest.mark.parametrize('sdk_error', [False, True])
    @pytest.mark.parametrize('content', [None, '{"summary":'])
    @patch('translation.openai_client.OpenAI')
    def test_analysis_still_reports_truncation_without_identical_retry(
        self, mock_openai, sdk_error, content,
    ):
        from openai import LengthFinishReasonError

        sdk = mock_openai.return_value
        response = _truncated_response(content)
        response.usage = None
        if sdk_error:
            sdk.chat.completions.create.side_effect = LengthFinishReasonError(completion=response)
        else:
            sdk.chat.completions.create.return_value = response

        result = OpenAIClient('http://localhost:8080/v1', 'm').complete_analysis(
            messages=[{'role': 'user', 'content': 'Analyze subtitle data'}],
            model='m', max_tokens=768, temperature=0.2,
        )

        assert result.content == (content or '')
        assert result.finish_reason == 'length'
        assert sdk.chat.completions.create.call_count == 1

    @patch('translation.openai_client.OpenAI')
    def test_rejected_analysis_controls_are_retried_without_them(self, mock_openai):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.side_effect = [
            FatalProviderError('BadRequestError (status 400): unrecognized field'),
            MagicMock(choices=[MagicMock(
                message=MagicMock(content='{"summary":"x"}'), finish_reason='stop',
            )]),
        ]

        result = OpenAIClient('http://localhost:8080/v1', 'm').complete_analysis(
            messages=[{'role': 'user', 'content': 'Analyze'}],
            model='m', max_tokens=768, temperature=0.2,
            response_schema={'type': 'object'},
        )

        assert result.content == '{"summary":"x"}'
        assert sdk.chat.completions.create.call_count == 2
        retry = sdk.chat.completions.create.call_args_list[-1].kwargs
        assert 'extra_body' not in retry
        assert 'response_format' not in retry

    @patch('translation.openai_client.OpenAI')
    def test_rejected_analysis_controls_retry_also_drops_disable_thinking(
            self, mock_openai):
        # With disable_thinking on, the fallback must not re-add the very
        # chat_template_kwargs field the server just rejected.
        sdk = mock_openai.return_value
        sdk.chat.completions.create.side_effect = [
            FatalProviderError('BadRequestError (status 400): unrecognized field'),
            MagicMock(choices=[MagicMock(
                message=MagicMock(content='{"summary":"x"}'), finish_reason='stop',
            )]),
        ]

        result = OpenAIClient(
            'http://localhost:8080/v1', 'm', disable_thinking=True,
        ).complete_analysis(
            messages=[{'role': 'user', 'content': 'Analyze'}],
            model='m', max_tokens=768, temperature=0.2,
            response_schema={'type': 'object'},
        )

        assert result.content == '{"summary":"x"}'
        assert sdk.chat.completions.create.call_count == 2
        retry = sdk.chat.completions.create.call_args_list[-1].kwargs
        assert 'extra_body' not in retry
        assert 'response_format' not in retry

    @pytest.mark.parametrize('method_name', ['complete', 'complete_with_metadata'])
    @patch('translation.openai_client.OpenAI')
    def test_other_completion_callers_keep_existing_template_settings(self, mock_openai, method_name):
        sdk = mock_openai.return_value
        sdk.chat.completions.create.return_value = MagicMock(choices=[MagicMock(
            message=MagicMock(content='valid content'), finish_reason='stop',
        )])
        client = OpenAIClient('http://localhost:8080/v1', 'm')
        getattr(client, method_name)(
            messages=[{'role': 'user', 'content': 'Translate'}],
            model='m', max_tokens=768, temperature=0.2,
        )

        assert 'extra_body' not in sdk.chat.completions.create.call_args.kwargs
        assert 'response_format' not in sdk.chat.completions.create.call_args.kwargs


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
