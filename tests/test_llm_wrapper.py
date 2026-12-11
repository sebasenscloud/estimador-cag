from types import SimpleNamespace

import httpx
import openai
import pytest
from instructor.core.exceptions import (
    IncompleteOutputException,
    InstructorRetryException,
)

from app.config import settings
from app.domain.schemas import EstimationResult
from app.foundation.llm import wrapper as llm_wrapper

SYSTEM_PROMPT = "Sos un estimador experto de proyectos de software."
USER_MESSAGE = "<descripcion>App de turnos con login y calendario.</descripcion>"


class FakeCompletions:
    def __init__(self, result=None, error=None, rejected=0):
        self.result = result
        self.error = error
        self.rejected = rejected  # respuestas que "no pasan la validación"
        self.calls = []
        self.hooks = {}

    def create_with_completion(self, **kwargs):
        self.calls.append(kwargs)
        for _ in range(self.rejected):
            self.hooks["parse:error"](ValueError("la suma no cierra"))
        if self.error is not None:
            raise self.error
        usage = SimpleNamespace(prompt_tokens=1200, completion_tokens=300)
        return self.result, SimpleNamespace(usage=usage)


@pytest.fixture
def fake_completions(monkeypatch, estimation_result):
    completions = FakeCompletions(result=estimation_result)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        on=lambda name, handler: completions.hooks.__setitem__(name, handler),
    )
    monkeypatch.setattr(llm_wrapper, "get_client", lambda: client)
    monkeypatch.setattr(settings, "llm_model", "anthropic/claude-haiku-4-5")
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    return completions


def generate():
    return llm_wrapper.generate_structured(
        SYSTEM_PROMPT, USER_MESSAGE, EstimationResult
    )


def test_sends_system_and_user_as_separate_messages(fake_completions):
    generate()

    assert fake_completions.calls[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_MESSAGE},
    ]


def test_asks_instructor_for_the_response_model_with_retries(fake_completions):
    generate()
    call = fake_completions.calls[0]

    assert call["response_model"] is EstimationResult
    assert call["max_retries"] == settings.llm_max_retries
    assert call["model"] == "anthropic/claude-haiku-4-5"
    assert call["api_key"] == "fake-key"


def test_returns_the_validated_result(fake_completions, estimation_result):
    assert generate().result == estimation_result


def test_every_call_returns_its_metrics(fake_completions):
    metrics = llm_wrapper.generate_structured(
        SYSTEM_PROMPT, USER_MESSAGE, EstimationResult, purpose="estimation"
    ).metrics

    assert metrics.purpose == "estimation"
    assert metrics.model == "anthropic/claude-haiku-4-5"
    assert metrics.provider == "anthropic"
    assert metrics.latency_ms >= 0
    assert (metrics.tokens_in, metrics.tokens_out) == (1200, 300)
    # claude-haiku-4-5: 1 USD por millón de entrada y 5 USD por millón de salida
    assert metrics.cost_usd == pytest.approx(1200 * 1 / 1e6 + 300 * 5 / 1e6)


@pytest.mark.parametrize(
    ("model", "tokens_in", "tokens_out", "expected"),
    [
        ("anthropic/claude-haiku-4-5", 1_000_000, 1_000_000, 6.0),
        ("openai/gpt-4o-mini", 1_000_000, 0, 0.15),
        ("gpt-4o-mini", 0, 1_000_000, 0.60),
        ("anthropic/modelo-desconocido", 1000, 1000, None),
        ("anthropic/claude-haiku-4-5", None, 100, None),
    ],
)
def test_estimate_cost_uses_model_costs(model, tokens_in, tokens_out, expected):
    assert llm_wrapper.estimate_cost(model, tokens_in, tokens_out) == expected


def test_missing_api_key_raises_provider_error(fake_completions, monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", None)

    with pytest.raises(llm_wrapper.LLMProviderError, match="anthropic"):
        generate()


def test_exhausted_retries_raise_invalid_output_error(fake_completions):
    fake_completions.error = InstructorRetryException(
        "total_cost_eur no coincide", n_attempts=3, total_usage=0
    )

    with pytest.raises(llm_wrapper.InvalidLLMOutputError, match="3 intentos"):
        generate()


def test_truncated_output_raises_invalid_output_error(fake_completions):
    """Llegar a max_tokens no es un error del proveedor: es una salida inválida."""
    fake_completions.error = IncompleteOutputException(last_completion=None)

    with pytest.raises(llm_wrapper.InvalidLLMOutputError, match="MAX_TOKENS"):
        generate()


def test_api_errors_raise_provider_error(fake_completions):
    fake_completions.error = openai.APIConnectionError(
        request=httpx.Request("POST", "https://api.example.com")
    )

    with pytest.raises(llm_wrapper.LLMProviderError):
        generate()


def test_stream_structured_yields_instructor_partials(monkeypatch):
    calls = []

    def create_partial(**kwargs):
        calls.append(kwargs)
        yield "parcial 1"
        yield "parcial 2"

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create_partial=create_partial))
    )
    monkeypatch.setattr(llm_wrapper, "get_client", lambda: client)
    monkeypatch.setattr(settings, "llm_model", "anthropic/claude-haiku-4-5")
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")

    pieces = list(
        llm_wrapper.stream_structured(SYSTEM_PROMPT, USER_MESSAGE, EstimationResult)
    )

    assert pieces == ["parcial 1", "parcial 2"]
    assert calls[0]["response_model"] is EstimationResult
    assert calls[0]["messages"][0]["role"] == "system"


class FakeLiteLLMStream:
    """Imita el CustomStreamWrapper de LiteLLM: es iterable síncrono Y asíncrono.

    Esa doble naturaleza es la que confundía a Instructor y hacía que el
    streaming parcial devolviera un generador async.
    """

    def __init__(self, arguments_pieces: list[str]):
        self._chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    function=SimpleNamespace(arguments=piece)
                                )
                            ],
                        )
                    )
                ]
            )
            for piece in arguments_pieces
        ]

    def __iter__(self):
        return iter(self._chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise AssertionError("El cliente síncrono no debería iterar en modo async")


def test_partial_streaming_through_real_instructor(monkeypatch, estimation_result):
    payload = estimation_result.model_dump_json()
    pieces = [payload[i : i + 40] for i in range(0, len(payload), 40)]

    def fake_litellm_completion(**kwargs):
        assert kwargs["stream"] is True
        return FakeLiteLLMStream(pieces)

    monkeypatch.setattr(llm_wrapper.litellm, "completion", fake_litellm_completion)
    monkeypatch.setattr(settings, "llm_model", "anthropic/claude-haiku-4-5")
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    partials = list(
        llm_wrapper.stream_structured(SYSTEM_PROMPT, USER_MESSAGE, EstimationResult)
    )

    assert len(partials) > 1
    final = EstimationResult.model_validate(partials[-1].model_dump(warnings=False))
    assert final == estimation_result


def test_generate_from_messages_sends_the_array_unchanged(fake_completions):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "turno anterior"},
        {"role": "assistant", "content": "respuesta anterior"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_MESSAGE},
                {"type": "file", "file": {"file_id": "file_123"}},
            ],
        },
    ]

    llm_wrapper.generate_structured_from_messages(messages, EstimationResult)

    assert fake_completions.calls[0]["messages"] == messages


def test_validation_retries_are_counted_in_the_metrics(fake_completions):
    fake_completions.rejected = 2

    call = llm_wrapper.generate_structured("system", "user", EstimationResult)

    assert call.metrics.validation_retries == 2


def test_no_retries_by_default(fake_completions):
    call = llm_wrapper.generate_structured("system", "user", EstimationResult)

    assert call.metrics.validation_retries == 0


def test_each_call_gets_its_own_client_so_hooks_do_not_pile_up():
    """Regresión: con un cliente compartido, cada llamada le sumaba un hook."""
    first, second = llm_wrapper.get_client(), llm_wrapper.get_client()

    first.on("parse:error", lambda error: None)

    assert first is not second
    assert not any(second.hooks._handlers.values())


def test_generate_text_returns_plain_text_with_metrics(monkeypatch):
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        usage = SimpleNamespace(
            prompt_tokens=800, completion_tokens=40, cache_read_input_tokens=0
        )
        message = SimpleNamespace(content="  Contexto breve.  ")
        return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(llm_wrapper.litellm, "completion", fake_completion)
    monkeypatch.setattr(settings, "llm_model", "anthropic/claude-haiku-4-5")
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")

    call = llm_wrapper.generate_text(
        [{"role": "user", "content": "hola"}],
        purpose="contextual_chunking",
        max_tokens=200,
    )

    assert call.result == "Contexto breve."
    assert (call.metrics.purpose, call.metrics.tokens_in) == (
        "contextual_chunking",
        800,
    )
    assert call.metrics.cost_usd > 0
    assert seen["max_tokens"] == 200
