"""Configure one LangChain chat model and share its call policy across RAG tasks."""

import math
import os
from collections.abc import Mapping
from contextvars import ContextVar
from importlib import import_module
from time import perf_counter, sleep
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import Runnable

PROVIDERS = {
    "groq": ("langchain_groq", "ChatGroq", "GROQ_API_KEY", "Groq"),
    "openai": ("langchain_openai", "ChatOpenAI", "OPENAI_API_KEY", "OpenAI"),
    "gemini": ("langchain_google_genai", "ChatGoogleGenerativeAI", "GOOGLE_API_KEY", "Gemini"),
    "anthropic": ("langchain_anthropic", "ChatAnthropic", "ANTHROPIC_API_KEY", "Anthropic"),
    "ollama": ("langchain_ollama", "ChatOllama", None, "Ollama"),
}
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
Result = TypeVar("Result")
# Optional in-memory measurements for the benchmark. Normal CLI calls skip it.
MODEL_TRACE: ContextVar[list[dict] | None] = ContextVar("model_trace", default=None)


class ModelConfigurationError(ValueError):
    """A model setting needs attention. Messages contain setting names only."""


def initialize_model(
    settings: Mapping[str, str | None], *, max_tokens: int,
    provider_override: str | None = None, model_override: str | None = None,
) -> tuple[BaseChatModel, str, int]:
    """Load only the selected partner package and return model, provider, retry limit."""
    def setting(name: str) -> str:
        return (os.getenv(name) or settings.get(name) or "").strip()

    configured_provider = setting("LLM_PROVIDER").lower() or "groq"
    provider = provider_override or configured_provider
    if provider not in PROVIDERS:
        raise ModelConfigurationError("Set LLM_PROVIDER to groq, openai, gemini, anthropic, or ollama.")
    module, constructor, key_name, display_name = PROVIDERS[provider]
    key = setting(key_name) if key_name else None
    if key_name and not key:
        raise ModelConfigurationError(f"Set {key_name} in the local .env file to enable {display_name} answers.")

    # A request switching providers must not inherit a different provider's model.
    model_name = model_override or (setting("LLM_MODEL") if provider == configured_provider else "")
    if provider == "groq":
        model_name = model_name or setting("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    if not model_name:
        raise ModelConfigurationError(f"Set LLM_MODEL to a model available to {display_name}.")

    try:
        temperature = float(setting("LLM_TEMPERATURE") or "0.1")
        timeout = float(setting("LLM_TIMEOUT") or "30")
        max_retries = int(setting("LLM_MAX_RETRIES") or "1")
    except ValueError:
        raise ModelConfigurationError("Set numeric LLM_TEMPERATURE, LLM_TIMEOUT, and LLM_MAX_RETRIES values.") from None
    if not (0 <= temperature <= 1 and math.isfinite(timeout) and timeout > 0 and 0 <= max_retries <= 5):
        raise ModelConfigurationError("Use temperature 0–1, a positive finite timeout, and 0–5 retries.")

    try:
        chat_model = getattr(import_module(module), constructor)
    except ImportError:
        raise ModelConfigurationError(
            f"Install the optional {module.replace('_', '-')} package to use {display_name}."
        ) from None

    # Disable provider-side retries where configurable. LCEL calls share one retry
    # policy, so SDK retries and application retries do not multiply each other.
    options = {"model": model_name, "temperature": temperature}
    if provider == "ollama":
        options.update(
            base_url=setting("OLLAMA_BASE_URL") or "http://localhost:11434",
            client_kwargs={"timeout": timeout}, num_predict=max_tokens,
        )
    elif provider == "gemini":
        # Google counts total attempts here. One attempt disables SDK retries.
        options.update(api_key=key, vertexai=False, timeout=timeout, max_retries=1, max_output_tokens=max_tokens)
    else:
        options.update(api_key=key, timeout=timeout, max_retries=0, max_tokens=max_tokens)
    return chat_model(**options), provider, max_retries


def _status_code(error: Exception) -> int | None:
    response = getattr(error, "response", None)
    for value in (getattr(error, "status_code", None), getattr(error, "code", None),
                  getattr(response, "status_code", None)):
        if isinstance(value, int):
            return value
    return None


def _error_kind(error: Exception) -> str:
    status = _status_code(error)
    names = {cls.__name__ for cls in type(error).__mro__}
    # Some APIs use HTTP 400 for an invalid key, or HTTP 429 for exhausted quota.
    # Inspect the diagnostic only to classify it. The CLI never prints it.
    if status in (400, 429):
        detail = str(getattr(error, "body", None) or error).lower()
        if any(term in detail for term in ("api_key_invalid", "invalid_api_key", "api key not valid", "invalid api key")):
            return "auth"
        if "insufficient_quota" in detail:
            return "quota"
        if "model_not_found" in detail or "model_decommissioned" in detail:
            return "model"
    if status == 429 or names & {"RateLimitError", "ResourceExhausted", "TooManyRequests"}:
        return "rate"
    if status in (408, 504) or names & {"TimeoutError", "TimeoutException", "APITimeoutError", "DeadlineExceeded"}:
        return "timeout"
    if status in (401, 403) or names & {"AuthenticationError", "PermissionDenied", "Unauthenticated"}:
        return "auth"
    if status == 404 or names & {"NotFound", "NotFoundError"}:
        return "model"
    if names & {"APIConnectionError", "ConnectionError", "NetworkError", "ServiceUnavailable"}:
        return "network"
    if status is not None and status >= 500:
        return "server"
    if status is not None and 400 <= status < 500:
        return "request"
    return ""


def model_error_message(error: Exception, provider: str) -> str | None:
    _, _, key_name, name = PROVIDERS[provider]
    messages = {
        "rate": f"{name} rate limit reached. Wait before retrying.",
        "quota": f"{name} reported exhausted quota for the selected account or model.",
        "timeout": f"{name} timed out. Try again.",
        "auth": f"{name} denied access. Check {key_name or 'the local server configuration'} and model permissions.",
        "model": f"The selected model is unavailable on {name}. Check LLM_MODEL and model access.",
        "network": f"Could not connect to {name}. Check the network or local server and try again.",
        "server": f"{name} is temporarily unavailable. Try again later.",
        "request": f"{name} could not complete the request. Check the model and its capabilities.",
    }
    return messages.get(_error_kind(error))


def model_error_kind(error: Exception) -> str:
    """A sanitized classification shared with callers that need status codes."""
    return _error_kind(error)


def rejects_native_schema(error: Exception) -> bool:
    """Recognize schema-specific errors without falling back on auth or availability errors."""
    if _status_code(error) not in (400, 422) and not isinstance(error, ValueError):
        return False
    detail = str(getattr(error, "body", None) or error).lower()
    return any(term in detail for term in (
        "response_format", "response schema", "response_schema", "responseschema", "json_schema",
        "schema validation", "structured output", "json_validate_failed", "failed to validate json",
    ))


def invoke_model(chain: Runnable[dict, Result], inputs: dict, max_retries: int) -> Result:
    """Retry transient calls with a short, bounded exponential backoff."""
    for attempt in range(max_retries + 1):
        trace = MODEL_TRACE.get()
        entry = None
        if trace is not None:
            usage = UsageMetadataCallbackHandler()
            entry = {"retry": attempt, "delay_ms": 0, "error": None, "usage": {}}
            trace.append(entry)
            started = perf_counter()
        try:
            if entry is None:
                return chain.invoke(inputs)
            return chain.invoke(inputs, config={"callbacks": [usage]})
        except Exception as error:
            if entry is not None:
                entry["error"] = _error_kind(error) or "validation_or_other"
            if attempt == max_retries or _error_kind(error) not in {"rate", "timeout", "network", "server"}:
                raise
            delay = 0.5 * 2 ** attempt
            headers = getattr(getattr(error, "response", None), "headers", None) or {}
            try:
                retry_after = float(headers.get("retry-after", "0"))
            except (TypeError, ValueError):
                retry_after = 0
            # Surface the limit if the service asks us to wait longer than this CLI retry budget.
            if retry_after > 8:
                raise
            delay = max(delay, retry_after)
            pause_started = perf_counter()
            sleep(delay)
            if entry is not None:
                entry["delay_ms"] = (perf_counter() - pause_started) * 1000
        finally:
            if entry is not None:
                entry["call_ms"] = (perf_counter() - started) * 1000 - entry["delay_ms"]
                entry["usage"] = usage.usage_metadata
    raise AssertionError("Retry limit must be nonnegative.")
