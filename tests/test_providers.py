import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from research_assistant.rag.papers import SUMMARY_QUERIES, paper_report
from research_assistant.rag.pipeline import answer_question
from research_assistant.rag.providers import (
    ModelConfigurationError, initialize_model, invoke_model, model_error_message,
)


class ProviderFailure(Exception):
    def __init__(self, code, message="private provider diagnostic", headers=None):
        super().__init__(message)
        self.status_code = code
        self.response = SimpleNamespace(headers=headers or {})


def fixture():
    return Document(
        id="loam-1", page_content="The loam study reported mean absolute error.",
        metadata={"document_id": "loam", "chunk_id": "loam-1", "filename": "loam.pdf", "page_number": 1},
    )


class ProviderTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict("os.environ", clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    @patch("research_assistant.rag.providers.import_module")
    def test_legacy_groq_defaults_and_explicit_settings(self, load):
        constructor = load.return_value.ChatGroq
        settings = {"GROQ_API_KEY": "fake-groq", "GROQ_MODEL": "legacy"}
        self.assertEqual(initialize_model(settings, max_tokens=100)[1:], ("groq", 1))
        constructor.assert_called_once_with(
            model="legacy", api_key="fake-groq", temperature=0.1, timeout=30, max_retries=0, max_tokens=100,
        )
        with patch.dict("os.environ", {
            "LLM_MODEL": "override", "LLM_TEMPERATURE": "0.2", "LLM_TIMEOUT": "12.5", "LLM_MAX_RETRIES": "3",
        }):
            self.assertEqual(initialize_model(settings, max_tokens=50)[2], 3)
        constructor.assert_called_with(
            model="override", api_key="fake-groq", temperature=0.2, timeout=12.5, max_retries=0, max_tokens=50,
        )

    @patch("research_assistant.rag.providers.import_module")
    def test_optional_adapters_use_only_selected_credentials_and_run_same_qa(self, load):
        for provider, module, constructor_name, credential in [
            ("openai", "langchain_openai", "ChatOpenAI", "OPENAI_API_KEY"),
            ("anthropic", "langchain_anthropic", "ChatAnthropic", "ANTHROPIC_API_KEY"),
            ("gemini", "langchain_google_genai", "ChatGoogleGenerativeAI", "GOOGLE_API_KEY"),
            ("ollama", "langchain_ollama", "ChatOllama", None),
        ]:
            with self.subTest(provider=provider):
                constructor = Mock(return_value=RunnableLambda(lambda _: AIMessage(
                    content="The study used mean absolute error [S1].",
                )))
                load.return_value = SimpleNamespace(**{constructor_name: constructor})
                settings = {"LLM_PROVIDER": provider, "LLM_MODEL": "explicit-model"}
                if credential:
                    settings[credential] = "fake-selected-key"
                model, active, _ = initialize_model(settings, max_tokens=90)
                self.assertEqual(active, provider)
                load.assert_called_with(module)
                options = constructor.call_args.kwargs
                if provider == "gemini":
                    self.assertEqual(options["max_retries"], 1)
                    self.assertFalse(options["vertexai"])
                if credential:
                    self.assertEqual(options["api_key"], "fake-selected-key")
                else:
                    self.assertNotIn("api_key", options)
                    self.assertEqual(options["client_kwargs"], {"timeout": 30})
                result = answer_question("What metric was used?", RunnableLambda(lambda _: [fixture()]), model)
                self.assertEqual(result.citations, ("S1",))

    @patch("research_assistant.rag.providers.import_module")
    def test_invalid_provider_and_missing_credentials_stop_before_import(self, load):
        with self.assertRaisesRegex(ModelConfigurationError, "LLM_PROVIDER"):
            initialize_model({"LLM_PROVIDER": "bad-provider"}, max_tokens=80)
        for provider, key in (("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"),
                              ("gemini", "GOOGLE_API_KEY"), ("groq", "GROQ_API_KEY")):
            with self.subTest(provider=provider), self.assertRaisesRegex(ModelConfigurationError, key):
                initialize_model({"LLM_PROVIDER": provider}, max_tokens=80)
        load.assert_not_called()

    @patch("research_assistant.rag.providers.import_module", side_effect=ImportError)
    def test_missing_optional_package_and_bad_settings_have_safe_messages(self, load):
        settings = {"LLM_PROVIDER": "ollama", "LLM_MODEL": "existing-local-model"}
        with self.assertRaisesRegex(ModelConfigurationError, "langchain-ollama"):
            initialize_model(settings, max_tokens=80)
        with self.assertRaisesRegex(ModelConfigurationError, "positive finite timeout"):
            initialize_model({**settings, "LLM_TIMEOUT": "inf"}, max_tokens=80)

    @patch("research_assistant.rag.providers.sleep")
    def test_transient_errors_retry_with_bounded_exponential_backoff(self, sleep):
        step = Mock(side_effect=[ProviderFailure(429), ProviderFailure(503), "ready"])
        self.assertEqual(invoke_model(RunnableLambda(step), {}, 2), "ready")
        self.assertEqual(step.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(0.5), call(1.0)])
        step.reset_mock(side_effect=True)
        step.side_effect = ProviderFailure(429)
        with self.assertRaises(ProviderFailure):
            invoke_model(RunnableLambda(step), {}, 1)
        self.assertEqual(step.call_count, 2)

    @patch("research_assistant.rag.providers.sleep")
    def test_retry_after_is_respected_and_permanent_errors_are_never_retried(self, sleep):
        step = Mock(side_effect=[ProviderFailure(429, headers={"retry-after": "3"}), "ready"])
        self.assertEqual(invoke_model(RunnableLambda(step), {}, 1), "ready")
        sleep.assert_called_once_with(3.0)
        sleep.reset_mock()
        for error in (
            ProviderFailure(401), ProviderFailure(404), ProviderFailure(400, "API_KEY_INVALID"),
            ProviderFailure(429, "insufficient_quota"), ProviderFailure(429, headers={"retry-after": "120"}),
        ):
            with self.subTest(status=error.status_code):
                step = Mock(side_effect=error)
                with self.assertRaises(ProviderFailure):
                    invoke_model(RunnableLambda(step), {}, 3)
                step.assert_called_once()
        sleep.assert_not_called()
        self.assertIn("GOOGLE_API_KEY", model_error_message(ProviderFailure(400, "API_KEY_INVALID"), "gemini"))
        self.assertNotIn("private", model_error_message(ProviderFailure(401), "openai"))

    def test_schema_only_rejection_uses_json_fallback_on_same_model(self):
        response = dict.fromkeys(SUMMARY_QUERIES)
        response["evaluation_metrics"] = "Mean absolute error [S1]"
        plain = Mock(return_value=AIMessage(content=json.dumps(response)))

        class SchemaLimitedModel(RunnableLambda):
            code = 400

            def with_structured_output(self, schema, method):
                def reject(_):
                    raise ProviderFailure(self.code, "JSON schema response_format is unsupported")
                return RunnableLambda(reject)

        model = SchemaLimitedModel(plain)
        self.assertEqual(paper_report(["loam"], lambda *_: [fixture()], model)["summary"], response)
        plain.assert_called_once()
        for status in (401, 429, 503):
            with self.subTest(status=status):
                model.code = status
                with self.assertRaises(ProviderFailure):
                    paper_report(["loam"], lambda *_: [fixture()], model)
        plain.assert_called_once()

    @unittest.skipUnless(find_spec("langchain_google_genai"), "Gemini adapter is optional")
    def test_real_gemini_adapter_parses_native_schema_with_mocked_sdk(self):
        from google.genai import types

        model, _, _ = initialize_model({
            "LLM_PROVIDER": "gemini", "LLM_MODEL": "gemini-3.5-flash-lite", "GOOGLE_API_KEY": "fake-key",
        }, max_tokens=2400)
        expected = dict.fromkeys(SUMMARY_QUERIES)
        expected["evaluation_metrics"] = "Mean absolute error [S1]"
        response = types.GenerateContentResponse(candidates=[
            types.Candidate(content=types.Content(role="model", parts=[types.Part(text=json.dumps(expected))])),
        ])
        with patch.object(type(model.client.models), "generate_content", return_value=response) as generate:
            result = paper_report(["loam"], lambda *_: [fixture()], model)
        self.assertEqual(result["summary"], expected)
        generate.assert_called_once()
        self.assertIsNotNone(generate.call_args.kwargs["config"])

    def test_real_groq_adapter_parses_native_schema_with_mocked_sdk(self):
        model, _, _ = initialize_model({"GROQ_API_KEY": "fake-key"}, max_tokens=2400)
        expected = dict.fromkeys(SUMMARY_QUERIES)
        expected["evaluation_metrics"] = "Mean absolute error [S1]"
        response = {"choices": [{"message": {"role": "assistant", "content": json.dumps(expected)},
                                 "finish_reason": "stop"}], "model": "openai/gpt-oss-20b"}
        with patch.object(model.client, "create", return_value=response) as create:
            result = paper_report(["loam"], lambda *_: [fixture()], model)
        self.assertEqual(result["summary"], expected)
        self.assertEqual(create.call_args.kwargs["response_format"]["type"], "json_schema")
