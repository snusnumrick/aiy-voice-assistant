import asyncio
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from src.ai_models import (
    AIModel,
    ClaudeAIModel,
    GeminiAIModel,
    MessageModel,
    OpenAIModel,
    OpenRouterModel,
    TruncatedResponseError,
    PerplexityModel,
    normalize_messages,
)
from src.config import Config


class TestAIModels(unittest.TestCase):
    def setUp(self):
        self.config = Config()

    def test_normalize_messages(self):
        messages = [
            {"role": "user", "content": "Hello"},
            MessageModel(role="assistant", content="Hi there!"),
        ]
        normalized = normalize_messages(messages)
        self.assertTrue(all(isinstance(msg, dict) for msg in normalized))
        self.assertEqual(normalized, [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ])

    def test_ai_model_abstract_methods(self):
        class ConcreteAIModel(AIModel):
            def get_response(self, messages):
                return "Concrete response"

            async def get_response_async(self, messages):
                yield "Async concrete response"

        model = ConcreteAIModel()
        self.assertEqual(model.get_response([]), "Concrete response")

        async def test_async():
            async for response in model.get_response_async([]):
                self.assertEqual(response, "Async concrete response")

        asyncio.run(test_async())

    @patch("requests.post")
    def test_gemini_model_sends_configured_thinking_level(self, mock_post):
        mock_post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Gemini response"}]}}]
        }

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-gemini-key"}, clear=False):
            model = GeminiAIModel(
                self.config,
                model_id="gemini-3.1-pro-preview",
                max_tokens=8192,
                thinking_level="low",
                request_timeout_sec=120,
            )
            response = model.get_response(
                [
                    {"role": "system", "content": "Write only lyrics."},
                    {"role": "user", "content": "Write a song."},
                ]
            )

        self.assertEqual(response, "Gemini response")
        request = mock_post.call_args.kwargs
        self.assertEqual(request["timeout"], 120)
        self.assertEqual(
            request["json"]["generationConfig"]["thinkingConfig"],
            {"thinkingLevel": "low"},
        )
        self.assertEqual(
            request["json"]["systemInstruction"],
            {"parts": [{"text": "Write only lyrics."}]},
        )

    def test_gemini_rejects_token_limited_text(self):
        result = {
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"text": "Он жд"}]},
            }],
            "usageMetadata": {"thoughtsTokenCount": 8000, "candidatesTokenCount": 192},
        }
        with self.assertRaisesRegex(RuntimeError, "truncated.*MAX_TOKENS"):
            GeminiAIModel._rest_response_text(result)

    def test_gemini_accepts_completed_text(self):
        result = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "Он ждёт."}]},
            }],
        }
        self.assertEqual(GeminiAIModel._rest_response_text(result), "Он ждёт.")

    @patch("openai.OpenAI")
    def test_lyrics_logs_actual_usage_and_estimated_cost(self, sdk):
        config = Config(openai_response_cost_rates={"gpt-6.3-astra": {
            "input": 8.0, "cached_input": 0.4, "output": 40.0}})
        model = OpenAIModel(config, model_id="gpt-6.3-astra", api="responses",
                            max_tokens=16384, usage_label="Lyrics")
        sdk.return_value.responses.create.return_value = SimpleNamespace(
            status="completed", output=[SimpleNamespace(type="message", content=[
                SimpleNamespace(type="output_text", text="Song")])],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=2000,
                input_tokens_details=SimpleNamespace(cached_tokens=500),
                output_tokens_details=SimpleNamespace(reasoning_tokens=1500)))
        with self.assertLogs(level="INFO") as logged:
            self.assertEqual(model.get_response([{"role": "user", "content": "Write"}], "high"), "Song")
        line = " ".join(logged.output)
        self.assertIn("elapsed_sec=", line)
        self.assertIn("reasoning_tokens=1500", line)
        self.assertIn("estimated_cost_usd=$0.084200", line)

    @patch("openai.OpenAI")
    def test_astra_responses_reasoning_item_and_token_budget(self, sdk):
        model = OpenAIModel(self.config, model_id="gpt-6.3-astra", max_tokens=32768, api="responses")
        sdk.return_value.responses.create.return_value = SimpleNamespace(
            status="completed", output=[
                SimpleNamespace(type="reasoning"),
                SimpleNamespace(type="message", content=[
                    SimpleNamespace(type="output_text", text="Song")
                ]),
            ],
        )
        self.assertEqual(model.get_response([{"role": "user", "content": "Write"}], "high"), "Song")
        kwargs = sdk.return_value.responses.create.call_args.kwargs
        self.assertEqual(kwargs["reasoning"], {"effort": "high"})
        self.assertEqual(kwargs["max_output_tokens"], 32768)
        self.assertEqual(kwargs["model"], "gpt-6.3-astra")
        sdk.return_value.responses.create.return_value = SimpleNamespace(
            status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens")
        )
        with self.assertRaises(TruncatedResponseError):
            model.get_response([{"role": "user", "content": "Write"}], "high")

    @patch('openai.OpenAI')
    @patch('openai.AsyncOpenAI')
    def test_openai_model(self, MockAsyncOpenAI, MockOpenAI):
        # Mock synchronous Responses API
        mock_openai = MockOpenAI.return_value
        class SyncResp:
            text = "OpenAI response"
        mock_openai.responses.create.return_value = SyncResp()

        # Mock asynchronous Responses API
        mock_async_openai = MockAsyncOpenAI.return_value
        class AsyncResp:
            def __init__(self, text):
                self.text = text
        async def mock_acreate(*args, **kwargs):
            return AsyncResp("Async OpenAI response")
        mock_async_openai.responses.create = mock_acreate

        model = OpenAIModel(self.config)

        # Test synchronous response
        response = model.get_response([{"role": "user", "content": "Hello"}])
        self.assertEqual(response, "OpenAI response")

        # Test asynchronous response
        async def test_async():
            async_response = ""
            async for chunk in model.get_response_async([{"role": "user", "content": "Hello"}]):
                async_response += chunk
            self.assertEqual(async_response, "Async OpenAI response")

        asyncio.run(test_async())

    @patch('requests.post')
    @patch('aiohttp.ClientSession.post')
    def test_claude_ai_model(self, mock_aiohttp_post, mock_requests_post):
        mock_requests_post.return_value.content.decode.return_value = '{"content": [{"type": "text", "text": "Claude response"}]}'
        mock_aiohttp_post.return_value.__aenter__.return_value.text.return_value = '{"content": [{"type": "text", "text": "Async Claude response"}]}'

        model = ClaudeAIModel(self.config)
        response = model.get_response([{"role": "user", "content": "Hello"}])
        self.assertEqual(response, "Claude response")
        payload = mock_requests_post.call_args.kwargs["json"]
        self.assertEqual(payload["thinking"], {"type": "adaptive"})
        self.assertEqual(payload["output_config"], {"effort": "medium"})

        async def test_async():
            async_response = ""
            async for chunk in model.get_response_async([{"role": "user", "content": "Hello"}]):
                async_response += chunk
            self.assertEqual(async_response, "Async Claude response")

        asyncio.run(test_async())

    def test_shipped_claude_model(self):
        import json
        from pathlib import Path
        defaults = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
        self.assertEqual(defaults["claude_model"], "claude-sonnet-5-6")

    def test_claude_default_and_explicit_model_override(self):
        self.assertEqual(ClaudeAIModel({}).model, "claude-sonnet-5-6")
        self.assertEqual(ClaudeAIModel({"claude_model": "claude-sonnet-5-5"}).model, "claude-sonnet-5-5")
        self.assertEqual(ClaudeAIModel({}, model_id="claude-sonnet-5-5").model, "claude-sonnet-5-5")

    @patch('requests.post')
    def test_claude_ai_model_uses_configured_reasoning_effort(self, mock_requests_post):
        mock_requests_post.return_value.content.decode.return_value = (
            '{"content": [{"type": "text", "text": "Claude response"}]}'
        )
        config = Config(claude_reasoning_effort="low")

        model = ClaudeAIModel(config)
        response = model.get_response([{"role": "user", "content": "Hello"}])

        self.assertEqual(response, "Claude response")
        payload = mock_requests_post.call_args.kwargs["json"]
        self.assertEqual(payload["thinking"], {"type": "adaptive"})
        self.assertEqual(payload["output_config"], {"effort": "low"})

    @patch('requests.post')
    def test_claude_ai_model_constructor_reasoning_effort_overrides_config(self, mock_requests_post):
        mock_requests_post.return_value.content.decode.return_value = (
            '{"content": [{"type": "text", "text": "Claude response"}]}'
        )
        config = Config(claude_reasoning_effort="low")

        model = ClaudeAIModel(config, reasoning_effort="high")
        response = model.get_response([{"role": "user", "content": "Hello"}])

        self.assertEqual(response, "Claude response")
        payload = mock_requests_post.call_args.kwargs["json"]
        self.assertEqual(payload["output_config"], {"effort": "high"})

    @patch('requests.post')
    def test_claude_ai_model_per_call_reasoning_effort_overrides_constructor(
        self,
        mock_requests_post,
    ):
        mock_requests_post.return_value.content.decode.return_value = (
            '{"content": [{"type": "text", "text": "Claude response"}]}'
        )

        model = ClaudeAIModel(self.config, reasoning_effort="comprehensive")
        response = model.get_response(
            [{"role": "user", "content": "Hello"}],
            reasoning_effort="quick",
        )

        self.assertEqual(response, "Claude response")
        payload = mock_requests_post.call_args.kwargs["json"]
        self.assertEqual(payload["output_config"], {"effort": "low"})

    @patch('requests.post')
    def test_claude_ai_model_can_disable_thinking(self, mock_requests_post):
        mock_requests_post.return_value.content.decode.return_value = (
            '{"content": [{"type": "text", "text": "Claude response"}]}'
        )

        model = ClaudeAIModel(self.config, reasoning_effort="disabled")
        response = model.get_response([{"role": "user", "content": "Hello"}])

        self.assertEqual(response, "Claude response")
        payload = mock_requests_post.call_args.kwargs["json"]
        self.assertNotIn("thinking", payload)
        self.assertNotIn("output_config", payload)

    def test_open_router_model(self):
        with patch('src.ai_models.OpenAIModel.__init__') as mock_init:
            OpenRouterModel(self.config)
            mock_init.assert_called_once()
            _, kwargs = mock_init.call_args
            self.assertEqual(kwargs['base_url'], 'https://openrouter.ai/api/v1')
            self.assertEqual(kwargs['model_id'], self.config.get('openrouter_model'))

    def test_perplexity_model(self):
        with patch('src.ai_models.OpenAIModel.__init__') as mock_init:
            PerplexityModel(self.config)
            mock_init.assert_called_once()
            _, kwargs = mock_init.call_args
            self.assertEqual(kwargs['base_url'], 'https://api.perplexity.ai')
            self.assertEqual(kwargs['model_id'], 'sonar')


if __name__ == '__main__':
    unittest.main()
