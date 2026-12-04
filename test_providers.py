import json
import unittest
from unittest.mock import patch

import httpx

from providers import chat


class OtariStreamTest(unittest.TestCase):
    def test_records_route_usage_and_reasoning(self):
        events = [
            {"choices": [{"delta": {"provider_specific_fields": {"reasoning_content": "think"}}}]},
            {"choices": [{"delta": {"content": "A"}, "finish_reason": "stop"}]},
            {"usage": {"completion_tokens": 2}},
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)

        def respond(request):
            self.assertEqual(request.url.host, "eu.api.otari.ai")
            self.assertEqual(request.headers["Otari-Conversation-Id"], "doc-1")
            self.assertNotIn("x-opencode-session", request.headers)
            body = json.loads(request.content)
            self.assertEqual(body["model"], "deepseek/deepseek-v4.1-flash-1017")
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertNotIn("thinking", body)
            return httpx.Response(200, headers={
                "Otari-Provider": "deepinfra",
                "Otari-Model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            }, text=stream + "data: [DONE]\n\n")

        with patch.dict("os.environ", {"OTARI_API_KEY": "test-key"}):
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                result = chat(client, "otari", [], session="doc-1")

        self.assertIsNone(result["error"])
        self.assertEqual(result["upstream"], "deepinfra")
        self.assertEqual(result["upstream_model"], "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(result["reasoning"], "think")
        self.assertEqual(result["content"], "A")
        self.assertEqual(result["usage"], {"completion_tokens": 2})

    def test_partial_response_is_not_a_completed_request(self):
        def respond(request):
            self.assertEqual(json.loads(request.content)["reasoning_effort"], "none")
            self.assertNotIn("Otari-Conversation-Id", request.headers)
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"A"}}]}\n\n')

        with patch.dict("os.environ", {"OTARI_API_KEY": "test-key"}):
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                result = chat(client, "otari", [], thinking=False)

        self.assertEqual(result["error"], "Incomplete Otari stream (missing finish reason or usage)")
