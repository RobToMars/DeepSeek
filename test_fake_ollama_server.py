"""
Unit and integration tests for the Fake Ollama Server.

Uses FastAPI's TestClient for direct testing of the application
without needing to spawn a separate process.
"""
import unittest
import json
import os
import sys
from unittest.mock import patch, MagicMock

# Set environment variable for testing BEFORE importing the server module
os.environ["API_KEY"] = "test_api_key_for_unit_tests"
os.environ["API_URL"] = "https://api.deepseek.com/chat/completions"

from fastapi.testclient import TestClient
import fake_ollama_server

# Model names (matching current server)
MODEL_CHAT = "deepseek-flash"
MODEL_REASONER = "deepseek-v4-pro"
LEGACY_CHAT = "deepseek-chat"
LEGACY_REASONER = "deepseek-reasoner"


def make_mock_response(content, status_code=200):
    mock = MagicMock()
    mock.status_code = status_code
    mock.json.return_value = content
    mock.raise_for_status = MagicMock() if status_code < 400 else MagicMock(side_effect=Exception("error"))
    return mock


def make_openai_chat_response(model, content, prompt_tokens=10, completion_tokens=20):
    return {
        "id": "mock-id",
        "object": "chat.completion",
        "created": 1234567890,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def make_openai_stream_lines(model, chunks_data):
    """Build OpenAI SSE-style lines for streaming."""
    lines = []
    for i, content in enumerate(chunks_data):
        done = i == len(chunks_data) - 1
        chunk = {
            "model": model,
            "choices": [
                {
                    "delta": {"content": content},
                    "finish_reason": "stop" if done else None,
                }
            ],
        }
        if done:
            chunk["usage"] = {"prompt_tokens": 10, "total_tokens": 30}
        lines.append(f"data: {json.dumps(chunk)}".encode("utf-8"))
    lines.append(b"data: [DONE]")
    return lines


class TestFakeOllamaServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(fake_ollama_server.app)

    def test_root_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"message": "Ollama is running"})

    def test_tags_endpoint(self):
        response = self.client.get("/api/tags")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("models", data)
        model_names = [m["name"] for m in data["models"]]
        self.assertIn(MODEL_CHAT, model_names)
        self.assertIn(MODEL_REASONER, model_names)
        # Check metadata
        for m in data["models"]:
            self.assertIn("details", m)
            self.assertIn("family", m["details"])
            self.assertEqual(m["details"]["family"], "deepseek")

    @patch("fake_ollama_server.requests.post")
    def test_chat_basic(self, mock_post):
        mock_post.return_value = make_mock_response(
            make_openai_chat_response(MODEL_CHAT, "Hello there!")
        )
        payload = {
            "model": MODEL_CHAT,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["model"], MODEL_CHAT)
        self.assertTrue(data["done"])
        self.assertEqual(data["message"]["content"], "Hello there!")
        self.assertEqual(data["message"]["role"], "assistant")

    @patch("fake_ollama_server.requests.post")
    def test_chat_legacy_model_alias(self, mock_post):
        """Verify legacy model names are mapped to current models."""
        mock_post.return_value = make_mock_response(
            make_openai_chat_response(MODEL_CHAT, "Mapped response")
        )
        payload = {
            "model": LEGACY_CHAT,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        # Verify the API was called with the resolved model
        call_args = mock_post.call_args
        sent_payload = call_args.kwargs["json"]
        self.assertEqual(sent_payload["model"], MODEL_CHAT)

    @patch("fake_ollama_server.requests.post")
    def test_reasoner_basic(self, mock_post):
        mock_post.return_value = make_mock_response(
            make_openai_chat_response(MODEL_REASONER, "The answer is 4.")
        )
        payload = {
            "model": MODEL_REASONER,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "stream": False,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["model"], MODEL_REASONER)
        self.assertTrue(data["done"])
        self.assertEqual(data["message"]["content"], "The answer is 4.")

    def test_missing_messages(self):
        payload = {"model": MODEL_CHAT, "stream": False}
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("error", data)
        self.assertIn("messages", data["error"].lower())

    @patch("fake_ollama_server.requests.post")
    def test_streaming_chat(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.iter_lines.return_value = make_openai_stream_lines(
            MODEL_CHAT, ["Hello", " world", "!"]
        )
        # The server uses `with requests.post(...) as response:`, so the
        # stubbed response must be what __enter__ returns.
        mock_post.return_value.__enter__.return_value = mock_response

        payload = {
            "model": MODEL_CHAT,
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": True,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        # Parse streamed lines
        lines = [line for line in response.iter_lines() if line]
        self.assertGreater(len(lines), 0)
        parsed = [json.loads(line) for line in lines]
        # All chunks should have model, message, done
        for chunk in parsed:
            self.assertIn("model", chunk)
            self.assertIn("message", chunk)
            self.assertIn("done", chunk)
        # Last chunk should be done with usage
        last = parsed[-1]
        self.assertTrue(last["done"])
        self.assertIn("eval_count", last)
        self.assertIn("prompt_eval_count", last)
        # Content should be accumulated
        full_content = "".join(c["message"]["content"] for c in parsed)
        self.assertEqual(full_content, "Hello world!")

    @patch("fake_ollama_server.requests.post")
    def test_streaming_reasoner(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.iter_lines.return_value = make_openai_stream_lines(
            MODEL_REASONER, ["Quantum", " computing", " uses qubits."]
        )
        # The server uses `with requests.post(...) as response:`, so the
        # stubbed response must be what __enter__ returns.
        mock_post.return_value.__enter__.return_value = mock_response

        payload = {
            "model": MODEL_REASONER,
            "messages": [{"role": "user", "content": "Explain"}],
            "stream": True,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        lines = [line for line in response.iter_lines() if line]
        parsed = [json.loads(line) for line in lines]
        self.assertGreater(len(parsed), 0)
        last = parsed[-1]
        self.assertTrue(last["done"])
        self.assertIn("eval_count", last)
        self.assertIn("prompt_eval_count", last)

    @patch("fake_ollama_server.requests.post")
    def test_streaming_null_content_becomes_empty_string(self, mock_post):
        """Reasoning chunks have content=null; they must be sent as ''."""
        lines = [
            b'data: {"model": "deepseek-v4-pro", "choices": [{"delta": {"content": null}, "finish_reason": null}]}',
            b'data: {"model": "deepseek-v4-pro", "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "total_tokens": 2}}',
            b"data: [DONE]",
        ]
        mock_response = MagicMock()
        mock_response.iter_lines.return_value = lines
        mock_post.return_value.__enter__.return_value = mock_response

        payload = {
            "model": MODEL_REASONER,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        }
        response = self.client.post("/api/chat", json=payload)
        parsed = [json.loads(line) for line in response.iter_lines() if line]
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["message"]["content"], "")
        self.assertEqual(parsed[1]["message"]["content"], "ok")
        self.assertTrue(parsed[1]["done"])

    @patch("fake_ollama_server.requests.post")
    def test_http_error_from_api(self, mock_post):
        """Test handling of HTTP errors from the DeepSeek API."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = Exception("API error")
        mock_post.return_value = mock_response

        payload = {
            "model": MODEL_CHAT,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 500)
        data = response.json()
        self.assertIn("error", data)


class TestVersionEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(fake_ollama_server.app)

    def test_api_version_returns_version(self):
        response = self.client.get("/api/version")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"version": fake_ollama_server.SERVER_VERSION})

    def test_api_version_is_semver(self):
        parts = fake_ollama_server.SERVER_VERSION.split(".")
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(p.isdigit() for p in parts))


class TestOpenAICompatibleAndModelFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(fake_ollama_server.app)

    def test_v1_models_lists_supported_models(self):
        response = self.client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        ids = [m["id"] for m in response.json()["data"]]
        self.assertEqual(ids, [MODEL_CHAT, MODEL_REASONER])

    @patch("fake_ollama_server.requests.post")
    def test_unknown_model_falls_back_to_chat_model(self, mock_post):
        mock_post.return_value = make_mock_response(
            make_openai_chat_response(MODEL_CHAT, "fallback")
        )
        payload = {
            "model": "gpt-6.3-astra",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        }
        response = self.client.post("/api/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], MODEL_CHAT)

    @patch("fake_ollama_server.requests.post")
    def test_openai_chat_completions_non_streaming(self, mock_post):
        upstream = make_openai_chat_response(MODEL_REASONER, "hello")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = upstream
        mock_post.return_value = mock_response

        payload = {
            "model": "gpt-6.3-astra",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), upstream)
        sent = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent["model"], MODEL_CHAT)
        self.assertEqual(sent["messages"], payload["messages"])

    @patch("fake_ollama_server.requests.post")
    def test_openai_chat_completions_passes_upstream_error_status(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {"error": {"message": "bad model"}}
        mock_post.return_value = mock_response

        payload = {"model": MODEL_CHAT, "messages": [{"role": "user", "content": "Hi"}]}
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": {"message": "bad model"}})

    @patch("fake_ollama_server.requests.post")
    def test_openai_chat_completions_streaming_passes_sse_through(self, mock_post):
        lines = [
            'data: {"model": "deepseek-v4-pro", "choices": [{"delta": {"content": "Hi"}, "finish_reason": null}]}',
            "",
            "data: [DONE]",
            "",
        ]
        mock_response = MagicMock()
        mock_response.iter_lines.return_value = lines
        mock_post.return_value.__enter__.return_value = mock_response

        payload = {
            "model": "gpt-6.3-astra",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        }
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.text,
            'data: {"model": "deepseek-v4-pro", "choices": [{"delta": {"content": "Hi"}, "finish_reason": null}]}\n'
            "\ndata: [DONE]\n\n",
        )
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], MODEL_CHAT)

    def test_openai_chat_completions_requires_messages(self):
        response = self.client.post("/v1/chat/completions", json={"model": MODEL_CHAT})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)