# fake_ollama_server.py
import os
import json
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import requests
import uvicorn

logging.basicConfig(level=logging.INFO)
app = FastAPI()

OLLAMA_ADDRESS = os.getenv("OLLAMA_ADDRESS", "127.0.0.1")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))  # Ollama's default port
API_URL = os.getenv("API_URL", "https://api.deepseek.com/chat/completions")
API_KEY = os.getenv("API_KEY", "YOUR_API_TOKEN")  # https://platform.deepseek.com/api_keys

MODEL_CHAT = "deepseek-flash"       # DeepSeek-V4.1-Flash
MODEL_REASONER = "deepseek-v4-pro"  # DeepSeek-V4-Pro-0813

MODEL_ALIASES = {
    "deepseek-chat": MODEL_CHAT,
    "deepseek-coder": MODEL_CHAT,
    "deepseek-reasoner": MODEL_REASONER,
    "deepseek-v4-flash": MODEL_CHAT,
    "deepseek-v4-pro": MODEL_REASONER,
}


def resolve_model(name):
    """Map a client-supplied model name to a model DeepSeek accepts.

    Clients such as PyCharm AIR send names like "gpt-6.3-astra" that the
    DeepSeek API rejects. Unknown names fall back to MODEL_CHAT.
    """
    if name in MODEL_ALIASES:
        return MODEL_ALIASES[name]
    if name in (MODEL_CHAT, MODEL_REASONER):
        return name
    logging.warning(f"Unknown model {name!r}; using {MODEL_CHAT!r} instead")
    return MODEL_CHAT

MODEL_METADATA = {
    "modified_at": "2026-12-01T10:00:00Z",
    "size": 12000000000,
    "digest": "abcde12345fghij67890klmno1234567890abcdef",
    "details": {
        "parent_model": "deepseek-v4",
        "format": "gguf",
        "family": "deepseek",
        "families": ["deepseek"],
    },
}

SERVER_VERSION = "1.0.0"
JSON_MEDIA_TYPE = "application/json"
DONE_MARKER = b"data: [DONE]"
DATA_PREFIX = b"data: "


@app.get("/")
async def root():
    return JSONResponse(content={"message": "Ollama is running"})


@app.get("/api/version")
async def get_version():
    # Same shape as Ollama's /api/version, so Ollama clients can read it.
    return JSONResponse(content={"version": SERVER_VERSION})


def parse_response_line(line):
    try:
        if line == DONE_MARKER:
            return None
        if line.startswith(DATA_PREFIX):
            response_data = json.loads(line[len(DATA_PREFIX):])
            if not isinstance(response_data, dict) or "choices" not in response_data:
                return None
            choices = response_data["choices"]
            if len(choices) == 0:
                return None
            choice = choices[0]
            model = response_data["model"]
            # Reasoning chunks carry content=null; Ollama clients expect a string.
            content = choice["delta"].get("content") or ""
            done = choice["finish_reason"] == "stop"
            output = {
                "model": model,
                "message": {"role": "assistant", "content": content, "images": None},
                "done": done,
            }
            if done:
                usage = response_data.get("usage", {})
                output.update({
                    "eval_count": usage.get("total_tokens", 0),
                    "prompt_eval_count": usage.get("prompt_tokens", 0),
                })
            return output
    except (json.JSONDecodeError, KeyError) as e:
        logging.error(f"Failed to decode JSON or extract data: {e}, line: {line}")
    return None


def generate_streaming_response(request_payload, headers):
    with requests.post(API_URL, headers=headers, json=request_payload, stream=True) as response:
        for line in response.iter_lines():
            parsed_response = parse_response_line(line)
            if parsed_response:
                yield json.dumps(parsed_response) + "\n"


def handle_streaming_response(request_payload, headers):
    return StreamingResponse(
        generate_streaming_response(request_payload, headers),
        media_type=JSON_MEDIA_TYPE,
    )


def handle_non_streaming_response(request_payload, headers):
    try:
        response = requests.post(API_URL, headers=headers, json=request_payload)
        response.raise_for_status()
        response_data = response.json()
        message = response_data["choices"][0]["message"]
        model = response_data["model"]
        return JSONResponse(content={"model": model, "message": message, "done": True})
    except requests.exceptions.HTTPError as http_err:
        return JSONResponse(content={"error": f"HTTP error occurred: {http_err}"}, status_code=500)
    except Exception as err:
        return JSONResponse(content={"error": f"An error occurred: {err}"}, status_code=500)


@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    model = data.get("model")
    messages = data.get("messages")
    stream = data.get("stream", False)

    if not messages:
        return JSONResponse(content={"error": "messages are required"}, status_code=400)

    resolved_model = resolve_model(model)

    request_payload = {
        "model": resolved_model,
        "messages": messages,
        "stream": stream,
    }

    logging.debug(json.dumps(request_payload, indent=2))
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": JSON_MEDIA_TYPE,
    }

    if stream:
        return handle_streaming_response(request_payload, headers)
    return handle_non_streaming_response(request_payload, headers)


def create_model_dict(name):
    return {"name": name, "model": name, **MODEL_METADATA}


@app.get("/api/tags")
async def get_tags():
    return {
        "models": [
            create_model_dict(MODEL_CHAT),
            create_model_dict(MODEL_REASONER),
        ]
    }


# OpenAI-compatible endpoints, for clients that expect an OpenAI API at /v1.

@app.get("/v1/models")
async def openai_models():
    return {
        "object": "list",
        "data": [
            {"id": MODEL_CHAT, "object": "model", "owned_by": "deepseek"},
            {"id": MODEL_REASONER, "object": "model", "owned_by": "deepseek"},
        ],
    }


def openai_auth_headers():
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": JSON_MEDIA_TYPE,
    }


def stream_openai_lines(request_payload):
    # Forward the upstream SSE lines unchanged; the blank separator lines
    # come through as "" and keep the event boundaries intact.
    with requests.post(API_URL, headers=openai_auth_headers(), json=request_payload, stream=True) as response:
        for line in response.iter_lines(decode_unicode=True):
            yield f"{line}\n"


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    data = await request.json()
    messages = data.get("messages")
    if not messages:
        return JSONResponse(content={"error": {"message": "messages are required"}}, status_code=400)

    request_payload = {**data, "model": resolve_model(data.get("model"))}
    logging.debug(json.dumps(request_payload, indent=2))

    if data.get("stream"):
        return StreamingResponse(stream_openai_lines(request_payload), media_type="text/event-stream")

    try:
        response = requests.post(API_URL, headers=openai_auth_headers(), json=request_payload)
    except requests.exceptions.RequestException as err:
        return JSONResponse(content={"error": {"message": f"upstream request failed: {err}"}}, status_code=502)
    try:
        body = response.json()
    except ValueError:
        body = {"error": {"message": response.text}}
    return JSONResponse(content=body, status_code=response.status_code)


def run_server():
    uvicorn.run(
        "fake_ollama_server:app",
        host=OLLAMA_ADDRESS,
        port=OLLAMA_PORT,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    run_server()