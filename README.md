# DeepSeek Integration for the AI Assistant in PyCharm

This guide describes how to integrate the current **DeepSeek** models
(**V4.1 Flash** and **V4 Pro**) into the **AI Assistant of PyCharm**. Two
approaches are covered:

1. **Direct OpenAI-compatible integration** (recommended for PyCharm 2025.1+)
2. **Fake Ollama server** (fallback for older PyCharm versions or if you
   prefer the Ollama integration)

The DeepSeek API is fully **OpenAI-compatible**, so PyCharm can talk to the
models directly without any translation server.

## Prerequisites

- **DeepSeek API Key**: available at [platform.deepseek.com](https://platform.deepseek.com/)
- **PyCharm Professional** (the AI Assistant is included in the Professional edition)

## Current DeepSeek Models (as of December 2026)

| API Model Name     | Version               | Context | Highlights                       |
|--------------------|-----------------------|---------|----------------------------------|
| `deepseek-flash`   | DeepSeek-V4.1-Flash   | 1M      | Fast, cheap, multimodal          |
| `deepseek-v4-pro`  | DeepSeek-V4-Pro-0813  | 1M      | Best for complex reasoning tasks |

Legacy names (`deepseek-chat`, `deepseek-coder`, `deepseek-reasoner`) are
still accepted by the API and are transparently redirected to the current
models. The Fake Ollama Server maps them explicitly as well.

## Approach 1: Direct OpenAI-compatible Integration (Recommended)

Since PyCharm 2025.1, the AI Assistant can talk to OpenAI-compatible
endpoints directly.

1. Open **Settings | Tools | AI Assistant | Providers & API keys**.
2. Choose **OpenAI Compatible** as the provider.
3. Fill in:
   - **Base URL**: `https://api.deepseek.com`
   - **API Key**: your DeepSeek API key
4. Click **Test Connection** and then **Apply**.
5. Assign the models to the AI Assistant features (AI Chat, Code Completion).
   Pick `deepseek-flash` or `deepseek-v4-pro` from the model list.

> **Note**: This is the simplest setup and does not require any additional
> server.

## Approach 2: Fake Ollama Server (Fallback)

If you are on an older PyCharm version or want to keep using the Ollama
integration, use the bundled Fake Ollama Server. It translates the Ollama
API into the OpenAI-compatible DeepSeek API.

### Using Docker (recommended)

```bash
docker run --rm -e API_KEY=your_deepseek_api_key -p 11434:11434 \
  ghcr.io/robtomars/deepseek:latest