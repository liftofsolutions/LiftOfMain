# LLM

`src/LLM/` gives each role its own chat model: role, provider, model,
settings and system prompt, in one object. Like `config/` it is shared logic,
not a route component, so it has no `routes.py` or `model.py`.

| File | Holds |
| --- | --- |
| `configLLM.json` | provider -> model -> settings, nothing else |
| `systemPrompt.json` | role -> provider -> model -> prompt lines |
| `agentChatModel.py` | `ChatModel` and `buildChatModel` |
| `usageLog.py` | `USAGE_LOG`, a callback logging each call's tokens |

## Usage

```python
from LLM import buildChatModel

chatModel = buildChatModel("chatAgent", "openai", "gpt-5.5")
reply = await chatModel.generateResponse(humanMessage, context)
```

A fourth argument replaces settings from `configLLM.json` one by one; the
chat model nodes in `src/agents/nodes/` pass their own temperature this way:

```python
chatModel = buildChatModel(
    "chatAgent", "openai", "gpt-5.5", {"temperature": 0.3}
)
```

`ChatModel` holds `role`, `provider`, `model`, `settings`, `systemPrompt` and
`llm`, the LangChain chat model that LangGraph nodes use directly.
`generateResponse` sends the system prompt, then the context and human
message, and returns the model's `AIMessage`.

## configLLM.json

```json
{
  "openai": {
    "gpt-5.5": {"max_tokens": 4096, "timeout": 60}
  }
}
```

Provider keys are LangChain's `model_provider` names: `openai`, `deepseek`,
`google_genai`, `xai`. Settings go unchanged into `init_chat_model`, so they
keep LangChain's parameter names (`max_tokens`).

`meta` is the one provider LangChain has no integration for. Its model's
entry names how it is reached: `model_provider` `"openai"`, as Meta's Model
API is OpenAI's, at its `base_url`, `https://api.meta.ai/v1`, with
`META_API_KEY`. A model with its own `base_url` and no key is a
`ValueError`, never a call with another provider's key. Its model,
`muse-ember-1.0`, always reasons: its
`reasoning_effort` is `"low"` in `configLLM.json`, as Meta's own default
is `"max"`, and it does not take `"none"`. Meta's API takes `tool_choice`
`"auto"` only.

## systemPrompt.json

```json
{
  "reviewer": {
    "default": {
      "default": ["line one", "line two"]
    }
  }
}
```

A prompt is a list of lines joined with newlines, so no JSON line passes 80
characters. The most specific prompt wins:

1. `role -> provider -> model`
2. `role -> provider -> default`
3. `role -> default -> default`

Today each role has only the shared default. To give a provider or a model
its own prompt, add it beside `default`; no code changes.

Roles: `reviewer`, `chunker`, `summarizer`, `ragResponseEvaluator`,
`chatAgent`, `knowledgeGap`, `objectiveContext`, `topicDetector`.
`objectiveContext` is what `POST .../{agentId}/objectiveContext` sends a
chat model with the agent's rag, for each of its objectives besides
answering: it searches, then writes a helper context of 500 tokens at
most. `topicDetector` is the one rag jobs use:
`documentProcessing/topicDetector.py` sends it a file's numbered lines,
after the topics and summaries it gave for the document's earlier files,
and takes back its topic sections, each with a summary of at most three
lines, and the lines of each list in it, as structured output. No
section starts inside a list, and each list is kept whole in one chunk.

## Usage log

`USAGE_LOG` is a LangChain callback. Handed to a run, it hears every chat
model call made inside it, however deep, and logs one line for each as
it ends; nothing sent or answered is logged:

```python
from LLM import USAGE_LOG

await graph.ainvoke(state, config={"callbacks": [USAGE_LOG]})
```

```
Model usage: {"provider": "openai", "model": "gpt-6-luna",
              "input": 1200, "cachedInput": 1024, "output": 180,
              "reasoning": 64, "seconds": 1.32}
```

`input` counts every token sent and `cachedInput` the part served from
the provider's cache; `output` every token made and `reasoning` the part
spent reasoning. Each line starts with `USAGE_PREFIX`, so the tokens - and
so the cost - of a run or a test can be summed from the server log. A
call whose provider reports no usage logs nothing.

## API keys

Read through `config.getServerConfig().llmApiKeys` - the real environment
first, then `server.env` / `test.env` (per `RAG_ENV`) - and passed to the
provider as `api_key`:
`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`,
`META_API_KEY`.
