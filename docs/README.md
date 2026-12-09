# Documentation

What is in this repository, how it is put together, and why.

| Document | Covers |
| --- | --- |
| [architecture.md](architecture.md) | Layout, import root, component pattern, naming and platform rules |
| [routes.md](routes.md) | Every HTTP route: paths, bodies, responses, errors, agent webhooks |
| [serverDetails.md](serverDetails.md) | The `/health` and `/status` endpoints - full field reference and design decisions |
| [dbAdapters.md](dbAdapters.md) | The database adapter package: two contracts, four stores, what ACID means in each |
| [memoryDb.md](memoryDb.md) | The per-process in-memory cache in front of the real stores: policies, limits, cost |
| [llm.md](llm.md) | Chat model per role: LLM config, system prompts, the token usage log |
| [testing.md](testing.md) | The Btest / Ptest split, how to write each, how to run them |

`CLAUDE.md` at the repo root is the short, enforceable version of the same rules,
kept there so it is loaded automatically when working in the project. These docs
are the longer explanation behind it.

## What this project is

`rag` is a FastAPI service, Python 3.12, dependencies managed with **uv**.

Three route components:

1. **`documentProcessing`** - the rags. A job downloads one of a project's
   documents, splits each file into topic sections with a chat model, and
   stores it: small ones as plain text, the rest as chunks in Pinecone.
   A rag is then queried for the chunks that best answer a question.
2. **`agents`** - a project's chat agents, each a LangGraph graph of nodes
   built from a template: a guard, chat models that search the agent's
   rag and use a calculator, the chat history and a knowledge gap check.
   They answer on the web, WhatsApp and LINE, and can be warmed up before
   their first message.
3. **`serverDetails`** - operational endpoints. `/health` returns the
   machine's CPU, memory, disk, network and process vitals plus a verdict
   on whether the box is overloading; `/status` is a cheap liveness check.

And the shared logic under them, with no routes:

- **`DbAdapters`** - every database the service uses. One async CRUD
  surface over MongoDB, Firestore and Redis, so the store behind a caller
  can be swapped without touching the caller; **`DbAdapters/pineconeDb`**,
  the one shared Pinecone queue for the whole server; and
  **`DbAdapters/memoryDb`**, a per-process in-memory cache in front of
  them.
- **`LLM`** - one chat model per role (reviewer, chunker, summarizer,
  ragResponseEvaluator, chatAgent, knowledgeGap, objectiveContext,
  topicDetector), with its provider,
  model, settings and system prompt, and a log of the tokens each call
  uses.
- **`config`** - the server's settings, read from `server.env` or
  `test.env`.

Every route, its body and its errors are in [routes.md](routes.md).

## Running it

```bash
uv sync                             # create/refresh the venv from pyproject.toml
uv run fastapi dev src/main.py      # dev server with reload, on :8000
uv run pytest -q                    # the whole test suite
```

Then `http://127.0.0.1:8000/docs` for the interactive API docs, or:

```bash
curl http://127.0.0.1:8000/status
curl http://127.0.0.1:8000/health
```

## Adding dependencies

Always through uv, so `pyproject.toml` and `uv.lock` stay in step:

```bash
uv add <package>            # runtime
uv add --dev <package>      # test/tooling only
```
