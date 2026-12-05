# Architecture

## Layout

```
Rag/
  src/                         # the import root
    main.py                    # FastAPI() + include_router() only
    serverDetails/             # a component: /health, /status
      __init__.py
      routes.py                # APIRouter, thin handlers
      service.py               # the logic, no FastAPI imports
      model.py                 # pydantic response models
    documentProcessing/        # a component: /rag - jobs and rags
      routes.py, service.py, model.py
      jobManager.py            # runs at most 5 jobs at once
      ragJob.py                # one job: download, read, chunk, save
      downloader.py            # fetches a document link
      documentAnalyzer.py      # reads .pdf/.docx/.txt/.md and archives
      topicDetector.py         # a chat model splits a file into topics
      ragStrategy.py           # plain text or chunks in Pinecone
      utilities.py             # checks account, project and rag ids
    agents/                    # a component: /agents
      routes.py, service.py, model.py
      agentStore.py            # agent, template and node records
      agentManager.py          # keeps built agents; builds, warms up
      agent.py                 # one agent's LangGraph graph and run
      nodeManager.py           # node handler -> node class
      providerEvents.py        # WhatsApp / LINE webhook events
      nodes/                   # the node classes
        chatModelNode.py       # a chat model; picks the next node
        guardNode.py           # the guard, searching as it picks
        fastSupportNode.py     # experiment: guard and support in one
        chatHistoryNode.py     # turns, summarised when long
        knowledgeGapNode.py    # what the information lacked
        calculator.py          # the exact `calculate` tool
        channelFormat.py       # how each channel shows a reply
        input/, output/        # WhatsApp and LINE io nodes
    config/                    # server settings (no routes)
      serverConfig.py          # server.env / test.env, per RAG_ENV
    DbAdapters/                # every database (library shaped)
      __init__.py              # the package's public surface
      base.py                  # what every adapter shares
      documentBase.py          # contract for keyed-document stores
      vectorBase.py            # contract for embedding stores
      mongoAdapter.py
      firestoreAdapter.py
      redisAdapter.py
      pineconeDb/              # the one way to Pinecone
        __init__.py
        pineconeAdapter.py     # speaks to the index
        pineconeDb.py          # shared queue: add/fetch/update/delete
      memoryDb/                # per-process cache, see memoryDb.md
    LLM/                       # chat model per role (no routes)
      __init__.py
      agentChatModel.py        # ChatModel + buildChatModel
      usageLog.py              # logs each call's tokens
      configLLM.json           # provider -> model -> settings
      systemPrompt.json        # role -> provider -> model -> prompt
  Btest/                       # logic tests, one folder per component
  Ptest/                       # product tests, through the routes
    docs/                      # documents and questions they use
    results/                   # their reports and server logs (ignored)
  db/                          # record schemas: agents, rags, ...
  docs/
  CLAUDE.md                    # the rules, in short form
  pyproject.toml
```

## `src` is the import root, with no wrapper package inside it

A component is imported as `from serverDetails import service`, **not**
`from rag.serverDetails import service`.

This changed deliberately. The project was scaffolded in the usual "src layout"
for a distributable library - `src/rag/`, with everything one level deeper than it
needed to be. Since this is an application rather than a package anyone will
`pip install`, that wrapper directory bought nothing and cost a level of nesting
in every path and every import. It was removed and the contents flattened up into
`src/`.

The consequences, all in `pyproject.toml`:

- **No `[build-system]`.** The `uv_build` backend expects a package directory
  named after the project; without `src/rag/` there is nothing for it to build.
- **`package = false` under `[tool.uv]`.** `uv sync` installs the dependencies but
  no longer installs the project itself into the venv.
- **`pythonpath = ["src"]` under `[tool.pytest.ini_options]`,** which is how the
  tests find the components now that nothing is installed.

Running the app needs no equivalent setting: the FastAPI CLI walks up from the
file it is given until it stops finding `__init__.py`, so `fastapi dev src/main.py`
treats `src` as the root and imports `main` from it.

The one thing this trades away is being able to build and publish `rag` as a
distribution. If that is ever wanted, the wrapper package comes back.

## The component pattern

Routes and logic never live in the same file. `main.py` builds the app and wires
routers in; it holds no logic of its own.

```python
# src/main.py
app = FastAPI(title="rag", version="0.1.0", lifespan=lifespan)

app.include_router(serverDetailsRouter)
app.include_router(documentProcessingRouter)
app.include_router(agentsRouter)
```

The `lifespan` builds the shared in-memory store as the app starts and
closes the shared Pinecone queue as it stops; it holds no other logic.

Inside a component:

| File | Holds | Must not |
| --- | --- | --- |
| `routes.py` | `APIRouter`, path declarations, `response_model` | contain logic - handlers delegate immediately |
| `service.py` | all the logic | import FastAPI, or touch `Request` / `HTTPException` |
| `model.py` | pydantic request/response models | contain behaviour |

The rule that carries the most weight is the second: **`service.py` must be
importable and fully exercisable without FastAPI.** That is what makes a Btest
possible - the logic can be called directly, with no app, no client and no server.
If a service function starts wanting to raise `HTTPException`, it should return a
value or raise a plain exception instead, and let `routes.py` translate it.

To add a component: create `src/<componentName>/` with those three files, then one
`include_router` line in `main.py`.

## Naming

Enforced by `.claude/skills/naming-conventions/SKILL.md`:

- **camelCase** - locals, functions, methods, parameters (`getUserProfile`,
  `responseData`)
- **PascalCase** - classes (`HealthResponse`, `MongoAdapter`)
- **UPPER_SNAKE_CASE** - module-level globals and constants (`MAX_RETRIES`,
  `CPU_WARNING_PERCENT`)

No snake_case anywhere else, strictly. Names are simple and descriptive, and
no line passes **80 characters**, in code or in the JSON files beside it.

Component folders are camelCase (`serverDetails`);
`DbAdapters` is PascalCase because it reads as a package of classes.

Test names follow from the same rule: `TestPascalCase` classes with
`testCamelCase` methods, which is why pytest discovery is configured explicitly
rather than left on its snake_case defaults.

## Platform: Windows in development, AWS Linux in production

Every line written here has to run on both, and the difference is not theoretical
- it has already bitten this codebase once.

- **No hardcoded separators or drive letters.** `serverDetails.service` needs the
  disk usage of the drive the OS lives on. `os.path.abspath(os.sep)` looks
  portable and is not: on Windows it resolves against the *current* drive, so
  working from `D:\Code\Rag` it reported `D:` while the system drive was `C:`.
  The fix is an explicit branch on `os.name`, reading `%SystemDrive%` on Windows
  and using `/` elsewhere.
- **Guard platform-specific APIs.** Several `psutil` calls are unavailable or
  behave differently on one of the two - `getloadavg`, `cpu_freq`, `open_files`,
  and the permissions on `net_connections`. Catch and degrade to `None`; never let
  one raise out of a request.
- **Test both branches.** Anything platform-dependent is tested for Windows *and*
  Linux by patching `os.name`, not by skipping the test on whichever platform is
  not running it. Otherwise the production branch is never exercised until it is
  in production.
