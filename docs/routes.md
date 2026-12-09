# Routes

Every HTTP endpoint the service exposes, what it takes, what it answers,
and how it fails. Routes live in each component's `routes.py`; `main.py`
only wires the routers in:

```python
app.include_router(serverDetailsRouter)        # /health, /status
app.include_router(documentProcessingRouter)   # /rag/...
app.include_router(agentsRouter)               # /agents/...
```

Interactive docs: run `uv run fastapi dev src/main.py` and open `/docs`.

## At a glance

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Landing route |
| GET | `/health` | Full server vitals and overload verdict |
| GET | `/status` | Liveness check |
| POST | `/rag/{accountUuid}/{projectId}/jobs` | Create a rag job |
| POST | `/rag/{accountUuid}/{projectId}/jobs/{jobId}/submit` | Submit a document |
| GET | `/rag/{accountUuid}/{projectId}/jobs/{jobId}/status` | Job status |
| DELETE | `/rag/{accountUuid}/{projectId}/jobs/{jobId}` | Delete unstarted job |
| GET | `/rag/{accountUuid}/{projectId}/rags` | List a project's rags |
| POST | `/rag/{accountUuid}/{projectId}/rags/{ragId}/query` | Query a rag |
| DELETE | `/rag/{accountUuid}/{projectId}/rags/{ragId}` | Delete a rag |
| POST | `/agents/{accountUuid}/{projectId}/{agentId}/rag` | Give it a rag |
| POST | `/agents/{accountUuid}/{projectId}/{agentId}/objectiveContext` | Build its objective context |
| POST | `/agents/{projectId}/{agentId}/query` | Query an agent |
| POST | `/agents/{projectId}/{agentId}/query?channel=…` | Provider webhook |
| POST | `/agents/{agentId}/warmup` | Build an agent before its first message |

## Conventions shared by every route

- **Scoping.** Management routes carry `accountUuid` and `projectId` in the
  path. The agent query is public, so it carries only `projectId` and
  `agentId` - no account.
- **Thin handlers.** A handler logs the request, calls one `service`
  function, and logs the answer. No logic lives in `routes.py`.
- **Errors are returned, not raised.** The service reports a failure as
  `{"errorKind": ..., "error": "..."}`; the route turns it into a
  `JSONResponse` with body `{"error": "<message>"}`:

  | errorKind | HTTP |
  | --- | --- |
  | `ERROR_NOT_FOUND` | 404 |
  | `ERROR_FORBIDDEN` | 403 |
  | `ERROR_CONFLICT` | 409 |
  | `ERROR_INCOMPLETE` (rag only: Pinecone did not finish) | 502 |
  | invalid body | 422 |
  | any unexpected exception | 500, `"Internal server error."` |

  The exception itself goes only to the log, never to the caller. A
  success is told apart by the absence of `errorKind`, so a success may
  still carry an `error` field.
- **Logging.** Every request is logged as `METHOD path received: {...}`
  and every answer as `METHOD path answered [status]: {...}`. Secrets
  (a channel's tokens and keys) and raw provider bodies are never logged -
  only their size.

---

## Server details - `serverDetails/routes.py`

Operational endpoints; no scoping, no body. Full field reference in
[serverDetails.md](serverDetails.md).

### `GET /health` → `HealthResponse`

CPU, memory, disk, network and process vitals of the host, plus a verdict:

- `status`: `healthy`, `degraded` or `overloaded`; `healthy`: bool
- `warnings`: one readable line per breached threshold
- `host`, `cpu`, `memory`, `disk`, `network`, `process`: vitals blocks

Platform-dependent values (load average, CPU frequency, open files,
active connections) are `null` where the OS does not provide them.

### `GET /status` → `StatusResponse`

Cheap liveness check: `status`, `message`, `startedAt`, `uptimeSeconds`,
`uptimeHuman`, `timestamp`.

---

## Rag jobs - `documentProcessing/routes.py`

Prefix `/rag`. A **job** turns one document into a **rag** (a knowledge
base). The flow is: create → submit → poll status → query.

```
POST jobs ──► jobId + ragId (status: created)
POST jobs/{jobId}/submit ──► queued / processing
GET  jobs/{jobId}/status ──► ... until the rag is ready
POST rags/{ragId}/query ──► best matching chunks
```

### `POST /rag/{accountUuid}/{projectId}/jobs` → `RagJobResponse`

Opens a job, ready to be submitted. No body. Also reserves the rag it
will write into.

```json
{ "jobId": "...", "ragId": "...", "status": "..." }
```

### `POST /rag/{accountUuid}/{projectId}/jobs/{jobId}/submit` → `RagJobResponse`

Gives the job its document and starts it; long work runs on the job
manager, so the call returns at once.

```json
{
  "documentLink": "https://example.com/handbook.pdf",
  "countryId": "JP",
  "metadata": {}
}
```

- `documentLink` (required): http(s) link to `.pdf`, `.docx`, `.txt`,
  `.md`, or a `.zip` / `.rar` / `.tar` of them.
- `countryId` (optional): leave out for knowledge that applies everywhere.
- `metadata` (optional): stored, not used yet.

### `GET /rag/{accountUuid}/{projectId}/jobs/{jobId}/status` → `RagJobResponse`

Where the job has got to. Poll this after submitting.

### `DELETE /rag/{accountUuid}/{projectId}/jobs/{jobId}` → `DeleteRagJobResponse`

Deletes a job **that has not started**, together with the empty rag made
with it. A started job is refused (409).

```json
{ "jobId": "...", "interrupted": false }
```

`interrupted` is `true` when the job was waiting for a slot and was taken
off the queue, so it never ran.

### `GET /rag/{accountUuid}/{projectId}/rags` → `ListRagsResponse`

Every rag of the project and its state, without its text:

```json
{
  "projectId": "...",
  "rags": [{
    "ragId": "...", "status": "ready", "strategy": "simpleRag",
    "documentLink": "...", "tokenCount": 1234, "chunkCount": 18,
    "createdAt": "...", "updatedAt": "..."
  }]
}
```

- `status`: `indexing`, `ready`, `failed` or `deleting`
- `strategy`: `plainText` (small document, kept whole) or `simpleRag`
  (chunked into Pinecone), once indexed

### `POST /rag/{accountUuid}/{projectId}/rags/{ragId}/query` → `QueryRagResponse`

The parts of a **ready** rag that best answer the query, best first.

```json
{ "query": "What is the refund policy?" }
```

```json
{
  "ragId": "...", "strategy": "simpleRag",
  "matches": [{ "text": "...", "score": 0.82,
                "fileName": "policy.pdf", "chunk": 4 }]
}
```

A simple rag returns `RAG_QUERY_TOP_K` chunks (server setting); a
plain-text rag returns its whole text as one match with `score: null`.

### `DELETE /rag/{accountUuid}/{projectId}/rags/{ragId}` → `DeleteRagResponse`

Deletes the rag itself (and its Pinecone vectors). 502 if Pinecone did
not finish its part. Returns `{ "ragId": "..." }`.

---

## Agents - `agents/routes.py`

Prefix `/agents`. An agent runs a **template** (a graph of nodes), may
search one rag, and answers on its query URL - either directly or as a
messaging provider's webhook. The agent's record is made by the
platform, in Firestore; no route here makes one.

**Three kinds of route:**

- **Configuration** - done by a project member, scoped to
  `accountUuid/projectId/agentId`: its rag, its objective context.
- **Query** - public, scoped only to `projectId/agentId`.
- **Warm-up** - public, scoped only to `agentId`.

There is **no start and no stop**: a query builds the agent if it is not
already kept in memory, and a warm-up builds it ahead of that query.

### `POST /agents/{accountUuid}/{projectId}/{agentId}/rag` → `ConfigureRagResponse`

Gives the agent a **ready** rag of the same project as its knowledge base.

```json
{ "ragId": "uuid" }
```

Returns `{ "agentId": "...", "ragId": "..." }`.

### `POST /agents/{accountUuid}/{projectId}/{agentId}/objectiveContext` → `ObjectiveContextResponse`

Builds a **helper context** for each of the agent's objectives besides
answering, from its rag, saves it for its chat models, and returns it.
The agent needs its rag first.

```json
{
  "secondaryObjective": "Offer Care+ to anyone buying a device",
  "marketResearchObjective": "Learn which room customers automate first"
}
```

- Each field is optional, but at least one is required, and neither may
  be empty (422).
- For each objective, a chat model (`gpt-6-luna`, the `objectiveContext`
  prompt) searches the agent's rag as often as it needs, then writes a
  briefing: the facts and figures that serve the objective, and when
  and how to pursue it. Each is **500 tokens at most**, so both stay
  within 1,000. Both are built at once, and the call waits for them.
- They are saved on the agent's record as `objective_context`,
  **replacing** what was there: an objective left out of the call is
  dropped.
- The agent, if kept, is dropped, so its next query builds it afresh.
  Its chat model nodes then read the objectives and their contexts after
  their system prompt. The guard and the knowledge gap node do not.

```json
{
  "agentId": "...",
  "secondaryObjective": { "objective": "...", "context": "..." },
  "marketResearchObjective": { "objective": "...", "context": "..." }
}
```

| Status | When |
| --- | --- |
| 403 | The account is not a member of the project |
| 404 | No such account, project or agent |
| 409 | The agent has no rag |
| 422 | No objective, or an empty one |

### `POST /agents/{projectId}/{agentId}/query` → `QueryAgentResponse`

**The main route.** Its behaviour depends on the `channel` query
parameter.

#### Without `channel` - a direct query

```json
{ "message": "Do you ship to Japan?", "convoId": "uuid-or-omit" }
```

- `message` (required, non-empty).
- `convoId` (optional): the conversation to continue, or start if new.
  Chat history is kept per conversation. Without it the message belongs
  to no conversation and has no history.

```json
{ "agentId": "...", "convoId": "...", "answer": "Yes, we ship..." }
```

The route reads the body itself (so the same URL can take provider
events), so a bad body is returned as 422 with
`"Invalid query: <field>: <reason>; ..."`.

#### With `channel` - the provider webhook

The query URL **is** the webhook for every provider, so there is no
separate URL to create:

```
POST /agents/{projectId}/{agentId}/query?channel=whatsapp
POST /agents/{projectId}/{agentId}/query?channel=line
```

- The body is the provider's own event (raw bytes plus headers, so the
  service can check the provider's signature).
- It is **taken at once**: the route answers immediately with
  `ProviderEventResponse` - `{ "status": "...", "messages": <count> }` -
  and the messages are answered in the background and sent back through
  the provider (the agent's output node).
- An agent with no enabled trigger for that provider answers 404
  `"Page not found."`.
- **Webhook checks** - WhatsApp's `GET` with `hub.challenge`, LINE's
  Verify - are answered by another server. A LINE Verify that reaches
  this one is a signed event with no events, taken like any other
  (`messages: 0`).

### `POST /agents/{agentId}/warmup` → `WarmUpAgentResponse`

Builds the agent in this process before anyone is waiting on it, so its
first message is answered as fast as the rest. No body; the project is
read from the agent's record.

```json
{ "agentId": "...", "status": "creating" }
```

- `available`: this process keeps the agent; it answers at once. A busy
  agent is `available` too - one kept agent serves any number of runs at
  once, each with its own message, history and reply.
- `creating`: it is being built in the background; call again until
  `available`.

The call never waits for the build. A message sent while the agent is
`creating`, or a second warm-up, waits for that same build rather than
starting another. A build that fails is logged, and the next warm-up or
message tries again.

| Status | When |
| --- | --- |
| 404 | No such agent, or it was deleted |
| 409 | The agent is not active (paused, say); nothing is built |
| 500 | Anything else; the details go to the log |

It readies only the process it reaches: behind several workers or
instances, warm each one or route an agent's traffic to the same one.

### Typical agent setup

1. `POST /rag/.../jobs`, then `.../submit`, poll `.../status` until ready.
2. The platform writes the agent's record - its template, channel
   credentials and metadata - to Firestore; no route here makes one.
3. `POST /agents/{accountUuid}/{projectId}/{agentId}/rag` with the ragId.
4. Optionally `POST /agents/{accountUuid}/{projectId}/{agentId}/objectiveContext`
   with its secondary and market research objectives.
5. Optionally `POST /agents/{agentId}/warmup`, so the first customer does
   not wait for the build.
6. Either call `POST /agents/{projectId}/{agentId}/query` directly, or
   paste that URL with `?channel=whatsapp` / `?channel=line` into the
   provider's console as the webhook.

---

## Landing - `main.py`

### `GET /`

Returns `{"message": "Hello from rag!"}`.

## Adding a route

Follow the `api-endpoint` skill and [architecture.md](architecture.md):
declare it in the component's `routes.py` with a `response_model`, put
the logic in `service.py`, the models in `model.py`, and add it to this
document.
