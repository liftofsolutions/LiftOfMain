# LiftOfMain: rag and agent service

A FastAPI service with two parts:

- **Rags.** A job downloads one of a project's documents, reads it, and
  stores it: up to 10,000 tokens as plain text on the rag's record in
  Firestore; more as chunks in Pinecone, in the rag's own namespace,
  embedded by the index. A chat model first splits each file into topic
  sections, told the topics of the files before it, and marks its lists;
  each chunk keeps its topic, a summary of up to three lines, and its
  lines. A list is never split: one longer than a chunk is kept whole and
  logged. A file over 10,000 words is logged as one the rag may answer
  from less well, and chunked all the same.
- **Agents.** A project's chat agents, each a LangGraph graph of nodes
  built from a template: chat models that search the agent's rag, a
  guard, the chat history and a knowledge gap check. They answer on the
  web, WhatsApp and LINE.

Python 3.12, dependencies managed with [uv](https://docs.astral.sh/uv/).

## Setup

```bash
uv sync
```

Put the variables in `server.env` at the repository root. The tests read
`test.env` instead (`RAG_ENV` picks the file: `server`, the default, or
`test`). Both files and `keys/` are git-ignored. A variable set in the
environment wins over the file.

| Variable                         | What it is                                |
| -------------------------------- | ----------------------------------------- |
| `PINECONE_API_KEY`               | Pinecone key                              |
| `PINECONE_INDEX_NAME`            | The index, with integrated embedding      |
| `PINECONE_INDEX_HOST`            | Optional; saves a lookup on connect       |
| `GCP_PROJECT_ID`                 | Google Cloud project holding Firestore    |
| `FIRESTORE_DATABASE_ID`          | Firestore database name                   |
| `GOOGLE_APPLICATION_CREDENTIALS` | Service account key, from the repo root   |
| `RAG_CHUNK_MAX_TOKENS`           | Chunk size in tokens: 700, at most 1500   |
| `RAG_CHUNK_OVERLAP_TOKENS`       | Overlap in a topic: 100 unless set        |
| `RAG_QUERY_TOP_K`                | Chunks a query returns: 10, at most 20    |
| `RAG_UNRAR_TOOL`                 | Optional unrar to read `.rar` with        |

`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`
and `META_API_KEY` are the platform's keys for the agents' chat models
(`src/LLM/`): every chat model node calls its provider with them. A WhatsApp or LINE
node's own keys are in its config, not here.

Rar files are read by an external tool. Windows has one (`tar.exe`); on
Linux install `unrar` or `libarchive-tools`.

## Run

```bash
uv run fastapi dev src/main.py               # reloads on save, port 8000
uv run fastapi run src/main.py --port 8000   # as deployed
```

Then open <http://127.0.0.1:8000/docs>. `/status` is a liveness check and
`/health` reports the machine's vitals.

## API

Every rag endpoint sits under an account and a project,
`/rag/{accountUuid}/{projectId}`. The account must exist (else 404), the
project must be live (404), and the account must be a member of it (403).

| Method   | Path                   | Does                                     |
| -------- | ---------------------- | ---------------------------------------- |
| `POST`   | `/jobs`                | Create a job and its rag                 |
| `POST`   | `/jobs/{jobId}/submit` | Give the job its document and queue it   |
| `GET`    | `/jobs/{jobId}/status` | Where the job has got to                 |
| `DELETE` | `/jobs/{jobId}`        | Delete a job that has not started        |
| `GET`    | `/rags`                | The project's rags and their state       |
| `POST`   | `/rags/{ragId}/query`  | The parts of a ready rag that match      |
| `DELETE` | `/rags/{ragId}`        | Delete a rag: its chunks, then records   |

Submit takes the document's link. `countryId` and `metadata` are optional:

```json
{"documentLink": "https://example.com/handbook.pdf"}
```

Query takes the question. A simple rag gives its closest chunks with their
scores, best first, as many as `RAG_QUERY_TOP_K` says; a plain-text rag
gives its whole text as the one match.

```json
{"query": "How long does delivery take?"}
```

A document is a `.pdf`, `.docx`, `.txt` or `.md`, or a `.zip`, `.rar` or
`.tar` of them, up to 100 MB, behind an http(s) link.

An error is `{"error": "..."}`:

| Status | When                                                          |
| ------ | ------------------------------------------------------------- |
| 404    | The account, project, job or rag does not exist               |
| 403    | The account is not a member of the project                    |
| 409    | Not allowed in its state, such as a done job submitted again  |
| 502    | Pinecone did not finish a delete; deleting again finishes it  |
| 500    | Anything else; the details go to the log                      |

### A job's life

```
created -> submitted -> running -> done | failed
```

- At most 5 jobs run at once; the rest wait their turn.
- Done marks the rag `ready`. Failed marks it `failed` and keeps the
  reason as the job's `error`.
- A failed job may be submitted again, 3 runs in all. A done job may not.
- Only a job that has not started may be deleted. A rag cannot be deleted
  while its job runs.
- Jobs are held in memory, so a restart drops the waiting ones; submit
  them again.

### Agents

An agent's record is made by the platform, in Firestore. It is
configured by a member of its project, under the account and the
project, as a rag is; it is asked by anyone, with no account,
only the project it belongs to.

| Method | Path                                                | Does                             |
| ------ | --------------------------------------------------- | -------------------------------- |
| `POST` | `/agents/{accountUuid}/{projectId}/{agentId}/rag`   | Give the agent's template a rag  |
| `POST` | `/agents/{accountUuid}/{projectId}/{agentId}/objectiveContext` | Build a helper context for its secondary and market research objectives |
| `POST` | `/agents/{projectId}/{agentId}/query`               | The agent's answer to a message  |
| `POST` | `/agents/{projectId}/{agentId}/query?channel=whatsapp` | A WhatsApp event: taken at once, answered on WhatsApp |
| `POST` | `/agents/{projectId}/{agentId}/query?channel=line` | A LINE event: taken at once, answered on LINE |
| `POST` | `/agents/{agentId}/warmup`                          | Have the agent ready: `available` if kept, `creating` if being built |

An agent's query URL is its webhook too: with `channel`, the agent's io
node of that provider - the node an enabled trigger points to - handles
the call. An agent with none is `404 Page not found.`

Giving an agent a rag, `{"ragId": "3700255f-..."}`, takes a ready rag
of the project, for that agent alone: its nodes with `rag_search`
search it, from its next query, and other agents of its template keep
their own.

Its objectives besides answering get a helper context:

```json
{
  "secondaryObjective": "Offer Care+ to anyone buying a device",
  "marketResearchObjective": "Learn which room customers automate first"
}
```

For each objective given, a chat model searches the agent's rag and
writes a briefing of at most 500 tokens: the facts that serve it, and
when and how to pursue it. The answer is `{"agentId", "secondaryObjective":
{"objective", "context"}, "marketResearchObjective": {...}}`, saved on
the agent as `objective_context` in place of what it had. From its next
query, its chat model nodes - not the guard or the knowledge gap node -
read them after their prompt.

Both answer 403 for an account not in the project, 404 for an account,
project, agent or rag not there, 409 for a rag not ready or an agent
with no rag, and 422 for an id that is not a UUID or a body with no
objective.

Asking an agent:

```json
{"message": "Do you deliver to Pune?"}
```

It answers `{"agentId": "...", "convoId": null, "answer": "..."}`. A
message may name the conversation it belongs to by a `convoId`, a UUID
the caller picks: the first message with one starts the conversation,
and the next go on with it. What the agent remembers of a conversation
is up to its nodes: they keep its chat history, a plain JSON object,
saved after every answer in `agent_memory` and cached in memory, so the
next message reads it without going to Firestore. A message with no
`convoId` - a cron agent's, say - is of no conversation, and nothing of
it is kept. A `chat_history` node keeps the turns, and summarises them
once they pass its `summarise_after_tokens`, 10,000 unless set; a chat
model node with `rag_search` searches its agent's rag as it answers.

```json
{"message": "How long does it take?", "convoId": "6b0e3c1a-..."}
```

The agent is built from its template on its first query - the nodes its
`edges` wire, compiled into a LangGraph graph; see
[db/agent-schema/](db/agent-schema/README.md) - and kept for the next
ones: ten agents at most, the least recently used let go first.

| Status | When                                                       |
| ------ | ---------------------------------------------------------- |
| 404    | The project has no such agent                              |
| 409    | The agent is paused, cannot be built, or ran past 25 steps |
| 422    | The message is empty, or the `convoId` is not a UUID       |
| 500    | Anything else; the details go to the log                   |

#### Warming up an agent

An agent that isn't kept is built when its first message arrives: its
records are read, its nodes and their chat models are made, and its
graph is compiled. That customer waits for the build on top of the
answer. On the test agents, the first message took about 11-12 s, against
4-6 s once the agent was kept. The first agent built in a fresh server
process also waits 4-5 s while the model libraries load.

An agent is cold again whenever this process no longer keeps it: after a
deploy or restart, on a new instance, or once ten other agents have been
used since and it was let go. A warm-up builds it before anyone is
waiting, so the first message is answered as fast as the rest.

```
POST /agents/{agentId}/warmup        no body; the agent's id alone
```

```json
{"agentId": "5c7d2e18-...", "status": "creating"}
```

| Status | Means |
| --- | --- |
| `available` | This process keeps the agent, and it answers at once |
| `creating` | It is being built in the background; ask again for `available` |

The call answers at once and never waits for the build. A message sent
while the agent is `creating` waits for that same build rather than
starting another, and warm-ups at once share it too. A build that fails
is logged, and the next warm-up or message tries again. The project is
read from the agent's record, so only the id is needed. A missing or
deleted agent is 404; one that isn't active, a paused one say, is 409,
and nothing is built.

A busy agent is `available` too. One kept agent answers any number of
messages at once: each run has its own message, chat history and reply,
and its nodes keep nothing of a run, so no second agent is built for it.
Two messages of the same conversation at once still race to save its
history ([#19](https://github.com/liftofsolutions/LiftOfMain/issues/19)).

Call it where a conversation is about to start: when the chat widget
opens, on a deploy for the agents in use, or before a campaign sends
customers to a WhatsApp or LINE number. It readies only the process it
reaches, so behind several workers or instances, warm each one or route
an agent's traffic to the same one.

#### Nodes

| Handler | Does |
| --- | --- |
| `openai_chat`, `gemini_chat`, `deepseek_chat`, `xai_chat`, `meta_chat` | Answer the conversation; with `rag_search`, search the agent's rag; with `calculator`, work every sum out exactly |
| `openai_guard`, `meta_guard` | Passes a message on to support, or turns it away with its own reply, and searches the rag as it picks; with `calculator`, works out a sum in its own reply |
| `chat_history` | Keeps the conversation's turns, summarised once they grow long |
| `openai_knowledge_gap` | After the reply, finds what the business's information lacked to answer it |
| `whatsapp`, `line` | Io nodes: receive a provider's events through a trigger, and send the answers back |

A chat model with `calculator: true` calls a `calculate` tool for every
sum - totals, discounts, prices per person - as many times as a
calculation takes. It is worked out on this server, exactly, in
decimals; only arithmetic is read - numbers, operators, brackets,
`round`, `abs`, `min` and `max` - never run as code. The model is told
to calculate only with figures the customer gave or a search found, and
to say it does not know a missing figure rather than make one up. A
guard with `calculator: true` (on OpenAI or Meta) may call it in the same
requests it picks with, so a guard answering a price itself works it
out too, at no extra request when there is no sum.

`meta_chat` and `meta_guard` run Meta's Muse Ember (`muse-ember-1.0`)
over Meta's OpenAI-compatible Model API, with `META_API_KEY`.

A typical customer agent runs `input -> guard -> support -> gaps ->
history -> output`, the guard sending what it turns away straight to
`output`. Io nodes stay out of the graph.

#### Prompts

A chat model's `system_prompt` is a base prompt. It names the agent's
details in double braces - `{{persona}}`, `{{businessName}}`,
`{{name}}`, `{{description}}` - and each is filled in with the agent's
own as it is built, so one template's prompt is each of its agents'
own. A detail the agent lacks is left empty, and logged.

#### Channels

A run knows the channel its message came in on: `web` for a query,
`whatsapp` or `line` for a provider's event. A node whose reply reaches
the customer is told how that channel shows it:

| Channel | Reply | Options to tap |
| --- | --- | --- |
| web | Markdown | none |
| WhatsApp | WhatsApp's own `*bold*` and `_italic_`, no Markdown | up to 3 reply buttons |
| LINE | plain text, and up to 10 images as a carousel | up to 4 quick replies |

A tapped option comes back as the customer's next message.

On every channel the node is also told two things
(`src/agents/nodes/channelFormat.py`):

- **Length.** A reply runs as long as the question needs, up to about
  300 tokens (some 225 words); a simple question still gets a short one.
  This is a guide in the prompt, not a cap: no reply is cut off.
- **Plain words.** Never a technical term about the agent or how the
  chat works - agent, node, tool, search, prompt, knowledge base,
  document, chunk, API - and never an internal id. A product's own terms
  are fine, and so is saying it is an AI assistant when sincerely asked.

#### Knowledge gaps

An `openai_knowledge_gap` node judges each answer, after it has gone
out, from the last five turns, the message and the answer - never the
documents the search found. Where the answer had no details, stayed
vague or answered only part, the business's information lacked
something. Each gap is saved beside the chat history, under the agent:

```
agents/{agentId}/conversations/{convoId}
  knowledge_gaps: {<gapId>: {question, what_to_add, created_at}}
```

#### Webhooks

WhatsApp and LINE post their events to the agent's query URL, with
`?channel=whatsapp` or `?channel=line`. Each event is checked by the
provider's signature - `X-Hub-Signature-256` under the app secret,
`X-Line-Signature` under the channel secret - and answered `200` at
once; the agent answers its messages in the background. A provider's
check of the webhook URL - WhatsApp's `GET` with `hub.challenge`,
LINE's Verify - is answered by another server, not this one.

## Tests

```bash
uv run pytest Btest -q   # logic tests: call the service directly
uv run pytest Ptest -q   # product tests: through the routes
uv run pytest -q         # both
```

The Ptest starts the server itself, indexes `Ptest/docs/newDoc.rar` and asks
every question in `Ptest/docs/solvaneQuestion.json`; `gpt-6-luna` scores each
question's chunks from 0 to 10. It uses the real Firestore, Pinecone and
OpenAI in `test.env`, and costs a few cents a run. Add `-s` to see the
scores; the full report and the server's log land in `Ptest/results/`.
`Ptest/documentProcessing/dummyData.py` makes and removes its dummy account
and project, and can be run on its own.

`Ptest/agents/` drives agents the same way, on real models: a
conversation, the guarded agent's answer and decline quality, judged by
a model, a stress test and a single query's timing.

## More

- [docs/](docs/README.md): architecture, database adapters, LLM, testing
- [docs/routes.md](docs/routes.md): every route, its body, answers and
  errors, and the agent webhooks
- [db/agent-schema/](db/agent-schema/README.md): agents, their templates
  and the graphs those wire
- [db/knowledge-schema/](db/knowledge-schema/README.md): the rag and job
  records
- [CLAUDE.md](CLAUDE.md): the rules for code in this repository
