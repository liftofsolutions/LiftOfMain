"""Start the rag server as the Ptests do, logging what a comparison run
needs into <runDir>. src/ is not changed: functions are wrapped here.

- calls.jsonl: every chat model call - the turn, the graph node (its
  template node id), provider, model and tokens (input, cached input,
  output, reasoning).
- searches.jsonl: every rag search an agent node makes - the turn, the
  node, the query, and each record found, closest first.
- pinecone.jsonl: Pinecone's own usage of every search - read units and
  embedding tokens, as its response reports them.
- saved.jsonl: each turn whose run has ended and saved its chat history,
  for askRun.py to wait on before it sends the next message.

It also adds `meta_knowledge_gap`, the knowledge-gap node on Meta's Muse,
which src/ does not have, so every node of an agent can run on Muse.

    RAG_ENV=test uv run python runServer.py <port> <runDir>
"""

import contextvars
import itertools
import json
import pathlib
import sys
import time

sys.path.insert(0, "src")

import uvicorn  # noqa: E402
from langgraph.config import get_config  # noqa: E402

import agents.nodes.chatModelNode as chatModelNode  # noqa: E402
from agents.agent import Agent  # noqa: E402
from agents.nodes import (  # noqa: E402
    NODE_CLASSES,
    KnowledgeGapNode,
    MetaChatNode,
)
from DbAdapters.pineconeDb.pineconeAdapter import (  # noqa: E402
    PineconeAdapter,
)
from LLM.usageLog import UsageLog, usageOf  # noqa: E402

PORT = int(sys.argv[1])
RUN_DIR = pathlib.Path(sys.argv[2])
RUN_DIR.mkdir(parents=True, exist_ok=True)
CALLS_PATH = RUN_DIR / "calls.jsonl"
SEARCHES_PATH = RUN_DIR / "searches.jsonl"
PINECONE_PATH = RUN_DIR / "pinecone.jsonl"
SAVED_PATH = RUN_DIR / "saved.jsonl"

# The turn a run is for: one conversation per server, so the n-th run of
# the graph is turn n. Nodes run after the reply still see their turn.
TURN = contextvars.ContextVar("turn", default=None)
TURN_NUMBERS = itertools.count(1)


def appendLine(path: pathlib.Path, entry: dict) -> None:
    """Add `entry` to the JSONL file at `path`."""
    with open(path, "a", encoding="utf-8") as out:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")


def currentNode() -> str | None:
    """The graph node running now, if any."""
    try:
        return get_config()["metadata"].get("langgraph_node")
    except Exception:  # outside a graph run
        return None


class MetaKnowledgeGapNode(KnowledgeGapNode):
    """The knowledge-gap node on Meta's Model API: a Muse model."""

    handler = "meta_knowledge_gap"
    provider = MetaChatNode.provider
    takesNoToolChoice = MetaChatNode.takesNoToolChoice


NODE_CLASSES[MetaKnowledgeGapNode.handler] = MetaKnowledgeGapNode

originalRun = Agent._run


async def countedRun(self, *args, **kwargs):
    """Run the graph with the turn number set."""
    TURN.set(next(TURN_NUMBERS))
    return await originalRun(self, *args, **kwargs)


Agent._run = countedRun

originalRunAndSave = Agent._runAndSave


async def signalledRunAndSave(self, *args, **kwargs):
    """Run and save as the agent does, then write the turn to
    saved.jsonl: its chat history is saved, and the next message may
    load it."""
    try:
        return await originalRunAndSave(self, *args, **kwargs)
    finally:
        appendLine(SAVED_PATH, {"t": time.time(), "turn": TURN.get()})


Agent._runAndSave = signalledRunAndSave

# Each call under way: its node and turn, by run id.
CALL_NODES: dict = {}
originalStart = UsageLog.on_chat_model_start
originalEnd = UsageLog.on_llm_end


async def startCall(self, serialized, messages, *, runId=None, **kwargs):
    """Keep the call's node and turn, then start it as the log does."""
    runId = kwargs.pop("run_id", runId)
    metadata = kwargs.get("metadata") or {}
    CALL_NODES[runId] = (metadata.get("langgraph_node"), TURN.get())
    await originalStart(self, serialized, messages, run_id=runId, **kwargs)


async def endCall(self, response, *, runId=None, **kwargs):
    """Write the call's tokens with its node and turn, then end it as
    the log does."""
    runId = kwargs.pop("run_id", runId)
    node, turn = CALL_NODES.pop(runId, (None, None))
    call = self.models.get(runId)
    if call is not None:
        provider, model, started = call
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    appendLine(CALLS_PATH, {
                        "t": time.time(),
                        "turn": turn,
                        "node": node,
                        **usageOf(provider, model, usage),
                        "seconds": round(time.perf_counter() - started, 3),
                    })
    await originalEnd(self, response, run_id=runId, **kwargs)


UsageLog.on_chat_model_start = startCall
UsageLog.on_llm_end = endCall

originalSearch = chatModelNode.searchRag


async def loggedSearch(projectId: str, ragId: str, query: str) -> dict:
    """Search as the node would, and write the query and records."""
    started = time.time()
    found = await originalSearch(projectId, ragId, query)
    appendLine(SEARCHES_PATH, {
        "t": started,
        "turn": TURN.get(),
        "node": currentNode(),
        "seconds": round(time.time() - started, 3),
        "query": query,
        "matches": [
            {
                "rank": rank,
                "fileName": match.get("fileName"),
                "chunk": match.get("chunk"),
                "score": match.get("score"),
                "text": match.get("text"),
            }
            for rank, match in enumerate(found.get("matches", []), 1)
        ],
        "error": found.get("error"),
    })
    return found


chatModelNode.searchRag = loggedSearch

originalGetIndex = PineconeAdapter.getIndex


async def usageLoggedIndex(self):
    """The index, its `search` wrapped to write Pinecone's usage."""
    index = await originalGetIndex(self)
    if getattr(index, "usageLogged", False):
        return index
    indexSearch = index.search

    async def search(**options):
        response = await indexSearch(**options)
        usage = getattr(response, "usage", None)
        appendLine(PINECONE_PATH, {
            "t": time.time(),
            "query": (options.get("inputs") or {}).get("text"),
            "topK": options.get("top_k"),
            "readUnits": getattr(usage, "read_units", None),
            "embedTokens": getattr(usage, "embed_total_tokens", None),
            "rerankUnits": getattr(usage, "rerank_units", None),
        })
        return response

    index.search = search
    index.usageLogged = True
    return index


PineconeAdapter.getIndex = usageLoggedIndex

LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "plain": {
            "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "plain",
            "stream": "ext://sys.stdout",
        }
    },
    "root": {"level": "INFO", "handlers": ["console"]},
}

from main import app  # noqa: E402

uvicorn.run(app, host="127.0.0.1", port=PORT, log_config=LOG_CONFIG)
