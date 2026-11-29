"""The records an agent is built from, and the chat history of its
conversations: Firestore, cached in memoryDb.

    agent = await fetchAgent(agentId)
    template = await fetchTemplate(agent["template_id"])
    nodeType = await fetchNodeType(node["node_type_id"])
    chatHistory = await fetchChatHistory(agentId, convoId)
    await saveChatHistory(agentId, projectId, convoId, chatHistory)
    await saveKnowledgeGaps(agentId, projectId, convoId, gaps)
    template = await fetchStored(AGENT_TEMPLATES, templateId)
    await saveRecords([(AGENT_TEMPLATES, template), (AGENTS, agent)])

The `agents`, `agent_templates` and `node_types` collections of
`db/agent-schema`, read through `documentProcessing.utilities`: from the
cache if there, else from Firestore, which holds the record of truth, and
then cached. Each collection has its own cache in memoryDb, of at most
CACHE_MAX_RECORDS records, the least recently used dropped first; they
are registered when this module is imported.

A cached record is not read from Firestore again until it is dropped. A
record is handed out as it is cached, so it is read, never changed.
A record about to be changed is read with `fetchStored`, from Firestore
itself, and saved with `saveRecords`: to Firestore, all of them or
none, then to the cache, so this process reads them as saved.

A conversation's chat history is an `agent_memory` record: whatever the
agent's nodes keep of it, a plain dict, read as the records above are,
and saved after every answer the agent gives in the conversation - to
its cache first, of at most MEMORY_CACHE_MAX_RECORDS conversations, so
the conversation's next query reads it from memoryDb at once, even while
Firestore is being written; then to Firestore. A write Firestore refuses
leaves the cache a turn ahead of it, until the next save writes the
whole history again.

What a conversation showed the business's information lacks - its
knowledge gaps, each the `question` asked and `what_to_add` - is kept
under the agent, in a document of its `conversations`, by the
conversation's id: `agents/{agentId}/conversations/{convoId}`. Each
save merges its gaps into `knowledge_gaps`, each under an id of its
own, so nothing is read first, and nothing saved before is lost.
Never cached: the business reads them, not the agent.
"""

import uuid
from datetime import datetime, timezone

from DbAdapters import Document, setOperation
from DbAdapters.memoryDb import EVICTION_LRU, CollectionConfig, getMemoryDb
from documentProcessing import utilities

AGENTS = "agents"
AGENT_TEMPLATES = "agent_templates"
NODE_TYPES = "node_types"
CACHED_COLLECTIONS = (AGENTS, AGENT_TEMPLATES, NODE_TYPES)
# A project's keys, read as stored, never cached.
CREDENTIALS = "credentials"
AGENT_MEMORY = "agent_memory"
# The subcollection of an agent's conversations, under its record.
CONVERSATIONS = "conversations"

# Records each collection's cache keeps before it drops the least used.
CACHE_MAX_RECORDS = 100
CACHE_CONFIG = CollectionConfig(
    evictionPolicy=EVICTION_LRU, maxRecords=CACHE_MAX_RECORDS
)
# Conversations whose chat history is cached before the least recently
# used is dropped: more than agents, as an agent has many conversations.
MEMORY_CACHE_MAX_RECORDS = 2000
MEMORY_CACHE_CONFIG = CollectionConfig(
    evictionPolicy=EVICTION_LRU, maxRecords=MEMORY_CACHE_MAX_RECORDS
)


def registerCaches() -> None:
    """Give each collection its own cache in memoryDb."""
    memoryDb = getMemoryDb()
    for collection in CACHED_COLLECTIONS:
        memoryDb.createCollection(collection, CACHE_CONFIG)
    memoryDb.createCollection(AGENT_MEMORY, MEMORY_CACHE_CONFIG)


async def fetchAgent(agentId: str) -> dict | None:
    """The agent's record."""
    return await utilities.fetchRecord(AGENTS, agentId)


async def fetchTemplate(templateId: str) -> dict | None:
    """The agent template's record, its nodes and triggers in it."""
    return await utilities.fetchRecord(AGENT_TEMPLATES, templateId)


async def fetchNodeType(nodeTypeId: str) -> dict | None:
    """The node type's record."""
    return await utilities.fetchRecord(NODE_TYPES, nodeTypeId)


async def fetchStored(collection: str, recordId: str) -> dict | None:
    """The record as Firestore holds it now, not as it is cached: one
    about to be changed."""
    stored = await utilities.getFirestoreAdapter().fetchDocument(
        collection, recordId
    )
    return None if stored is None else stored.data


async def saveRecords(records: list[tuple[str, dict]]) -> None:
    """Save `records`, each under its `_id`, with its collection: to
    Firestore, all of them or none, then to the cache.

    The cache is written last, so it never holds what Firestore does not.
    """
    await utilities.getFirestoreAdapter().applyAtomically(
        [
            setOperation(collection, Document(record["_id"], record))
            for collection, record in records
        ]
    )
    for collection, record in records:
        getMemoryDb().addRecord(collection, record["_id"], record)


def chatHistoryIdOf(agentId: str, convoId: str) -> str:
    """The id of a conversation's chat history record: the agent's and the
    conversation's, so a conversation is of one agent alone."""
    return f"{agentId}_{convoId}"


async def fetchChatHistory(agentId: str, convoId: str) -> dict | None:
    """The chat history of the agent's conversation `convoId`, as it is
    cached; None before the conversation's first answer."""
    record = await utilities.fetchRecord(
        AGENT_MEMORY, chatHistoryIdOf(agentId, convoId)
    )
    return None if record is None else record["chat_history"]


async def saveChatHistory(
    agentId: str, projectId: str, convoId: str, chatHistory: dict
) -> None:
    """Save `chatHistory` as the agent's conversation `convoId`'s: to the
    cache first, so the next query finds it there at once, without
    waiting on Firestore, then to Firestore.

    Raises:
        Exception: Whatever Firestore raises; the cache keeps the history
            all the same, and the next save writes it whole.
    """
    chatHistoryId = chatHistoryIdOf(agentId, convoId)
    record = {
        "agent_id": agentId,
        "project_id": projectId,
        "convo_id": convoId,
        "chat_history": chatHistory,
        "updated_at": datetime.now(timezone.utc),
    }
    getMemoryDb().addRecord(AGENT_MEMORY, chatHistoryId, record)
    await utilities.getFirestoreAdapter().upsertDocument(
        AGENT_MEMORY, Document(chatHistoryId, record)
    )


def conversationsOf(agentId: str) -> str:
    """The path of the agent's `conversations`, under its record."""
    return f"{AGENTS}/{agentId}/{CONVERSATIONS}"


async def saveKnowledgeGaps(
    agentId: str, projectId: str, convoId: str, gaps: list[dict]
) -> None:
    """Merge `gaps` - each a `question` and `what_to_add` - into the
    agent's conversation `convoId`'s, in Firestore, each under an id
    of its own, with when it was found.

    Raises:
        Exception: Whatever Firestore raises; the gaps are not kept.
    """
    now = datetime.now(timezone.utc)
    record = {
        "agent_id": agentId,
        "project_id": projectId,
        "convo_id": convoId,
        "knowledge_gaps": {
            str(uuid.uuid4()): {**gap, "created_at": now} for gap in gaps
        },
        "updated_at": now,
    }
    await utilities.getFirestoreAdapter().upsertDocument(
        conversationsOf(agentId), Document(convoId, record), merge=True
    )


registerCaches()
