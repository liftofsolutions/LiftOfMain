"""Agents: configured by a member of their project, and asked by anyone.

    await configureRag(accountUuid, projectId, agentId, ragId)
    await buildObjectiveContext(
        accountUuid, projectId, agentId,
        {"secondaryObjective": "Offer Care+ with every device."},
    )
    await queryAgent(projectId, agentId, "Do you deliver to Pune?")
    await warmUpAgent(agentId)    # {"agentId": ..., "status": "creating"}

An agent's record is made by the platform, not here. Configuring it is
for a member of its project, as `checkAccess` checks it for the rag
endpoints: the account must exist, the project must be valid, and the
account must be a member of it.

* `configureRag` gives an agent its knowledge base: a rag of the
  project, ready, in the agent's own record - `rag_enabled`, `rag_id` -
  so other agents of its template keep theirs. The agent, if kept in
  this process, is dropped, to be destroyed, so it is built afresh on
  its next query, its nodes with `rag_search` searching that rag.
* `buildObjectiveContext` builds a helper context for each objective
  besides answering the agent is given, of OBJECTIVE_KINDS: a secondary
  one, a market research one. For each, at once, a chat model node of
  CONTEXT_NODE searches the agent's rag as often as it needs, and writes
  what serves the objective - the facts and figures it touches, and when
  and how to pursue it - in CONTEXT_CONFIG's `max_tokens` at most. They
  are saved in the agent's record, in OBJECTIVE_CONTEXT, in place of any
  it had, and handed back; the agent, if kept, is dropped, so it is
  built afresh, its chat models told of them after their prompts. An
  agent with no rag has nothing to build them from: a conflict.

Records are read from Firestore itself, not the cache, as they are about
to be changed, and saved to both: see `agentStore`.

Anyone may ask an agent: no account is checked, nor the project's own
record - only that the agent is of the project named, which the
`AgentManager` checks as it hands the agent over, building it first if
it is not kept. A message may name its conversation by a `convoId`, and
the agent keeps the conversation's chat history between its answers;
one that names none is of no conversation. An agent the project does not
have is answered as not found, one that cannot run - paused, say - as a
conflict.

Anyone may warm an agent up too, by its id alone, `warmUpAgent`, so it
is built before its first message: `available` if this process keeps
it, `creating` if it starts building it, in the background.

A provider - WhatsApp, LINE - reaches an agent at its query URL too,
naming itself: `receiveProviderEvent` takes its event, answered in the
background and sent back by the agent's io node of it, as
`providerEvents` does. An agent with no enabled trigger of the provider,
or none at all, is PAGE_NOT_FOUND; a call that fails the node's check,
forbidden. A provider's check of the webhook is answered by another
server.

Errors are returned, never raised: `{"error": message, "errorKind":
kind}`, logged, with `errorKind` one of the `ERROR_*` constants for the
route to turn into a status code.
"""

import asyncio
import logging

from langchain_core.messages import HumanMessage

from agents import agentStore
from agents.agent import (
    AGENT_STATUS_ACTIVE,
    AgentNotFoundError,
    AgentNotRunnableError,
)
from agents import providerEvents
from agents.agentManager import getAgentManager
from agents.agentStore import AGENTS
from agents.nodes import OpenAIChatNode
from agents.nodes.promptTemplate import OBJECTIVE_CONTEXT, OBJECTIVE_KINDS
from documentProcessing import service as ragService
from documentProcessing import utilities
from documentProcessing.ragStrategy import RAG_STATUS_READY
from LLM.agentChatModel import getSystemPrompt

LOGGER = logging.getLogger(__name__)

# The error kinds the route turns into status codes; the first two are
# also those `checkAccess` reports.
ERROR_NOT_FOUND = ragService.ERROR_NOT_FOUND
ERROR_FORBIDDEN = ragService.ERROR_FORBIDDEN
ERROR_CONFLICT = "conflict"

# The chat model node that builds an objective's helper context from the
# agent's rag, its prompt CONTEXT_ROLE's in `systemPrompt.json`, and its
# config: a gpt-6 model calls tools only at reasoning "none"; a context
# is 500 tokens at most, so two stay within 1,000.
CONTEXT_NODE = OpenAIChatNode
CONTEXT_ROLE = "objectiveContext"
CONTEXT_CONFIG = {
    "model": "gpt-6-luna",
    "reasoning_effort": "none",
    "max_tokens": 500,
}


def errorResult(errorKind: str, message: str) -> dict:
    """An error to hand back to the route, logged first."""
    LOGGER.error(message)
    return {"error": message, "errorKind": errorKind}


async def fetchProjectAgent(projectId: str, agentId: str) -> dict | None:
    """The record of the agent `agentId` of `projectId`, from Firestore
    itself; None if the project has no such agent, or it was deleted."""
    agent = await agentStore.fetchStored(AGENTS, agentId)
    if (
        agent is None
        or agent.get("project_id") != projectId
        or agent.get("deleted_at") is not None
    ):
        return None
    return agent


async def configureRag(
    accountUuid: str, projectId: str, agentId: str, ragId: str
) -> dict:
    """Give the agent `agentId` the rag `ragId` as its knowledge base,
    for `accountUuid`, a member of `projectId`: a rag of the project,
    ready. The agent, if kept, is dropped, to be built afresh with it."""
    denied = await ragService.checkAccess(accountUuid, projectId)
    if denied is not None:
        return denied
    agent = await fetchProjectAgent(projectId, agentId)
    if agent is None:
        return errorResult(
            ERROR_NOT_FOUND, f"Project {projectId!r} has no agent {agentId!r}."
        )
    rag = await ragService.fetchProjectRecord(
        utilities.RAGS, projectId, ragId
    )
    if rag is None:
        return errorResult(
            ERROR_NOT_FOUND, f"Project {projectId!r} has no rag {ragId!r}."
        )
    if rag.get("status") != RAG_STATUS_READY:
        return errorResult(
            ERROR_CONFLICT,
            f"Rag {ragId!r} is {rag.get('status')}; only a ready rag can be "
            "an agent's.",
        )
    agent = {
        **agent,
        "rag_enabled": True,
        "rag_id": ragId,
        "updated_at": ragService.utcNow(),
    }
    await agentStore.saveRecords([(AGENTS, agent)])
    wasKept = getAgentManager().dropAgent(agentId)
    LOGGER.info(
        "Gave agent %s rag %s; it was %s.",
        agentId,
        ragId,
        "kept, and is dropped" if wasKept else "not kept",
    )
    return {"agentId": agentId, "ragId": ragId}


async def buildObjectiveContext(
    accountUuid: str,
    projectId: str,
    agentId: str,
    objectives: dict[str, str],
) -> dict:
    """The helper context of each of `objectives` - its text, by its kind
    of OBJECTIVE_KINDS - of the agent `agentId`, built from its rag, for
    `accountUuid`, a member of `projectId`: saved in the agent's record,
    in place of any it had, and handed back. The agent, if kept, is
    dropped, to be built afresh, its chat models told of them."""
    denied = await ragService.checkAccess(accountUuid, projectId)
    if denied is not None:
        return denied
    agent = await fetchProjectAgent(projectId, agentId)
    if agent is None:
        return errorResult(
            ERROR_NOT_FOUND, f"Project {projectId!r} has no agent {agentId!r}."
        )
    if not (agent.get("rag_enabled") and agent.get("rag_id")):
        return errorResult(
            ERROR_CONFLICT,
            f"Agent {agentId!r} has no rag to build its objective context "
            "from; give it one first.",
        )
    contexts = await asyncio.gather(
        *(
            contextOf(projectId, agent, kind, objective)
            for kind, objective in objectives.items()
        )
    )
    objectiveContext = {
        kind: {"objective": objective, "context": context}
        for (kind, objective), context in zip(
            objectives.items(), contexts, strict=True
        )
    }
    agent = {
        **agent,
        OBJECTIVE_CONTEXT: objectiveContext,
        "updated_at": ragService.utcNow(),
    }
    await agentStore.saveRecords([(AGENTS, agent)])
    wasKept = getAgentManager().dropAgent(agentId)
    LOGGER.info(
        "Built the objective context of agent %s; it was %s: %s",
        agentId,
        "kept, and is dropped" if wasKept else "not kept",
        objectiveContext,
    )
    return {"agentId": agentId, **objectiveContext}


async def contextOf(
    projectId: str, agent: dict, kind: str, objective: str
) -> str:
    """The helper context of `objective`, of `kind`, for `agent`: what a
    chat model node of CONTEXT_NODE writes, searching the agent's rag as
    it needs - reserved for it alone, and released once it has answered.
    """
    nodeManager = getAgentManager().nodeManager
    node = nodeManager.reserveNode(
        CONTEXT_NODE.handler,
        nodeId=f"{agent['_id']}:{kind}",
        name=kind,
        config={
            **CONTEXT_CONFIG,
            "system_prompt": getSystemPrompt(
                CONTEXT_ROLE, CONTEXT_NODE.provider, CONTEXT_CONFIG["model"]
            ),
            "rag": {"project_id": projectId, "rag_id": agent["rag_id"]},
        },
    )
    asked = HumanMessage(f"{OBJECTIVE_KINDS[kind]}: {objective}")
    try:
        answered = await node({"messages": [asked]})
    finally:
        nodeManager.releaseNode(node)
    return answered["answer"].strip()


async def queryAgent(
    projectId: str, agentId: str, message: str, convoId: str | None = None
) -> dict:
    """The agent's answer to `message`, in the conversation `convoId` if
    one is named, and that id, for anyone who asks."""
    try:
        reply = await getAgentManager().query(
            projectId, agentId, message, convoId
        )
    except AgentNotFoundError as error:
        return errorResult(ERROR_NOT_FOUND, str(error))
    except AgentNotRunnableError as error:
        return errorResult(ERROR_CONFLICT, str(error))
    return {
        "agentId": agentId,
        "convoId": reply.convoId,
        "answer": reply.answer,
    }


async def warmUpAgent(agentId: str) -> dict:
    """Have the agent `agentId` ready to answer, for anyone who asks, by
    its id alone: its project is read from its record, cached. The agent
    is available if this process keeps it, busy or not, or else being
    created, in the background - see `AgentManager.warmUp`. A missing or
    deleted agent is not found; one that is not active cannot run, a
    conflict, and nothing is built for it."""
    record = await agentStore.fetchAgent(agentId)
    if record is None or record.get("deleted_at") is not None:
        return errorResult(ERROR_NOT_FOUND, f"There is no agent {agentId!r}.")
    status = record.get("status")
    if status != AGENT_STATUS_ACTIVE:
        return errorResult(
            ERROR_CONFLICT,
            f"Agent {agentId!r} is {status}; only an active agent runs.",
        )
    projectId = record["project_id"]
    try:
        warmed = getAgentManager().warmUp(projectId, agentId)
    except AgentNotFoundError as error:
        return errorResult(ERROR_NOT_FOUND, str(error))
    LOGGER.info(
        "Warmed up agent %s of project %s: %s.", agentId, projectId, warmed
    )
    return {"agentId": agentId, "status": warmed}


def providerErrorOf(error: Exception) -> dict:
    """The error a provider's call is answered with: the page not found,
    for anything missing, so nothing tells an agent with no trigger from
    no agent; a conflict for an agent that cannot run; forbidden for a
    call that is not the provider's."""
    if isinstance(
        error, (providerEvents.PageNotFoundError, AgentNotFoundError)
    ):
        LOGGER.info("Provider call not found: %s", error)
        return errorResult(ERROR_NOT_FOUND, providerEvents.PAGE_NOT_FOUND)
    if isinstance(error, AgentNotRunnableError):
        return errorResult(ERROR_CONFLICT, str(error))
    return errorResult(ERROR_FORBIDDEN, str(error))


async def receiveProviderEvent(
    projectId: str,
    agentId: str,
    provider: str,
    body: bytes,
    headers: dict,
) -> dict:
    """Take `provider`'s event for the agent: how many messages it holds,
    which the agent answers in the background, sent back by its io node
    of `provider`."""
    try:
        count = await providerEvents.receiveEvent(
            projectId, agentId, provider, body, headers
        )
    except (
        providerEvents.PageNotFoundError,
        providerEvents.NotFromProviderError,
        AgentNotFoundError,
        AgentNotRunnableError,
    ) as error:
        return providerErrorOf(error)
    return {"status": "accepted", "messages": count}
