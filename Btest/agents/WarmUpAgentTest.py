"""Btest for warming an agent up - `AgentManager.warmUp` and the
service's `warmUpAgent` - and for what makes a busy agent available: one
kept agent answering queries at once, each run its own.

1. Warm-ups: an agent not kept is created in the background, and kept
   once built, its nodes reserved; a kept agent is available, and
   nothing is built; warm-ups and a query at once share the one load; a
   busy agent - a query running - is available, and no second agent is
   built; a load that fails is logged and forgotten, so the next warm-up
   tries again.
2. Runs at once: two queries in flight together on the one agent, in two
   conversations, each read only their own message and chat history,
   and save only their own.
3. Service: anyone warms an agent up by its id alone, its project read
   from its record, and the answer fits the route's response model; a
   missing or deleted agent is not found, one not active a conflict, and
   nothing is built for either.

    uv run pytest Btest/agents/WarmUpAgentTest.py -q
"""

import asyncio
import logging

import pytest

# The fakes and fixtures the agent manager's Btest has: `memoryDb`,
# `firestore`, `builtModels`, `agentManager`, `scriptedManager` and
# `serviceManager` are fixtures of this module too, as imported.
from AgentManagerTest import (  # noqa: F401
    AGENT_ID,
    ANSWER,
    CONVO_ID,
    DELETED_AT,
    MISSING_ID,
    PROJECT_ID,
    QUESTION,
    agentManager,
    buildAgent,
    buildScriptedNode,
    builtModels,
    contentsOf,
    firestore,
    memoryDb,
    putScriptedTemplate,
    runWithin,
    scriptedManager,
    serviceManager,
    storedChatHistory,
)

from agents import service
from agents.agentManager import AGENT_AVAILABLE, AGENT_CREATING, AgentManager
from agents.agentStore import AGENT_TEMPLATES, AGENTS, NODE_TYPES
from agents.model import WarmUpAgentResponse

OTHER_CONVO_ID = "2f9d4c1b-7e3a-4b6d-8a5c-1d0e9f3b2a47"
OTHER_QUESTION = "Do you open on Sundays?"


async def loadsEnded(agentManager: AgentManager) -> None:
    """Wait until every load under way has ended, built or failed, and
    been forgotten."""
    loads = list(agentManager.loading.values())
    if loads:
        await asyncio.wait(loads)
    await asyncio.sleep(0)


async def untilCalled(model, times: int) -> None:
    """Wait until `model` has been called `times` times in all."""
    while len(model.received) < times:
        await asyncio.sleep(0)


class TestWarmUp:
    """An agent warmed up: created if not kept, available if kept."""

    def testAnAgentNotKeptIsCreatedInTheBackground(
        self, agentManager, builtModels
    ):
        async def warmUpAndWait() -> tuple[str, dict]:
            status = agentManager.warmUp(PROJECT_ID, AGENT_ID)
            keptAtOnce = dict(agentManager.agents)
            await loadsEnded(agentManager)
            return status, keptAtOnce

        status, keptAtOnce = asyncio.run(warmUpAndWait())

        assert status == "creating"
        assert keptAtOnce == {}
        [agent] = agentManager.agents.values()
        assert agent.agentId == AGENT_ID
        assert agentManager.nodeManager.reservedNodes == set(agent.nodes)
        assert agentManager.loading == {}
        assert len(builtModels) == 1

    def testAKeptAgentIsAvailableAndNothingIsBuilt(
        self, agentManager, builtModels
    ):
        asyncio.run(agentManager.query(PROJECT_ID, AGENT_ID, QUESTION))

        status = agentManager.warmUp(PROJECT_ID, AGENT_ID)

        assert status == "available"
        assert agentManager.loading == {}
        assert len(builtModels) == 1

    def testWarmUpsAndAQueryAtOnceShareOneLoad(
        self, agentManager, builtModels, firestore
    ):
        async def allAtOnce() -> tuple[list[str], object]:
            statuses = [
                agentManager.warmUp(PROJECT_ID, AGENT_ID) for _ in range(3)
            ]
            reply = await agentManager.query(PROJECT_ID, AGENT_ID, QUESTION)
            return statuses, reply

        statuses, reply = asyncio.run(allAtOnce())

        assert statuses == ["creating"] * 3
        assert reply.answer == ANSWER
        assert len(builtModels) == 1
        assert firestore.reads.count((AGENTS, AGENT_ID)) == 1

    def testABusyAgentIsAvailableAndNoSecondIsBuilt(
        self, agentManager, builtModels
    ):
        asyncio.run(agentManager.query(PROJECT_ID, AGENT_ID, QUESTION))
        [model] = builtModels

        async def warmUpWhileBusy() -> tuple[int, str, object]:
            model.gate = asyncio.Event()
            query = asyncio.create_task(
                agentManager.query(PROJECT_ID, AGENT_ID, "And?")
            )
            await untilCalled(model, 2)
            [agent] = agentManager.agents.values()
            runsInFlight = len(agent.runs)
            status = agentManager.warmUp(PROJECT_ID, AGENT_ID)
            model.gate.set()
            return runsInFlight, status, await query

        runsInFlight, status, reply = runWithin(warmUpWhileBusy())

        assert runsInFlight == 1
        assert status == "available"
        assert reply.answer == ANSWER
        assert len(builtModels) == 1
        assert agentManager.loading == {}

    def testALoadThatFailsIsLoggedAndTriedAgain(
        self, agentManager, firestore, caplog
    ):
        firestore.put(AGENTS, buildAgent(status="paused"))

        async def warmUpTwice() -> tuple[str, bool, str, bool]:
            first = agentManager.warmUp(PROJECT_ID, AGENT_ID)
            await loadsEnded(agentManager)
            forgotten = agentManager.loading == {}
            second = agentManager.warmUp(PROJECT_ID, AGENT_ID)
            startedAgain = len(agentManager.loading) == 1
            await loadsEnded(agentManager)
            return first, forgotten, second, startedAgain

        with caplog.at_level(logging.WARNING, logger="agents.agentManager"):
            first, forgotten, second, startedAgain = asyncio.run(
                warmUpTwice()
            )

        assert (first, second) == ("creating", "creating")
        assert forgotten and startedAgain
        assert agentManager.agents == {}
        failure = f"Loading agent {AGENT_ID} of project {PROJECT_ID} failed"
        assert caplog.text.count(failure) == 2
        assert "is paused" in caplog.text

    def testTheStatusesAreTheResponsesOwn(self):
        assert (AGENT_AVAILABLE, AGENT_CREATING) == ("available", "creating")


class TestRunsAtOnce:
    """One kept agent, answering two conversations at once."""

    def testTwoConvosAtOnceKeepTheirOwnMessagesAndHistories(
        self, scriptedManager, firestore, builtModels
    ):
        putScriptedTemplate(
            firestore, buildScriptedNode("notes", count=["questions"])
        )
        asyncio.run(scriptedManager.getAgent(PROJECT_ID, AGENT_ID))
        [model] = builtModels

        async def bothAtOnce() -> tuple[int, list]:
            model.gate = asyncio.Event()
            queries = [
                asyncio.create_task(
                    scriptedManager.query(
                        PROJECT_ID, AGENT_ID, message, convoId
                    )
                )
                for message, convoId in (
                    (QUESTION, CONVO_ID),
                    (OTHER_QUESTION, OTHER_CONVO_ID),
                )
            ]
            await untilCalled(model, 2)
            [agent] = scriptedManager.agents.values()
            runsInFlight = len(agent.runs)
            model.gate.set()
            return runsInFlight, await asyncio.gather(*queries)

        runsInFlight, replies = runWithin(bothAtOnce())

        assert runsInFlight == 2
        assert [reply.convoId for reply in replies] == [
            CONVO_ID,
            OTHER_CONVO_ID,
        ]
        asked = sorted(
            tuple(
                content
                for content in contentsOf(sent)
                if content in (QUESTION, OTHER_QUESTION)
            )
            for sent in model.received
        )
        assert asked == sorted([(QUESTION,), (OTHER_QUESTION,)])
        [notes, _] = scriptedManager.agents[AGENT_ID].nodes
        assert sorted(state["inputMessage"] for state in notes.seen) == sorted(
            [QUESTION, OTHER_QUESTION]
        )
        assert [state["chatHistory"] for state in notes.seen] == [{}, {}]
        for convoId in (CONVO_ID, OTHER_CONVO_ID):
            record = storedChatHistory(firestore, convoId)
            assert record["chat_history"] == {"questions": 1}


class TestService:
    """Warm-ups through the service: by the agent's id alone."""

    def testAnyoneWarmsAnAgentUpByItsIdAlone(self, serviceManager, firestore):
        async def warmUpTwice() -> tuple[dict, dict]:
            first = await service.warmUpAgent(AGENT_ID)
            await loadsEnded(serviceManager)
            second = await service.warmUpAgent(AGENT_ID)
            return first, second

        first, second = asyncio.run(warmUpTwice())

        assert WarmUpAgentResponse(**first) == WarmUpAgentResponse(
            agentId=AGENT_ID, status="creating"
        )
        assert WarmUpAgentResponse(**second) == WarmUpAgentResponse(
            agentId=AGENT_ID, status="available"
        )
        [agent] = serviceManager.agents.values()
        assert agent.projectId == PROJECT_ID
        readCollections = {collection for collection, _ in firestore.reads}
        assert readCollections == {AGENTS, AGENT_TEMPLATES, NODE_TYPES}
        assert firestore.reads.count((AGENTS, AGENT_ID)) == 1

    @pytest.mark.parametrize(
        "agentId, agentChanges, errorKind",
        [
            (MISSING_ID, {}, "notFound"),
            (AGENT_ID, {"deleted_at": DELETED_AT}, "notFound"),
            (AGENT_ID, {"status": "paused"}, "conflict"),
        ],
        ids=["missing", "deleted", "paused"],
    )
    def testAgentErrorsComeBackAsErrorKindsAndBuildNothing(
        self,
        serviceManager,
        firestore,
        builtModels,
        agentId,
        agentChanges,
        errorKind,
    ):
        firestore.put(AGENTS, buildAgent(**agentChanges))

        result = asyncio.run(service.warmUpAgent(agentId))

        assert result["errorKind"] == errorKind
        assert agentId in result["error"]
        assert serviceManager.agents == {}
        assert serviceManager.loading == {}
        assert builtModels == []
