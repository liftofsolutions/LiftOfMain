"""Btest for `agents.nodes.knowledgeGapNode` - what the business's
information lacked to answer a turn - and the agent saving what it finds.

1. The node: its model reads its prompt - the `knowledgeGap` role's, or
   the config's, a base prompt the agent's details fill in, never the
   agent's objectives besides answering - then the turn: its last five
   turns before it, the customer's message and the answer given, never
   what the rag's searches found. Each gap comes back as its `question`
   and `what_to_add`; none, when the information held all that was
   asked; a check that fails is logged, and has none.
2. The agent: the reply goes out before the gaps are looked for. They
   are saved under the agent, in the conversation's document -
   `agents/{agentId}/conversations/{convoId}` - each run's merged in
   beside those before. A turn with none, or a query of no conversation,
   saves none; gaps Firestore refuses are logged, and the chat history
   is saved all the same.

Every model is a `GapModel`, which answers a plain call with ANSWER and
a call for gaps as its test says; Firestore is `AgentManagerTest`'s
`FakeFirestore`.

    uv run pytest Btest/agents -q
"""

import asyncio
import logging

import pytest

# The fakes and fixtures the agent manager's Btest has: `memoryDb` and
# `firestore` are fixtures of this module too, as imported.
from AgentManagerTest import (  # noqa: F401
    AGENT_ID,
    CONVO_ID,
    PROJECT_ID,
    FakeFirestore,
    RecordingNodeManager,
    SettlingAgentManager,
    buildReplyNode,
    buildTemplate,
    chatHistoryIdOf,
    firestore,
    lineOf,
    memoryDb,
    runWithin,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agents import agentStore
from agents.agentManager import AgentManager
from agents.agentStore import (
    AGENT_MEMORY,
    AGENT_TEMPLATES,
    NODE_TYPES,
    conversationsOf,
)
from agents.nodeManager import NodeManager
from agents.nodes import NODE_CLASSES
from agents.nodes.chatModelNode import RAG_TOOL_NAME
from agents.nodes.knowledgeGapNode import (
    KNOWLEDGE_GAPS,
    KnowledgeGapNode,
    turnOf,
)
from config import ServerConfig
from LLM import agentChatModel
from LLM.agentChatModel import getSystemPrompt

GAP_TYPE_ID = "c4e8a1f2-7b3d-4f96-8a05-2d9e6b1c3f74"
GAP_NODE_ID = "e1b7c3a9-5d2f-4e80-9b46-8f0a2c6d4e15"
QUESTION = "What time is check-in, and can kids join the trek?"
GUARD_SEARCH = "check-in time and kids on the trek"
GUARD_FOUND = "Day 1 begins with lunch at the campsite."
SUPPORT_SEARCH = "children trek age"
SUPPORT_FOUND = "Children aged 6-12 pay 1,499 for the Standard package."
ANSWER = "Kids from 6 can join; I'm not sure of the check-in time."
CHECK_IN_GAP = (
    "What time is check-in?",
    "The check-in and check-out times for each package.",
)
TREK_GAP = (
    "Can children join the guided trek?",
    "The youngest age, and the fitness needed, for the guided trek.",
)


class ShapedGaps:
    """A `GapModel` asked to answer in a shape: the gaps of its model's
    test, in that shape - once the gate is set, if there is one - or the
    error it is set to raise."""

    def __init__(self, model: "GapModel", shape: type) -> None:
        self.model = model
        self.shape = shape

    async def ainvoke(self, messages: list):
        """Keep `messages`, and answer with the model's gaps."""
        self.model.received.append(list(messages))
        if self.model.gate is not None:
            await self.model.gate.wait()
        if self.model.error is not None:
            raise self.model.error
        return self.shape(
            gaps=[
                {"question": question, "whatToAdd": whatToAdd}
                for question, whatToAdd in self.model.gaps
            ]
        )


class GapModel:
    """Stands in for a provider's chat model: a plain call answers
    ANSWER; a call for gaps answers `gaps`, as `ShapedGaps` does. It
    keeps every list of messages it was sent."""

    def __init__(self) -> None:
        self.received: list[list] = []
        self.gaps: list[tuple[str, str]] = []
        self.error: Exception | None = None
        self.gate: asyncio.Event | None = None

    async def ainvoke(self, messages: list) -> AIMessage:
        """Keep `messages`, and answer ANSWER."""
        self.received.append(list(messages))
        return AIMessage(ANSWER)

    def with_structured_output(self, shape: type) -> ShapedGaps:
        return ShapedGaps(self, shape)


@pytest.fixture
def gapModels(monkeypatch) -> list[GapModel]:
    """Every chat model the nodes build, a `GapModel`, in order; the
    platform's keys are test ones."""
    models = []

    def buildGapModel(model: str, **settings) -> GapModel:
        gapModel = GapModel()
        models.append(gapModel)
        return gapModel

    serverConfig = ServerConfig(llmApiKeys={"openai": "platform-test-key"})
    monkeypatch.setattr(
        agentChatModel, "getServerConfig", lambda: serverConfig
    )
    monkeypatch.setattr(agentChatModel, "init_chat_model", buildGapModel)
    return models


def searchOf(query: str, callId: str) -> AIMessage:
    """A model's search of the rag for `query`."""
    return AIMessage(
        "",
        tool_calls=[
            {"name": RAG_TOOL_NAME, "args": {"query": query}, "id": callId}
        ],
    )


def buildTurnState(**overrides) -> dict:
    """A turn answered: the guard's search and support's, and support's
    answer."""
    state = {
        "inputMessage": QUESTION,
        "messages": [
            HumanMessage(QUESTION),
            searchOf(GUARD_SEARCH, "guard-search"),
            ToolMessage(GUARD_FOUND, tool_call_id="guard-search"),
            AIMessage("Passed: check-in and kids on the trek."),
            searchOf(SUPPORT_SEARCH, "search-1"),
            ToolMessage(SUPPORT_FOUND, tool_call_id="search-1"),
            AIMessage(ANSWER),
        ],
        "answer": ANSWER,
    }
    state.update(overrides)
    return state


def reserveGapNode(**config) -> KnowledgeGapNode:
    """The knowledge gap node, reserved with `config` over its model."""
    return NodeManager().reserveNode(
        KnowledgeGapNode.handler,
        nodeId=GAP_NODE_ID,
        name="gaps",
        config={"model": "gpt-5.5", **config},
    )


class TestKnowledgeGapNode:
    def testItRunsAfterTheReplyAndIsReservable(self):
        assert KnowledgeGapNode.runsAfterReply
        assert NODE_CLASSES["openai_knowledge_gap"] is KnowledgeGapNode

    def testTheModelReadsItsPromptThenTheTurn(self, gapModels):
        node = reserveGapNode()
        state = buildTurnState()

        asyncio.run(node(state))

        [model] = gapModels
        defaultPrompt = getSystemPrompt("knowledgeGap", "openai", "gpt-5.5")
        assert model.received == [
            [SystemMessage(defaultPrompt), HumanMessage(turnOf(state))]
        ]
        assert turnOf(state) == (
            f"The customer's message:\n{QUESTION}\n\n"
            f"The answer the customer was given:\n{ANSWER}"
        )

    def testItReadsTheLastFiveTurnsBeforeTheTurnFirst(self):
        turns = [
            message
            for number in range(1, 8)
            for message in (
                {"role": "human", "text": f"Question {number}?"},
                {"role": "ai", "text": f"Answer {number}."},
            )
        ]
        state = buildTurnState(
            chatHistory={"summary": "An older summary.", "messages": turns}
        )

        turn = turnOf(state)

        recent = "\n".join(
            f"human: Question {number}?\nai: Answer {number}."
            for number in range(3, 8)
        )
        assert turn == (
            f"The conversation before this turn:\n{recent}\n\n"
            f"The customer's message:\n{QUESTION}\n\n"
            f"The answer the customer was given:\n{ANSWER}"
        )
        assert "Question 2?" not in turn
        assert "An older summary." not in turn

    def testItReadsNothingTheSearchesFound(self):
        turn = turnOf(buildTurnState())

        for found in (GUARD_FOUND, SUPPORT_FOUND):
            assert found not in turn

    def testItsPromptIsABasePromptTheAgentFillsIn(self, gapModels):
        node = reserveGapNode(
            system_prompt="List what {{businessName}}'s information lacks.",
            agent={"name": "Solvane agent", "businessName": "Solvane"},
        )

        assert node.systemPrompt == (
            "List what Solvane's information lacks.\n\n"
            "The business this chat is for:\n"
            "- Business: Solvane\n"
            "- Its agent: Solvane agent"
        )

    def testItIsToldWhatTheBusinessIsFromTheAgentsDetails(self, gapModels):
        details = {
            "name": "Solvane support agent",
            "description": "Answers customers about our smart home products.",
            "persona": "Sam, a support specialist",
            "businessName": "Solvane",
            "primaryObjective": "help customers with their devices",
            "serviceTone": "warm",
        }

        node = reserveGapNode(agent=details)

        defaultPrompt = getSystemPrompt("knowledgeGap", "openai", "gpt-5.5")
        assert node.systemPrompt == (
            f"{defaultPrompt}\n\n"
            "The business this chat is for:\n"
            "- Business: Solvane\n"
            "- Its agent: Solvane support agent\n"
            "- About it: Answers customers about our smart home products.\n"
            "- Its agent's main goal: help customers with their devices"
        )

    def testItIsNotToldTheAgentsObjectives(self, gapModels):
        objectiveContext = {
            "secondaryObjective": {
                "objective": "Offer Care+ with every device.",
                "context": "Care+ is USD 49 a year.",
            }
        }

        node = reserveGapNode(objective_context=objectiveContext)

        defaultPrompt = getSystemPrompt("knowledgeGap", "openai", "gpt-5.5")
        assert node.systemPrompt == defaultPrompt

    def testEachGapIsItsQuestionAndWhatToAdd(self, gapModels):
        node = reserveGapNode()
        [model] = gapModels
        model.gaps = [CHECK_IN_GAP, TREK_GAP, ("  ", "Nothing asked.")]

        update = asyncio.run(node(buildTurnState()))

        assert update == {
            KNOWLEDGE_GAPS: [
                {"question": question, "what_to_add": whatToAdd}
                for question, whatToAdd in (CHECK_IN_GAP, TREK_GAP)
            ]
        }

    def testNoGapsWhenTheInformationHeldAll(self, gapModels):
        node = reserveGapNode()

        assert asyncio.run(node(buildTurnState())) == {KNOWLEDGE_GAPS: []}

    def testAFailedCheckIsLoggedAndHasNoGaps(self, gapModels, caplog):
        node = reserveGapNode()
        gapModels[0].error = RuntimeError("model down")

        with caplog.at_level(logging.ERROR):
            update = asyncio.run(node(buildTurnState()))

        assert update == {KNOWLEDGE_GAPS: []}
        assert "could not look for knowledge gaps" in caplog.text


@pytest.fixture
def gapManager(firestore, gapModels) -> AgentManager:
    """A manager with no agent kept, whose agent's template runs its reply
    node, then the knowledge gap node; its queries end once their runs
    have."""
    firestore.put(
        NODE_TYPES,
        {
            "_id": GAP_TYPE_ID,
            "category": "chat_model",
            "handler": KnowledgeGapNode.handler,
            "name": "Knowledge gaps",
            "config": {"model": "gpt-5.5"},
            "is_active": True,
        },
    )
    gapNode = {
        "id": GAP_NODE_ID,
        "node_type_id": GAP_TYPE_ID,
        "name": "gaps",
        "config": {},
    }
    firestore.put(
        AGENT_TEMPLATES,
        buildTemplate(
            nodes=[buildReplyNode(), gapNode],
            edges=lineOf(buildReplyNode()["id"], GAP_NODE_ID),
        ),
    )
    return SettlingAgentManager(RecordingNodeManager())


def gapModelOf(agentManager: AgentManager) -> GapModel:
    """The model of the agent's knowledge gap node, built if the agent is
    not kept."""
    agent = asyncio.run(agentManager.getAgent(PROJECT_ID, AGENT_ID))
    [gapNode] = [
        node for node in agent.nodes if isinstance(node, KnowledgeGapNode)
    ]
    return gapNode.chatModel.llm


def ask(agentManager: AgentManager, convoId: str | None = CONVO_ID) -> str:
    """The agent's answer to QUESTION, in the conversation `convoId`."""
    reply = asyncio.run(
        agentManager.query(PROJECT_ID, AGENT_ID, QUESTION, convoId)
    )
    return reply.answer


def savedConversation(firestore: FakeFirestore) -> dict | None:
    """The conversation's document under the agent, if one is saved."""
    return firestore.records[conversationsOf(AGENT_ID)].get(CONVO_ID)


class TestSavedGaps:
    def testTheReplyGoesOutBeforeTheGapsAreLookedFor(
        self, gapManager, firestore
    ):
        # A manager whose query does not wait for its run to end, so the
        # reply comes back while the gaps are still being looked for.
        agentManager = AgentManager(RecordingNodeManager())

        async def replyThenGaps() -> tuple[str, dict | None]:
            agent = await agentManager.getAgent(PROJECT_ID, AGENT_ID)
            [gapNode] = [
                node
                for node in agent.nodes
                if isinstance(node, KnowledgeGapNode)
            ]
            gapModel = gapNode.chatModel.llm
            gapModel.gate = asyncio.Event()
            gapModel.gaps = [CHECK_IN_GAP]
            reply = await agentManager.query(
                PROJECT_ID, AGENT_ID, QUESTION, CONVO_ID
            )
            savedBefore = savedConversation(firestore)
            gapModel.gate.set()
            await agentManager.settle()
            return reply.answer, savedBefore

        answer, savedBefore = runWithin(replyThenGaps())

        assert answer == ANSWER
        assert savedBefore is None
        assert len(savedConversation(firestore)["knowledge_gaps"]) == 1

    def testGapsAreSavedUnderTheAgentRunAfterRun(
        self, gapManager, firestore
    ):
        gapModel = gapModelOf(gapManager)
        gapModel.gaps = [CHECK_IN_GAP]
        ask(gapManager)
        gapModel.gaps = [TREK_GAP]

        ask(gapManager)

        conversation = savedConversation(firestore)
        assert {
            key: conversation[key]
            for key in ("agent_id", "project_id", "convo_id")
        } == {
            "agent_id": AGENT_ID,
            "project_id": PROJECT_ID,
            "convo_id": CONVO_ID,
        }
        gaps = conversation["knowledge_gaps"].values()
        assert sorted(
            (gap["question"], gap["what_to_add"]) for gap in gaps
        ) == sorted([CHECK_IN_GAP, TREK_GAP])
        assert all("created_at" in gap for gap in gaps)

    def testATurnWithNoGapsSavesNone(self, gapManager, firestore):
        ask(gapManager)

        assert savedConversation(firestore) is None

    def testAQueryOfNoConversationSavesNoGaps(self, gapManager, firestore):
        gapModelOf(gapManager).gaps = [CHECK_IN_GAP]

        ask(gapManager, convoId=None)

        assert firestore.records[conversationsOf(AGENT_ID)] == {}

    def testRefusedGapsAreLoggedAndTheHistoryIsSaved(
        self, monkeypatch, gapManager, firestore, caplog
    ):
        gapModelOf(gapManager).gaps = [CHECK_IN_GAP]

        async def refuse(*arguments) -> None:
            raise RuntimeError("Firestore is down")

        monkeypatch.setattr(agentStore, "saveKnowledgeGaps", refuse)

        with caplog.at_level(logging.ERROR):
            assert ask(gapManager) == ANSWER

        assert "knowledge gaps of conversation" in caplog.text
        assert chatHistoryIdOf(CONVO_ID) in firestore.records[AGENT_MEMORY]
