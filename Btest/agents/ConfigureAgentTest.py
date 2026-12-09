"""Btest for configuring agents: a member of a project gives an agent a
rag of its own, and has a helper context built from that rag for each of
the agent's objectives besides answering.

Firestore is the `FakeFirestore` of `AgentManagerTest`, holding its
healthy agent and template, and a member account of the project, its
project and its membership - what `checkAccess` reads - and a ready rag.
The service is called as the routes call it, on the manager the service
hands its calls to; everything between is real: `checkAccess`,
`agentStore`, the agent manager, the nodes and LangGraph.

1. Configuring a rag: the agent's record gets the rag, ready and of
   the project, as its knowledge base, saved and cached, and its
   template is left as it was; the agent, kept, is dropped and destroyed,
   its nodes released, so the next query builds it afresh, its node
   searching the new rag. Another agent of the same template keeps its
   own rag, and stays kept. A refusal - no member, no such agent, a rag
   not there or not ready - saves nothing and drops nothing.
2. Building the objective context: for each objective given, a chat
   model node of its own - `SearchingModel` in place of the provider's
   model - is sent the objective after the `objectiveContext` prompt,
   searches the agent's rag, and answers the helper context, which is
   saved in the agent's record, in place of any it had, and handed back;
   the node is released. The agent, kept, is dropped, and built afresh,
   its reply node told the objectives after its prompt. A refusal - no
   member, no such agent, an agent with no rag - builds, saves and drops
   nothing; a request with no objective is refused.

    uv run pytest Btest/agents -q
"""

import asyncio
import weakref

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import ValidationError
from AgentManagerTest import (  # noqa: F401
    ACCOUNT_ID,
    AGENT_ID,
    DELETED_AT,
    MISSING_ID,
    OTHER_PROJECT_ID,
    PROJECT_ID,
    SYSTEM_PROMPT,
    TEMPLATE_ID,
    agentManager,
    buildAgent,
    buildReplyNode,
    buildTemplate,
    builtModels,
    firestore,
    memoryDb,
    serviceManager,
)

from agents import service
from agents.agentStore import AGENT_TEMPLATES, AGENTS
from agents.model import (
    ConfigureRagResponse,
    ObjectiveContextRequest,
    ObjectiveContextResponse,
)
from agents.nodes import chatModelNode
from agents.nodes.chatModelNode import RAG_TOOL, RAG_TOOL_NAME
from documentProcessing import utilities
from documentProcessing.ragStrategy import RAG_STATUS_READY
from LLM import agentChatModel

RAG_ID = "3700255f-a07c-4820-86eb-ba61fb732f77"
OLD_RAG_ID = "9c1d4e7a-2b3f-4a6e-8d5c-1f0e9b8a7c62"
OTHER_AGENT_ID = "1e6b9f3a-7c2d-4a8e-b5f1-0d3c9e8a2b47"
SECONDARY = "Offer Care+ with every device."
MARKET_RESEARCH = "Learn which room customers automate first."
OBJECTIVES = {
    "secondaryObjective": SECONDARY,
    "marketResearchObjective": MARKET_RESEARCH,
}
# What the context model searches the rag for, what it finds, and the
# helper context it answers.
SEARCH_QUERY = "Care+ price and cover"
FOUND = "Care+ is USD 49 a year and covers accidental damage."
CONTEXT = "Care+ is USD 49 a year; bring it up once a device is chosen."


class SearchingModel:
    """Stands in for the provider's chat model building a helper context:
    it searches the rag once, then answers CONTEXT, padded with spaces. It
    keeps what it was built with, the tools it was offered, and every
    list of messages it was sent."""

    def __init__(self, model: str, settings: dict) -> None:
        """A model built as `init_chat_model(model, **settings)` was."""
        self.model = model
        self.settings = settings
        self.offered: list[list] = []
        self.received: list[list] = []

    def bind_tools(self, tools: list, **settings) -> "SearchingModel":
        """The model, offered `tools`."""
        self.offered.append(tools)
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        """A search of the rag, until it has searched; then CONTEXT."""
        self.received.append(list(messages))
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(f"  {CONTEXT}\n")
        search = {
            "name": RAG_TOOL_NAME,
            "args": {"query": SEARCH_QUERY},
            "id": "search-1",
        }
        return AIMessage("", tool_calls=[search])


def buildMembership() -> list[tuple[str, dict]]:
    """The account, its project, and its membership of the project, each
    with its collection."""
    return [
        (utilities.USERS, {"_id": ACCOUNT_ID}),
        (utilities.PROJECTS, {"_id": PROJECT_ID}),
        (
            utilities.PROJECT_MEMBERS,
            {"_id": f"{PROJECT_ID}_{ACCOUNT_ID}", "user_id": ACCOUNT_ID},
        ),
    ]


def buildRag(**overrides) -> dict:
    """A rag of the project, ready."""
    rag = {
        "_id": RAG_ID,
        "project_id": PROJECT_ID,
        "status": RAG_STATUS_READY,
    }
    rag.update(overrides)
    return rag


def buildSearchingTemplate() -> dict:
    """The project's template, its reply node searching the agent's
    rag."""
    searchingNode = buildReplyNode(
        config={"system_prompt": "You are reply.", "rag_search": True}
    )
    return buildTemplate(nodes=[searchingNode])


@pytest.fixture
def members(firestore) -> None:
    """The member account of the project, and the project's rag."""
    for collection, record in buildMembership():
        firestore.put(collection, record)
    firestore.put(utilities.RAGS, buildRag())

@pytest.fixture
def members(firestore) -> None:
    """The member account of the project, and the project's rag."""
    for collection, record in buildMembership():
        firestore.put(collection, record)
    firestore.put(utilities.RAGS, buildRag())


@pytest.fixture
def contextModels(monkeypatch, serviceManager) -> list[SearchingModel]:
    """Every chat model built once the service's manager is, in order, a
    `SearchingModel` in place of a real one."""
    models = []

    def buildSearchingModel(model: str, **settings) -> SearchingModel:
        searchingModel = SearchingModel(model, settings)
        models.append(searchingModel)
        return searchingModel

    monkeypatch.setattr(
        agentChatModel, "init_chat_model", buildSearchingModel
    )
    return models


@pytest.fixture
def searches(monkeypatch) -> list[tuple[str, str, str]]:
    """Every search of a rag a node makes - its project, rag and query -
    each finding FOUND."""
    made = []

    async def searchRag(projectId: str, ragId: str, query: str) -> dict:
        made.append((projectId, ragId, query))
        return {"matches": [{"text": FOUND}]}

    monkeypatch.setattr(chatModelNode, "searchRag", searchRag)
    return made


def configureRag(ragId: str = RAG_ID, **ids) -> dict:
    """The service giving the agent's template `ragId`, for the account,
    project and agent `ids` say, else the member's and AGENT_ID."""
    return asyncio.run(
        service.configureRag(
            ids.get("accountUuid", ACCOUNT_ID),
            ids.get("projectId", PROJECT_ID),
            ids.get("agentId", AGENT_ID),
            ragId,
        )
    )


# An account kept out of the project, and the error kind it gets.
ACCESS_CASES = {
    "noSuchAccount": ({"accountUuid": MISSING_ID}, service.ERROR_NOT_FOUND),
    "noSuchProject": ({"projectId": MISSING_ID}, service.ERROR_NOT_FOUND),
    "notAMember": ({"projectId": OTHER_PROJECT_ID}, service.ERROR_FORBIDDEN),
}

def buildContext(objectives: dict[str, str] | None = None, **ids) -> dict:
    """The service building the helper context of `objectives` - else
    OBJECTIVES - for the account, project and agent `ids` say, else the
    member's and AGENT_ID."""
    return asyncio.run(
        service.buildObjectiveContext(
            ids.get("accountUuid", ACCOUNT_ID),
            ids.get("projectId", PROJECT_ID),
            ids.get("agentId", AGENT_ID),
            OBJECTIVES if objectives is None else objectives,
        )
    )


# An account kept out of the project, and the error kind it gets.
ACCESS_CASES = {
    "noSuchAccount": ({"accountUuid": MISSING_ID}, service.ERROR_NOT_FOUND),
    "noSuchProject": ({"projectId": MISSING_ID}, service.ERROR_NOT_FOUND),
    "notAMember": ({"projectId": OTHER_PROJECT_ID}, service.ERROR_FORBIDDEN),
}


class TestConfigureRag:
    """A member giving an agent a rag of its own."""

    def testAgentGetsTheRagAndItsTemplateIsLeftAsItWas(
        self, serviceManager, firestore, memoryDb, members
    ):
        configured = configureRag()

        ConfigureRagResponse(**configured)
        assert configured == {"agentId": AGENT_ID, "ragId": RAG_ID}
        stored = firestore.records[AGENTS][AGENT_ID]
        assert stored["rag_enabled"] is True
        assert stored["rag_id"] == RAG_ID
        assert stored["template_id"] == TEMPLATE_ID
        assert firestore.batches == [[(AGENTS, AGENT_ID)]]
        assert memoryDb.getRecord(AGENTS, AGENT_ID) == stored
        template = firestore.records[AGENT_TEMPLATES][TEMPLATE_ID]
        assert template == buildTemplate()

    def testKeptAgentIsBuiltAfreshSearchingTheRag(
        self, serviceManager, firestore, members
    ):
        firestore.put(AGENT_TEMPLATES, buildSearchingTemplate())
        firestore.put(AGENTS, buildAgent(rag_enabled=True, rag_id=OLD_RAG_ID))
        firestore.put(
            AGENTS,
            buildAgent(_id=OTHER_AGENT_ID, rag_enabled=True, rag_id=OLD_RAG_ID),
        )
        before = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        [node] = before.nodes
        assert node.config["rag"]["rag_id"] == OLD_RAG_ID
        beforeAgent = weakref.ref(before)
        del before
        other = asyncio.run(
            serviceManager.getAgent(PROJECT_ID, OTHER_AGENT_ID)
        )

        configureRag()

        assert list(serviceManager.agents) == [OTHER_AGENT_ID]
        # Dropped, and destroyed with its node, as nothing else held it.
        assert beforeAgent() is None
        assert node not in serviceManager.nodeManager.reservedNodes
        assert node.config == {}
        after = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        [afterNode] = after.nodes
        assert afterNode is not node
        assert afterNode.config["rag"] == {
            "project_id": PROJECT_ID,
            "rag_id": RAG_ID,
        }
        # The other agent of the template keeps its own rag, and is kept.
        assert serviceManager.agents[OTHER_AGENT_ID] is other
        [otherNode] = other.nodes
        assert otherNode.config["rag"]["rag_id"] == OLD_RAG_ID
        assert firestore.records[AGENTS][OTHER_AGENT_ID]["rag_id"] == (
            OLD_RAG_ID
        )

    def testAgentNotKeptIsGivenTheRag(
        self, serviceManager, firestore, members
    ):
        firestore.put(AGENT_TEMPLATES, buildSearchingTemplate())

        configured = configureRag()

        assert configured == {"agentId": AGENT_ID, "ragId": RAG_ID}
        agent = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        [node] = agent.nodes
        assert node.config["rag"]["rag_id"] == RAG_ID

    @pytest.mark.parametrize(
        ("ids", "errorKind"), ACCESS_CASES.values(), ids=ACCESS_CASES.keys()
    )
    def testAccountKeptOutOfTheProjectIsRefused(
        self, serviceManager, firestore, members, ids, errorKind
    ):
        firestore.put(utilities.PROJECTS, {"_id": OTHER_PROJECT_ID})

        refused = configureRag(**ids)

        assert refused["errorKind"] == errorKind
        assert firestore.batches == []

    @pytest.mark.parametrize(
        ("agent", "rag", "errorKind", "message"),
        [
            (None, buildRag(), service.ERROR_NOT_FOUND, "has no agent"),
            (
                buildAgent(project_id=OTHER_PROJECT_ID),
                buildRag(),
                service.ERROR_NOT_FOUND,
                "has no agent",
            ),
            (
                buildAgent(deleted_at=DELETED_AT),
                buildRag(),
                service.ERROR_NOT_FOUND,
                "has no agent",
            ),
            (buildAgent(), None, service.ERROR_NOT_FOUND, "has no rag"),
            (
                buildAgent(),
                buildRag(project_id=OTHER_PROJECT_ID),
                service.ERROR_NOT_FOUND,
                "has no rag",
            ),
            (
                buildAgent(),
                buildRag(status="indexing"),
                service.ERROR_CONFLICT,
                "is indexing; only a ready rag",
            ),
        ],
        ids=[
            "noSuchAgent",
            "anotherProjectsAgent",
            "deletedAgent",
            "noSuchRag",
            "anotherProjectsRag",
            "ragNotReady",
        ],
    )
    def testAgentOrRagThatCannotBeHadIsRefused(
        self, serviceManager, firestore, members, agent, rag, errorKind, message
    ):
        kept = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        for collection, record, recordId in (
            (AGENTS, agent, AGENT_ID),
            (utilities.RAGS, rag, RAG_ID),
        ):
            if record is None:
                del firestore.records[collection][recordId]
            else:
                firestore.put(collection, record)

        refused = configureRag()

        assert refused["errorKind"] == errorKind
        assert message in refused["error"]
        assert firestore.batches == []
        assert serviceManager.agents == {AGENT_ID: kept}


class TestBuildObjectiveContext:
    """A member having a helper context built, from the agent's rag, for
    each of its objectives besides answering."""

    def testEachObjectiveGetsAContextBuiltFromTheRag(
        self, serviceManager, firestore, memoryDb, members, contextModels,
        searches,
    ):
        firestore.put(AGENTS, buildAgent(rag_enabled=True, rag_id=RAG_ID))

        built = buildContext()

        ObjectiveContextResponse(**built)
        assert built == {
            "agentId": AGENT_ID,
            "secondaryObjective": {
                "objective": "Offer Care+ with every device.",
                "context": (
                    "Care+ is USD 49 a year; bring it up once a device is "
                    "chosen."
                ),
            },
            "marketResearchObjective": {
                "objective": "Learn which room customers automate first.",
                "context": (
                    "Care+ is USD 49 a year; bring it up once a device is "
                    "chosen."
                ),
            },
        }
        stored = firestore.records[AGENTS][AGENT_ID]
        assert stored["objective_context"] == {
            kind: built[kind] for kind in OBJECTIVES
        }
        assert stored["rag_id"] == RAG_ID
        assert firestore.batches == [[(AGENTS, AGENT_ID)]]
        assert memoryDb.getRecord(AGENTS, AGENT_ID) == stored
        assert searches == [
            (PROJECT_ID, RAG_ID, "Care+ price and cover")
        ] * 2
        asked = [model.received[0][1] for model in contextModels]
        assert all(isinstance(message, HumanMessage) for message in asked)
        assert sorted(message.content for message in asked) == [
            "Market research objective: Learn which room customers "
            "automate first.",
            "Secondary objective: Offer Care+ with every device.",
        ]
        for model in contextModels:
            assert model.model == "gpt-6-luna"
            assert model.settings["max_tokens"] == 500
            assert model.settings["reasoning_effort"] == "none"
            assert model.offered == [[RAG_TOOL]]
            [prompt, _] = model.received[0]
            assert isinstance(prompt, SystemMessage)
            assert prompt.content.startswith(
                "You prepare a briefing that a business's customer chat "
                "agent reads\nbefore every reply."
            )
        assert serviceManager.nodeManager.reservedNodes == set()

    def testKeptAgentIsBuiltAfreshItsReplyToldTheObjectives(
        self, serviceManager, firestore, members, contextModels, searches
    ):
        firestore.put(AGENTS, buildAgent(rag_enabled=True, rag_id=RAG_ID))
        before = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        beforeAgent = weakref.ref(before)
        del before

        buildContext({"secondaryObjective": SECONDARY})

        assert serviceManager.agents == {}
        assert beforeAgent() is None
        after = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        [reply] = after.nodes
        assert reply.systemPrompt == (
            "You are Acme's sales assistant. Answer briefly.\n\n"
            "Besides answering, serve these objectives of the business "
            "where they fit the conversation naturally - never ahead of "
            "what the customer asked, and never with anything you were "
            "not given.\n\n"
            "Secondary objective: Offer Care+ with every device.\n"
            "Care+ is USD 49 a year; bring it up once a device is chosen."
        )

    def testAContextBuiltAgainKeepsOnlyTheObjectivesGiven(
        self, serviceManager, firestore, members, contextModels, searches
    ):
        firestore.put(AGENTS, buildAgent(rag_enabled=True, rag_id=RAG_ID))
        buildContext()

        built = buildContext({"marketResearchObjective": MARKET_RESEARCH})

        assert list(built) == ["agentId", "marketResearchObjective"]
        stored = firestore.records[AGENTS][AGENT_ID]
        assert list(stored["objective_context"]) == [
            "marketResearchObjective"
        ]

    @pytest.mark.parametrize(
        ("ids", "errorKind"), ACCESS_CASES.values(), ids=ACCESS_CASES.keys()
    )
    def testAccountKeptOutOfTheProjectIsRefused(
        self, serviceManager, firestore, members, contextModels, ids,
        errorKind,
    ):
        firestore.put(utilities.PROJECTS, {"_id": OTHER_PROJECT_ID})
        firestore.put(AGENTS, buildAgent(rag_enabled=True, rag_id=RAG_ID))

        refused = buildContext(**ids)

        assert refused["errorKind"] == errorKind
        assert firestore.batches == []
        assert contextModels == []

    @pytest.mark.parametrize(
        ("agent", "errorKind", "message"),
        [
            (None, service.ERROR_NOT_FOUND, "has no agent"),
            (
                buildAgent(project_id=OTHER_PROJECT_ID, rag_id=RAG_ID),
                service.ERROR_NOT_FOUND,
                "has no agent",
            ),
            (
                buildAgent(
                    deleted_at=DELETED_AT, rag_enabled=True, rag_id=RAG_ID
                ),
                service.ERROR_NOT_FOUND,
                "has no agent",
            ),
            (buildAgent(), service.ERROR_CONFLICT, "has no rag"),
            (
                buildAgent(rag_enabled=False, rag_id=RAG_ID),
                service.ERROR_CONFLICT,
                "has no rag",
            ),
        ],
        ids=[
            "noSuchAgent",
            "anotherProjectsAgent",
            "deletedAgent",
            "noRag",
            "ragNotEnabled",
        ],
    )
    def testAgentThatCannotHaveOneIsRefused(
        self, serviceManager, firestore, members, contextModels, agent,
        errorKind, message,
    ):
        kept = asyncio.run(serviceManager.getAgent(PROJECT_ID, AGENT_ID))
        modelsBefore = len(contextModels)
        if agent is None:
            del firestore.records[AGENTS][AGENT_ID]
        else:
            firestore.put(AGENTS, agent)

        refused = buildContext()

        assert refused["errorKind"] == errorKind
        assert message in refused["error"]
        assert firestore.batches == []
        assert len(contextModels) == modelsBefore
        assert serviceManager.agents == {AGENT_ID: kept}

    def testARequestNamesAnObjective(self):
        ObjectiveContextRequest(secondaryObjective=SECONDARY)
        ObjectiveContextRequest(marketResearchObjective=MARKET_RESEARCH)
        with pytest.raises(ValidationError, match="Give secondaryObjective"):
            ObjectiveContextRequest()
        with pytest.raises(ValidationError, match="at least 1 character"):
            ObjectiveContextRequest(secondaryObjective="")
