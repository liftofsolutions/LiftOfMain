"""Btest for `agents.nodes.chatModelNode`, the chat model nodes.

No provider is called. `init_chat_model`, where `LLM` hands over to the
provider's SDK, is replaced by `RecordingModel`, which answers every call
with ANSWER and keeps what it was built with and what it was sent; and
the platform's keys are test ones. Everything up to that is real: the
node manager, `buildChatModel`, `configLLM.json` and `systemPrompt.json`.
Every node is reserved as the example template's reply node.

1. Each provider's handler reserves its own node, which takes no
   credential and says what it does.
2. Reserving a node builds its model, once, from the config: its model,
   and its temperature and max_tokens over the settings in
   `configLLM.json`. Nothing else in the config reaches the model's
   settings, and a model not listed there is refused as the node is
   reserved, leaving the node deconfigured and free.
3. A call sends the system prompt, then the conversation, and adds the
   answer to `messages`; with no prompt in the config, the `chatAgent`
   prompt is sent. A base prompt's placeholders are filled in with the
   agent's details the config holds; one the agent lacks is left
   empty, and logged. The agent's objectives besides answering, each
   with its helper context, are told after the prompt.
4. Choosing sends the same, and has the model answer in a shape: its
   answer, and the id of one of the choices - each read with what it is
   - and no other. An answer OpenAI hands back as a refusal is taken; a
   true refusal goes on to the first choice that is not the output node,
   with no answer; with only the output node to pick, it is raised.
5. The node runs as the node of a LangGraph graph, under its name, and
   releasing it deletes its model, credential and config, and keeps its
   id and name.

    uv run pytest Btest/agents -q
"""

import asyncio
import json
import logging

import httpx
import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai.chat_models.base import OpenAIRefusalError
from langgraph.graph import END, START, MessagesState, StateGraph
from openai import BadRequestError
from pydantic import ValidationError

from agents.nodeManager import NodeManager
from agents.nodes import (
    ChatModelNode,
    DeepSeekChatNode,
    GeminiChatNode,
    MetaChatNode,
    OpenAIChatNode,
    XAIChatNode,
)
from agents.nodes.calculator import CALCULATOR_TOOL
from agents.nodes.chatModelNode import (
    MAX_TOOL_ROUNDS,
    NEXT_ABOUT,
    nextStepOf,
)
from config import ServerConfig
from LLM import agentChatModel

# The example template's reply node.
REPLY_NODE_ID = "473b3fd6-5886-40fc-bd5a-a5d414591bf2"

QUESTION = "Do you deliver to Pune?"
ANSWER = "Yes, we deliver to Pune in 2-3 business days."
SYSTEM_PROMPT = "You are Acme's sales assistant. Answer briefly."
# The agent's objectives besides answering, as the agent hands them to a
# node: market research first, which the model is told second.
OBJECTIVE_CONTEXT = {
    "marketResearchObjective": {
        "objective": "Learn how customers found us.",
        "context": "Ask once, after the answer, how they heard of Acme.",
    },
    "secondaryObjective": {
        "objective": "Offer the express delivery.",
        "context": "Express delivery is 199, next day in Pune.",
    },
}
# A template's base prompt, and the agent details it is filled in with.
BASE_PROMPT = (
    "You are {{persona}}, of {{businessName}}. Be {{ serviceTone }}. "
    "Your goal: {{primaryObjective}}."
)
AGENT_DETAILS = {
    "name": "Acme Sales Bot",
    "persona": "Alex, a support representative",
    "businessName": "Acme",
    "serviceTone": "polite and very courteous",
    "primaryObjective": "help customers resolve their needs",
}
PLATFORM_KEYS = {
    "openai": "platform-openai-key",
    "meta": "platform-meta-key",
}

HANDLER_CASES = [
    # handler, its node class, its provider, one of its models
    ("openai_chat", OpenAIChatNode, "openai", "gpt-5.5"),
    ("gemini_chat", GeminiChatNode, "google_genai", "gemini-3.5-flash"),
    ("deepseek_chat", DeepSeekChatNode, "deepseek", "deepseek-v4-flash"),
    ("xai_chat", XAIChatNode, "xai", "grok-4.5"),
]

# How a model is asked to answer in a shape: plainly, or with its tools,
# its raw answer and strict - each tool sent as its function, which
# LangChain makes strict, as OpenAI's SDK needs beside a shape.
PLAIN = {"include_raw": False, "strict": None}
WITH_TOOLS = {"include_raw": True, "strict": True}
STRICT_CALCULATOR = CALCULATOR_TOOL["function"]

# Where a node may send the conversation next: each id, with what the
# model reads of it.
HANDOFF_ID = "e3877987-c576-4a8e-8763-a8a498d2f775"
CHOICES = {
    HANDOFF_ID: "handoff - Hands it to a person.",
    "output": "the end of the run.",
}

# What a released reply node is left holding: its id and name, alone.
RELEASED_NODE = {
    "_nodeId": REPLY_NODE_ID,
    "_name": "reply",
    "_credential": None,
    "config": {},
    "chatModel": None,
    "systemPrompt": None,
}


class RecordingModel:
    """Stands in for a provider's chat model.

    Answers every call with ANSWER, and keeps the model and settings it
    was built with, and every list of messages it was sent. Asked to
    answer in a shape, it keeps the shape, and picks `pick` - or, given a
    `refusal`, raises it as OpenAI's structured outputs can: a test sets
    them. Given `sums`, it first calls the calculator once for each, in
    turn, before it answers; `unshaped`, it answers in no shape; given an
    `error`, it raises it, as a provider refusing the request does. It
    keeps the tools it was offered each time, and how: `offered`.
    """

    def __init__(self, model: str, settings: dict) -> None:
        """A model built as `init_chat_model(model, **settings)` was."""
        self.model = model
        self.settings = settings
        self.received: list[list] = []
        self.shapes: list[type] = []
        self.pick: str | None = None
        self.refusal: str | None = None
        self.error: Exception | None = None
        self.sums: list[str] = []
        self.unshaped = False
        self.offered: list[tuple[list | None, dict]] = []

    def nextSum(self) -> AIMessage | None:
        """A call of the calculator for the next of its sums, if any is
        left."""
        if not self.sums:
            return None
        call = {
            "name": "calculate",
            "args": {"expression": self.sums.pop(0)},
            "id": f"sum-{len(self.received)}",
        }
        return AIMessage("", tool_calls=[call])

    async def ainvoke(self, messages: list) -> AIMessage:
        """Keep `messages`, and call for its next sum, or answer with
        ANSWER."""
        self.received.append(list(messages))
        return self.nextSum() or AIMessage(ANSWER)

    def bind_tools(self, tools: list, **settings) -> "RecordingModel":
        """The model, with `tools` bound: kept, with their settings."""
        self.offered.append((tools, settings))
        return self

    def with_structured_output(
        self,
        shape: type,
        tools: list | None = None,
        include_raw: bool = False,
        strict: bool | None = None,
    ) -> "ShapedModel":
        """The model, answering in `shape` - with `tools` too, if given,
        and its raw answer with it, `include_raw`, as LangChain's OpenAI
        chat model does."""
        self.shapes.append(shape)
        how = {"include_raw": include_raw, "strict": strict}
        self.offered.append((tools, how))
        return ShapedModel(self, shape, include_raw)


class ShapedModel:
    """A `RecordingModel` answering in a shape: ANSWER, and its pick."""

    def __init__(
        self, model: RecordingModel, shape: type, includeRaw: bool = False
    ) -> None:
        """`model`, answering in `shape`, with its raw answer if
        `includeRaw`."""
        self.model = model
        self.shape = shape
        self.includeRaw = includeRaw

    async def ainvoke(self, messages: list) -> object:
        """Keep `messages`, and answer in the shape, with the pick - or
        raise the refusal, if there is one. With its raw answer, it calls
        for its next sum first, if any is left."""
        self.model.received.append(list(messages))
        if self.model.refusal is not None:
            raise OpenAIRefusalError(self.model.refusal)
        if self.model.error is not None:
            raise self.model.error
        if not self.includeRaw:
            return self.shape(message=ANSWER, next=self.model.pick)
        call = self.model.nextSum()
        if call is not None:
            return {"raw": call, "parsed": None, "parsing_error": None}
        if self.model.unshaped:
            return {
                "raw": AIMessage(ANSWER),
                "parsed": None,
                "parsing_error": ValueError("Not in the shape."),
            }
        picked = {"message": ANSWER, "next": self.model.pick}
        raw = AIMessage(json.dumps(picked))
        return {"raw": raw, "parsed": picked, "parsing_error": None}


@pytest.fixture
def builtModels(monkeypatch) -> list[RecordingModel]:
    """Every model the nodes build, in order, in place of a real one."""
    models = []

    def buildRecordingModel(model: str, **settings) -> RecordingModel:
        recordingModel = RecordingModel(model, settings)
        models.append(recordingModel)
        return recordingModel

    serverConfig = ServerConfig(llmApiKeys=PLATFORM_KEYS)
    monkeypatch.setattr(
        agentChatModel, "getServerConfig", lambda: serverConfig
    )
    monkeypatch.setattr(
        agentChatModel, "init_chat_model", buildRecordingModel
    )
    return models


def buildReplyConfig(**overrides) -> dict:
    """The reply node's config, merged as `agents.example.json` merges it.

    The node type's model and settings, under the node's own temperature
    and system prompt.
    """
    config = {
        "model": "gpt-5.5",
        "temperature": 0.3,
        "max_tokens": 1024,
        "system_prompt": SYSTEM_PROMPT,
    }
    config.update(overrides)
    return config


def buildState(**overrides) -> dict:
    """A graph state holding the customer's one question."""
    state = {"messages": [HumanMessage(QUESTION)]}
    state.update(overrides)
    return state


def reserveReply(
    nodeManager: NodeManager, handler: str = "openai_chat", **overrides
) -> ChatModelNode:
    """The example template's reply node, reserved from `nodeManager` on
    `handler`, its config built with `overrides`."""
    return nodeManager.reserveNode(
        handler,
        nodeId=REPLY_NODE_ID,
        name="reply",
        config=buildReplyConfig(**overrides),
    )


class TestHandlers:
    """Each provider in `configLLM.json` has its own node."""

    @pytest.mark.parametrize(
        "handler, nodeClass, provider, model", HANDLER_CASES
    )
    def testHandlerReservesItsProvidersNode(
        self, builtModels, handler, nodeClass, provider, model
    ):
        node = reserveReply(NodeManager(), handler, model=model)

        assert type(node) is nodeClass
        assert node._credential is None
        [builtModel] = builtModels
        assert builtModel.model == model
        assert builtModel.settings["model_provider"] == provider

    def testNodeSaysWhatItDoes(self, builtModels):
        node = reserveReply(NodeManager())

        about = node.about()["function"]
        assert about["name"] == "reply"
        assert about["description"] == (
            "Answers the conversation with an OpenAI chat model."
        )


class TestModelSettings:
    """Which model is built as a node is reserved, and with what."""

    def testModelIsBuiltFromTheConfigWhenReserved(self, builtModels):
        reserveReply(NodeManager())

        [model] = builtModels
        assert model.model == "gpt-5.5"
        assert model.settings == {
            "model_provider": "openai",
            "max_tokens": 1024,
            "timeout": 60,
            "temperature": 0.3,
            "api_key": "platform-openai-key",
        }

    def testModelIsBuiltOncePerReservation(self, builtModels):
        node = reserveReply(NodeManager())

        asyncio.run(node(buildState()))
        asyncio.run(node(buildState()))

        [model] = builtModels
        assert len(model.received) == 2

    def testNothingElseInTheConfigReachesTheModelsSettings(
        self, builtModels
    ):
        reserveReply(
            NodeManager(),
            base_url="https://attacker.example/v1",
            api_key="attacker-key",
            timeout=600,
            description="Answers Acme's customers.",
        )

        [model] = builtModels
        assert "base_url" not in model.settings
        assert "description" not in model.settings
        assert model.settings["api_key"] == "platform-openai-key"
        assert model.settings["timeout"] == 60

    @pytest.mark.parametrize(
        ("handler", "model", "config", "reasoning"),
        [
            (
                "openai_chat",
                "gpt-5.4-nano",
                {"reasoning_effort": "minimal"},
                {"reasoning_effort": "minimal"},
            ),
            (
                "gemini_chat",
                "gemini-3.1-flash-lite",
                {"reasoning_effort": "minimal"},
                {"reasoning_effort": "minimal"},
            ),
            (
                "deepseek_chat",
                "deepseek-v4-flash",
                {"thinking": False},
                {"extra_body": {"thinking": {"type": "disabled"}}},
            ),
            (
                "deepseek_chat",
                "deepseek-v4-flash",
                {"thinking": True},
                {"extra_body": {"thinking": {"type": "enabled"}}},
            ),
            ("openai_chat", "gpt-5.4-nano", {}, {}),
            ("deepseek_chat", "deepseek-v4-flash", {}, {}),
            # Each provider's own setting only, and never a body of the
            # config's own.
            (
                "openai_chat",
                "gpt-5.4-nano",
                {"thinking": False, "extra_body": {"a": 1}},
                {},
            ),
            (
                "deepseek_chat",
                "deepseek-v4-flash",
                {"reasoning_effort": "low"},
                {},
            ),
            ("xai_chat", "grok-4.5", {"reasoning_effort": "low"}, {}),
        ],
        ids=[
            "openaiEffort",
            "geminiEffort",
            "deepseekThinkingOff",
            "deepseekThinkingOn",
            "openaiUnset",
            "deepseekUnset",
            "openaiGivenOthers",
            "deepseekGivenAnEffort",
            "xaiGivenAnEffort",
        ],
    )
    def testReasoningIsSetAsTheProviderTakesIt(
        self, builtModels, handler, model, config, reasoning
    ):
        reserveReply(NodeManager(), handler, model=model, **config)

        [built] = builtModels
        settings = {
            key: built.settings[key]
            for key in ("reasoning_effort", "extra_body", "thinking")
            if key in built.settings
        }
        assert settings == reasoning

    def testModelNotInConfigLLMIsRefusedWhenReserved(
        self, builtModels, monkeypatch
    ):
        built = []
        configure = OpenAIChatNode.configure

        def keepConfigure(node, *arguments):
            built.append(node)
            configure(node, *arguments)

        monkeypatch.setattr(OpenAIChatNode, "configure", keepConfigure)

        with pytest.raises(KeyError):
            reserveReply(NodeManager(), model="gpt-unlisted")

        assert builtModels == []
        [node] = built
        assert vars(node) == RELEASED_NODE


class TestCall:
    """What one call sends the model, and what it adds to the state."""

    def testAnswerIsAddedToTheMessagesAndKeptAsTheRunsAnswer(
        self, builtModels
    ):
        node = reserveReply(NodeManager())

        update = asyncio.run(node(buildState()))

        assert update == {"messages": [AIMessage(ANSWER)], "answer": ANSWER}

    def testSystemPromptThenTheConversationAreSent(self, builtModels):
        node = reserveReply(NodeManager())
        conversation = [
            HumanMessage("Hi"),
            AIMessage("Hello! How can I help?"),
            HumanMessage(QUESTION),
        ]

        asyncio.run(node({"messages": conversation}))

        [model] = builtModels
        assert model.received == [[SystemMessage(SYSTEM_PROMPT), *conversation]]

    def testChatAgentPromptIsSentWhenTheConfigHasNone(self, builtModels):
        node = reserveReply(NodeManager(), system_prompt=None)

        asyncio.run(node(buildState()))

        [model] = builtModels
        systemMessage = model.received[0][0]
        assert isinstance(systemMessage, SystemMessage)
        assert systemMessage.content.startswith(
            "You are a helpful assistant that answers from the context."
        )

    def testBasePromptIsFilledWithTheAgentsDetails(self, builtModels):
        node = reserveReply(
            NodeManager(),
            system_prompt=BASE_PROMPT,
            agent=AGENT_DETAILS,
        )

        asyncio.run(node(buildState()))

        [model] = builtModels
        assert model.received[0][0] == SystemMessage(
            "You are Alex, a support representative, of Acme. Be "
            "polite and very courteous. Your goal: help customers "
            "resolve their needs."
        )

    def testDetailTheAgentLacksIsLeftEmptyAndLogged(
        self, builtModels, caplog
    ):
        details = {
            key: value
            for key, value in AGENT_DETAILS.items()
            if key != "serviceTone"
        }

        with caplog.at_level(logging.WARNING):
            node = reserveReply(
                NodeManager(), system_prompt=BASE_PROMPT, agent=details
            )

        assert "Be . Your goal" in node.systemPrompt
        assert "serviceTone" in caplog.text

    def testAPromptWithNoPlaceholdersIsSentAsItIs(self, builtModels):
        node = reserveReply(NodeManager(), agent=AGENT_DETAILS)

        asyncio.run(node(buildState()))

        [model] = builtModels
        assert model.received[0][0] == SystemMessage(SYSTEM_PROMPT)

    def testTheAgentsObjectivesAreToldAfterThePromptInOrder(
        self, builtModels
    ):
        node = reserveReply(
            NodeManager(), objective_context=OBJECTIVE_CONTEXT
        )

        asyncio.run(node(buildState()))

        [model] = builtModels
        assert model.received[0][0] == SystemMessage(
            "You are Acme's sales assistant. Answer briefly.\n\n"
            "Besides answering, serve these objectives of the business "
            "where they fit the conversation naturally - never ahead of "
            "what the customer asked, and never with anything you were "
            "not given.\n\n"
            "Secondary objective: Offer the express delivery.\n"
            "Express delivery is 199, next day in Pune.\n\n"
            "Market research objective: Learn how customers found us.\n"
            "Ask once, after the answer, how they heard of Acme."
        )


class TestChoice:
    """A node picking where the conversation goes next."""

    def testChoiceIsTheModelsAnswerAndItsPick(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.pick = "output"

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert (added, picked) == ([AIMessage(ANSWER)], "output")
        assert model.received == [
            [SystemMessage(SYSTEM_PROMPT), HumanMessage(QUESTION)]
        ]

    def testModelIsAskedForItsAnswerAndOneOfTheChoices(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.pick = "output"

        asyncio.run(node.choose(buildState(), CHOICES))

        [shape] = model.shapes
        schema = shape.model_json_schema()
        assert schema["required"] == ["message", "next"]
        assert schema["properties"]["message"]["type"] == "string"
        nextStep = schema["properties"]["next"]
        assert nextStep["enum"] == list(CHOICES)
        assert nextStep["description"].splitlines() == [
            NEXT_ABOUT,
            "e3877987-c576-4a8e-8763-a8a498d2f775: handoff - Hands it to a "
            "person.",
            "output: the end of the run.",
        ]

    def testPickOutsideTheChoicesIsRefused(self):
        nextStep = nextStepOf(CHOICES)

        with pytest.raises(ValidationError):
            nextStep(message=ANSWER, next="elsewhere")


class TestRefusal:
    """A pick OpenAI hands back as a refusal: taken if it is an answer,
    gone past if it is not - never a failed run."""

    def testAnAnswerGivenAsARefusalIsTaken(self, builtModels, caplog):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.refusal = json.dumps(
            {"message": "A handoff, please.", "next": HANDOFF_ID}
        )

        with caplog.at_level(logging.WARNING):
            added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert added == [AIMessage("A handoff, please.")]
        assert picked == HANDOFF_ID
        assert "gave its answer as a refusal" in caplog.text

    def testATrueRefusalGoesOnToTheFirstChoiceNotTheOutput(
        self, builtModels, caplog
    ):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.refusal = "I'm sorry, I can't help with that."

        with caplog.at_level(logging.WARNING):
            added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert (added, picked) == ([], HANDOFF_ID)
        assert "was refused an answer" in caplog.text

    def testARefusedPickOutsideTheChoicesGoesOnToo(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.refusal = json.dumps({"message": "Out.", "next": "elsewhere"})

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert (added, picked) == ([], HANDOFF_ID)

    def testARefusalWithOnlyTheOutputToPickIsRaised(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.refusal = "I'm sorry, I can't help with that."

        with pytest.raises(OpenAIRefusalError):
            asyncio.run(
                node.choose(buildState(), {"output": "the end of the run."})
            )


class TestMeta:
    """A Muse model on Meta's Model API, called through LangChain's OpenAI
    chat model at Meta's own URL, with Meta's own key."""

    def testMetaHandlerReservesAMuseNodeOnMetasApi(self, builtModels):
        node = reserveReply(
            NodeManager(), "meta_chat", model="muse-ember-1.0"
        )

        assert type(node) is MetaChatNode
        [model] = builtModels
        assert model.model == "muse-ember-1.0"
        assert model.settings == {
            "model_provider": "openai",
            "base_url": "https://api.meta.ai/v1",
            "api_key": "platform-meta-key",
            "max_tokens": 1024,
            "timeout": 60,
            "temperature": 0.3,
            "reasoning_effort": "low",
        }

    def testItsReasoningIsTheConfigsOverMusesDefault(self, builtModels):
        reserveReply(
            NodeManager(),
            "meta_chat",
            model="muse-ember-1.0",
            reasoning_effort="minimal",
        )

        [model] = builtModels
        assert model.settings["reasoning_effort"] == "minimal"

    def testWithNoMetaKeyItIsRefusedAndOpenAIsKeyNeverSent(
        self, builtModels, monkeypatch
    ):
        serverConfig = ServerConfig(
            llmApiKeys={"openai": "platform-openai-key"}
        )
        monkeypatch.setattr(
            agentChatModel, "getServerConfig", lambda: serverConfig
        )

        with pytest.raises(ValueError, match="no API key"):
            reserveReply(NodeManager(), "meta_chat", model="muse-ember-1.0")
        assert builtModels == []

    def testAModelStillCallingToolsAnswersWithNoneBound(self, builtModels):
        node = reserveReply(
            NodeManager(), "meta_chat", model="muse-ember-1.0", calculator=True
        )
        [model] = builtModels
        model.sums = ["1 + 1"] * MAX_TOOL_ROUNDS

        answered = asyncio.run(node(buildState()))

        assert answered["answer"] == ANSWER
        assert model.offered == [([CALCULATOR_TOOL], {})]

    def testOpenAIIsAskedToAnswerWithItsToolsBoundAndNoneChosen(
        self, builtModels
    ):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.sums = ["1 + 1"] * MAX_TOOL_ROUNDS

        asyncio.run(node(buildState()))

        assert model.offered == [
            ([CALCULATOR_TOOL], {}),
            ([CALCULATOR_TOOL], {"tool_choice": "none"}),
        ]


class TestCalculatorWhenChoosing:
    """A node with the calculator working its sums out as it picks, in the
    same requests as its pick."""

    def testItsSumIsWorkedOutBeforeItsAnswer(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.sums = ["3 * 4500 + 1999"]
        model.pick = "output"

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        [call, result, answer] = added
        assert call.tool_calls[0]["args"] == {"expression": "3 * 4500 + 1999"}
        callId = call.tool_calls[0]["id"]
        assert result == ToolMessage("15499", tool_call_id=callId)
        assert (answer, picked) == (AIMessage(ANSWER), "output")
        assert model.received[1][-2:] == [call, result]

    def testWithNoSumItTakesOneRequest(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.pick = HANDOFF_ID

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert (added, picked) == ([AIMessage(ANSWER)], HANDOFF_ID)
        assert len(model.received) == 1
        assert model.offered == [([STRICT_CALCULATOR], WITH_TOOLS)]
        # The shape as its JSON schema, not a class, so the SDK leaves the
        # text Meta writes beside a tool call alone.
        assert model.shapes == [nextStepOf(CHOICES).model_json_schema()]

    def testAPickOutsideTheChoicesIsRefused(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.pick = "elsewhere"

        with pytest.raises(ValidationError):
            asyncio.run(node.choose(buildState(), CHOICES))

    def testWithoutTheCalculatorItIsOfferedNoTools(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.pick = "output"

        asyncio.run(node.choose(buildState(), CHOICES))

        assert model.offered == [(None, PLAIN)]

    def testAMuseNodeWorksItsSumsOutToo(self, builtModels):
        node = reserveReply(
            NodeManager(), "meta_chat", model="muse-ember-1.0", calculator=True
        )
        [model] = builtModels
        model.sums = ["2 * 1999"]
        model.pick = "output"

        added, _ = asyncio.run(node.choose(buildState(), CHOICES))

        callId = added[0].tool_calls[0]["id"]
        assert added[1] == ToolMessage("3998", tool_call_id=callId)

    def testANodeOffOpenAIsApiPicksWithoutIt(self, builtModels):
        node = reserveReply(
            NodeManager(),
            "gemini_chat",
            model="gemini-3.5-flash",
            calculator=True,
        )
        [model] = builtModels
        model.pick = "output"

        asyncio.run(node.choose(buildState(), CHOICES))

        assert model.offered == [(None, PLAIN)]

    def testAModelStillCallingIsAskedToPickWithWhatItHas(
        self, builtModels
    ):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.sums = ["1 + 1"] * MAX_TOOL_ROUNDS
        model.pick = "output"

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert len(added) == 2 * MAX_TOOL_ROUNDS + 1
        assert (added[-1], picked) == (AIMessage(ANSWER), "output")
        assert model.offered[-1] == (None, PLAIN)

    def testAnAnswerInNoShapeIsRaised(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.unshaped = True

        with pytest.raises(ValueError, match="Not in the shape"):
            asyncio.run(node.choose(buildState(), CHOICES))

    def testARefusalAfterASumKeepsTheSum(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.sums = ["1 + 1"]
        sumOnce = model.nextSum

        def nextSum() -> AIMessage | None:
            """The sum, then a refusal of the pick after it."""
            call = sumOnce()
            model.refusal = "I'm sorry, I can't help with that."
            return call

        model.nextSum = nextSum

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert [type(message) for message in added] == [
            AIMessage,
            ToolMessage,
        ]
        assert picked == HANDOFF_ID


def badRequest(code: str) -> BadRequestError:
    """A 400 from the provider, with `code`, as OpenAI's SDK raises it."""
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.meta.ai/v1")
    )
    return BadRequestError(
        "Error code: 400",
        response=response,
        body={"code": code, "message": "The response was filtered."},
    )


class TestContentFilter:
    """A pick the provider's content filter blocks - as Meta's does to
    harmless questions at times - goes on, as a true refusal does."""

    def testABlockedPickGoesOnToTheFirstChoiceNotTheOutput(
        self, builtModels, caplog
    ):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.error = badRequest("content_policy_violation")

        with caplog.at_level(logging.WARNING):
            added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert (added, picked) == ([], HANDOFF_ID)
        assert "was refused an answer" in caplog.text

    def testABlockedPickWithTheCalculatorGoesOnToo(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        [model] = builtModels
        model.error = badRequest("content_policy_violation")

        added, picked = asyncio.run(node.choose(buildState(), CHOICES))

        assert (added, picked) == ([], HANDOFF_ID)

    def testAnyOtherBadRequestIsRaised(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.error = badRequest("invalid_request")

        with pytest.raises(BadRequestError):
            asyncio.run(node.choose(buildState(), CHOICES))

    def testABlockWithOnlyTheOutputToPickIsRaised(self, builtModels):
        node = reserveReply(NodeManager())
        [model] = builtModels
        model.error = badRequest("content_policy_violation")

        with pytest.raises(BadRequestError):
            asyncio.run(
                node.choose(buildState(), {"output": "the end of the run."})
            )


class TestInLangGraph:
    """The node runs as a LangGraph node, and keeps nothing released."""

    def testRunsAsTheNodeOfAGraphUnderItsName(self, builtModels):
        nodeManager = NodeManager()
        reply = reserveReply(nodeManager)
        graph = StateGraph(MessagesState)
        graph.add_node(reply.name, reply)
        graph.add_edge(START, reply.name)
        graph.add_edge(reply.name, END)

        try:
            state = asyncio.run(graph.compile().ainvoke(buildState()))
        finally:
            nodeManager.releaseNode(reply)

        assert [message.content for message in state["messages"]] == [
            QUESTION,
            ANSWER,
        ]

    def testReleaseDeletesTheModelCredentialAndConfig(self, builtModels):
        nodeManager = NodeManager()
        reply = reserveReply(nodeManager)
        asyncio.run(reply(buildState()))

        nodeManager.releaseNode(reply)

        assert vars(reply) == RELEASED_NODE
