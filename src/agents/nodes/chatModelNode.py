"""Chat model nodes: answer the conversation in a graph's `messages`.

    reply = getNodeManager().reserveNode(
        "openai_chat",
        nodeId="473b3fd6-5886-40fc-bd5a-a5d414591bf2",
        name="reply",
        config={"model": "gpt-5.5", "system_prompt": "You are Acme's bot."},
    )
    graph.add_node(reply.nodeId, reply)

One node per provider in `LLM/configLLM.json`: `openai_chat`,
`gemini_chat`, `deepseek_chat`, `xai_chat` and `meta_chat`. They take no
credential: each calls its provider with the platform's key, as `LLM`
reads it from the server's configuration.

Configuring a node builds its chat model from the config it is reserved
with; deconfiguring it deletes the model along with the config. The
config picks:

* `model` - one of its provider's models in `configLLM.json`. Any other
  raises `KeyError` as the node is reserved, so no node type can run a
  model not listed there.
* `system_prompt` - optional; its class's `role` prompt in
  `systemPrompt.json` - `chatAgent` - when it is not set. Either is
  a base prompt:
  it may name the agent's details in double braces - `{{persona}}`,
  `{{businessName}}`, `{{name}}` - each filled in, as the node is
  configured, with the agent's own, which the agent hands the node
  in `agent`; see `agents.nodes.promptTemplate`. One the agent has
  no text for is left empty, and logged.
* `temperature`, `max_tokens` - optional; they replace the model's own
  settings from `configLLM.json`. OpenAI's gpt-5 models take only their
  default temperature, so LangChain drops any other. A reasoning model
  counts its reasoning in `max_tokens`.
* how much the model reasons before it answers - optional, its
  provider's own: `reasoning_effort` on OpenAI, Gemini and Meta -
  "none", "minimal", "low", "medium" or "high", as the model takes them;
  a gpt-6 model calls tools - a search, a pick - only at "none"; Meta's
  Muse always reasons, from "minimal" up, and at "max" unless told;
  `thinking` on DeepSeek - false to answer without thinking, which its
  forced tool calls, as a node picking where a run goes makes them, need.
* `calculator` - optional; true lets the model work out arithmetic
  with CALCULATOR_TOOL, exactly, as `agents.nodes.calculator` does,
  and tells it, after its prompt, to work out every sum so - as it
  answers, and, on OpenAI's API, as it picks where a run goes.
* `rag_search` - optional; true lets the model search the agent's
  knowledge base, the rag its record names, which the agent hands the
  node as it reserves it, in `rag`: `{"project_id", "rag_id"}`.
* `pick_limits` - optional, for a node with several edges out: the most
  times a run's model picks each node, by id. `{"<draft>": 3}` sends a
  run back to draft three times at most.

The agent hands every node its objectives besides answering, with the
helper context built for each, in OBJECTIVE_CONTEXT: a node whose class
`servesObjectives` tells its model of them after its prompt, as
`objectivesOf` words it - not a guard, nor a knowledge gap node.

Nothing else in the config reaches the model's settings: a `base_url`,
say, would send the platform's key somewhere else. A call sends the
system prompt - how the run's `channel` shows a reply after it, its
`formatOf`, so a reply is Markdown on the web and WhatsApp's own on
WhatsApp, and may offer options to tap where the channel sends them;
see `agents.nodes.channelFormat`; told only to a node whose reply may
reach the customer, not one picking among nodes it hands on to, a
reviewer - then the conversation's chat history
- its summary after the prompt, its messages next, as `chatHistoryNode`
keeps them - then
every message in the state; it adds the model's answer to `messages`,
and keeps it as the run's `answer`, until a node answers after it.

A node with `rag` binds RAG_TOOL: the model may search the rag, a query
at a time, and answers from what it found; a node with `calculator`
binds CALCULATOR_TOOL too, or alone. Each call of a tool, and its
result, is added to `messages` before the answer, so the nodes after
it read what the answer was made of. A model still calling tools
after MAX_TOOL_ROUNDS rounds is asked to answer with what it has: with
its tools bound and `tool_choice` "none", or, on a provider that takes
no such choice - Meta's - with none bound.

`choose` sends the same, for a node with several edges out, and has the
model answer as structured output, in the shape `nextStepOf` gives: its
answer, and the id of the node the conversation goes on to, out of the
choices it is given - so it can pick none but those, through
`pickNextStep`, which takes an answer OpenAI hands back as a refusal,
and goes on past a true refusal, so neither fails the run. A node with
`calculator` on OpenAI's API - OpenAI's or Meta's - may call it in the
same requests, before it answers, so a guard answering with a sum works
it out. It hands back the messages the node adds - its sums and the
answer; a guard's search too, see `agents.nodes.guardNode`, whose class
`searchesWhilePicking` - and the pick. A graph runs such a node as a
`ChoosingNode`, which adds them to `messages` - not as the run's answer:
a picking node steers the run, as a reviewer saying what to change does
- and sends the run on to the node picked. It counts
its picks in its `nodeDetails`, `{"picks": {nodeId: count}}`, and offers
its model no node it has picked as often as its `pick_limits` say; with
one node left to pick, the model is not asked, and the run goes on
there - a reviewer that has sent a reply back as often as it may passes
the next one unread.
"""

import logging
import math
from collections.abc import Awaitable, Callable
from typing import ClassVar, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai.chat_models.base import OpenAIRefusalError
from langgraph.types import Command
from openai import BadRequestError
from pydantic import BaseModel, Field, ValidationError, create_model

from agents.nodes.calculator import (
    CALCULATOR_ABOUT,
    CALCULATOR_TOOL,
    CALCULATOR_TOOL_NAME,
    calculate,
)
from agents.nodes.channelFormat import formatOf
from agents.nodes.chatHistoryNode import historyMessagesOf, summaryOf
from agents.nodes.credential import Credential
from agents.nodes.nodeBase import NodeBase
from agents.nodes.promptTemplate import (
    AGENT_DETAILS,
    OBJECTIVE_CONTEXT,
    fillPrompt,
    objectivesOf,
)
from agents.nodes.specialNodes import OUTPUT_NODE_ID, awaitChatHistory
from documentProcessing.service import searchRag
from LLM import ChatModel, buildChatModel

LOGGER = logging.getLogger(__name__)

# The role whose system prompt is used when a node's config has none.
DEFAULT_ROLE = "chatAgent"

# The settings a node's config may change; the model's other settings are
# its own, from configLLM.json.
CONFIG_SETTINGS = ("temperature", "max_tokens")

# What a model picking where the conversation goes next reads of the two
# parts of its answer.
MESSAGE_ABOUT = "Your answer, added to the conversation."
NEXT_ABOUT = "Where the conversation goes next: the id of one of these."

# What a model reads of the summary of the conversation before its
# messages, after its system prompt.
SUMMARY_ABOUT = "The conversation before the messages below, summarised:"

# The config key of the most times a node picks each node it may.
PICK_LIMITS = "pick_limits"

# The tool a node with a rag searches it with, in LangChain's tool
# format; and the rounds of searches a model may make before it answers.
RAG_TOOL_NAME = "search_knowledge_base"
RAG_TOOL = {
    "type": "function",
    "function": {
        "name": RAG_TOOL_NAME,
        "description": (
            "Search the knowledge base: the parts of its documents that "
            "best answer the query."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, in a few words.",
                }
            },
            "required": ["query"],
        },
    },
}
# The rounds of tool calls - searches, sums - a model may make before
# it answers: a sum that needs a search's figure takes a round each.
MAX_TOOL_ROUNDS = 5
# The config key that gives a node the calculator.
CALCULATOR = "calculator"
NOTHING_FOUND = "Nothing in the knowledge base answers it."
# The code of a request a provider's content filter blocks.
CONTENT_FILTERED = "content_policy_violation"


def nextStepOf(choices: dict[str, str]) -> type[BaseModel]:
    """The shape a model answers in to pick one of `choices` - their ids,
    each with what the model reads of it: its answer, and the id it
    picks, which can be none but theirs."""
    choicesAbout = [
        f"{choiceId}: {about}" for choiceId, about in choices.items()
    ]
    return create_model(
        "NextStep",
        __doc__="Your answer, and where the conversation goes next.",
        message=(str, Field(description=MESSAGE_ABOUT)),
        next=(
            Literal[tuple(choices)],
            Field(description="\n".join([NEXT_ABOUT, *choicesAbout])),
        ),
    )


async def pickNextStep(
    llm,
    choices: dict[str, str],
    messages: list[BaseMessage],
    name: str,
    tools: list[dict] | None = None,
    callTool: Callable[[dict], Awaitable[str]] | None = None,
) -> tuple[list[BaseMessage], str | None, str]:
    """The model `llm`'s calls of its `tools`, its answer to `messages`,
    and its pick of `choices`, asked in the shape `nextStepOf` gives - for
    the node `name`, as the log names it.

    With `tools` - a calculator - the model may call them before it
    answers, in the same request as its answer, as `workOutNextStep` asks:
    each call, and its result from `callTool`, is handed back first, so
    the nodes after it read what the answer was made of. With none, the
    calls are none.

    OpenAI's structured outputs at times hand back a valid answer in the
    response's refusal, which LangChain raises as OpenAIRefusalError. A
    refusal that is an answer in the shape is taken as the answer. One
    that is not, and a request the provider's content filter blocks -
    Meta's blocks harmless questions at times - go on to the first choice
    that is not the output node - a guard is told to pass a message on
    when unsure - with no answer, None. Each is logged.

    Raises:
        OpenAIRefusalError: If a refusal is no answer, and every choice is
            the output node.
        BadRequestError: If the provider refuses the request for anything
            but its content filter, or it does and every choice is the
            output node.
    """
    shape = nextStepOf(choices)
    worked: list[BaseMessage] = []
    try:
        if tools:
            nextStep = await workOutNextStep(
                llm, shape, messages, tools, callTool, worked
            )
        else:
            nextStep = await llm.with_structured_output(shape).ainvoke(
                messages
            )
    except OpenAIRefusalError as refusal:
        try:
            nextStep = shape.model_validate_json(str(refusal))
        except ValidationError:
            return worked, None, goOnPast(refusal, choices, name)
        LOGGER.warning(
            "Node %r gave its answer as a refusal; taking its pick %r.",
            name,
            nextStep.next,
        )
    except BadRequestError as refused:
        if refused.code != CONTENT_FILTERED:
            raise
        return worked, None, goOnPast(refused, choices, name)
    return worked, nextStep.message, nextStep.next


def goOnPast(
    refusal: Exception, choices: dict[str, str], name: str
) -> str:
    """The first of `choices` that is not the output node, for the node
    `name` whose pick was refused, `refusal`: logged.

    Raises:
        Exception: `refusal`, if every choice is the output node.
    """
    goOn = next(
        (choice for choice in choices if choice != OUTPUT_NODE_ID), None
    )
    if goOn is None:
        raise refusal
    LOGGER.warning(
        "Node %r was refused an answer: %s. Going on to %r.",
        name,
        refusal,
        goOn,
    )
    return goOn


async def workOutNextStep(
    llm,
    shape: type[BaseModel],
    messages: list[BaseMessage],
    tools: list[dict],
    callTool: Callable[[dict], Awaitable[str]],
    worked: list[BaseMessage],
) -> BaseModel:
    """The model `llm`'s answer to `messages` in `shape`, once it has
    called its `tools` as it needs: each request lets it answer or call
    them, so a pick with no sum in it takes one request, as without them.
    Each call, and its result from `callTool`, is added to `worked`. A
    model still calling them after MAX_TOOL_ROUNDS rounds is asked to
    answer with what it has.

    OpenAI's SDK takes a structured answer only beside strict tools, and
    LangChain makes a tool strict only from its function, not from a tool
    already in OpenAI's format: so each is sent as its function, strict.
    Meta's API writes a line of text beside its tool calls, which the SDK,
    given the shape as a class, would read as the answer and fail on: so
    the shape goes as its JSON schema, and its answer is checked here,
    once there are no calls.

    Raises:
        Exception: The parsing error, if it answers in no shape.
        ValidationError: If its answer is not in the shape.
    """
    picker = llm.with_structured_output(
        shape.model_json_schema(),
        tools=[tool["function"] for tool in tools],
        include_raw=True,
        strict=True,
    )
    for _ in range(MAX_TOOL_ROUNDS):
        picked = await picker.ainvoke([*messages, *worked])
        answer = picked["raw"]
        if not answer.tool_calls:
            if picked["parsed"] is None:
                raise picked["parsing_error"]
            return shape.model_validate(picked["parsed"])
        worked.append(answer)
        for toolCall in answer.tool_calls:
            result = await callTool(toolCall)
            worked.append(ToolMessage(result, tool_call_id=toolCall["id"]))
    return await llm.with_structured_output(shape).ainvoke(
        [*messages, *worked]
    )


class ChatModelNode(NodeBase):
    """Answers the conversation with one of its provider's chat models."""

    # The provider, as configLLM.json and LangChain name it.
    provider: ClassVar[str] = ""
    # The config key of how much its models reason, as LangChain names
    # the setting; none, for a provider whose nodes do not set it.
    reasoningSetting: ClassVar[str | None] = None
    # Whether it searches its rag as it picks where the run goes, as a
    # guard does: a node that picks searches no rag, but such a node.
    searchesWhilePicking: ClassVar[bool] = False
    # Whether its model may call its calculator as it picks: one on
    # OpenAI's API, which takes tools with a structured answer.
    picksWithTools: ClassVar[bool] = False
    # Whether its provider takes tool_choice "none", asking for an answer
    # with the tools still bound; Meta's takes only "auto".
    takesNoToolChoice: ClassVar[bool] = True
    # Whether its model serves the agent's objectives besides answering,
    # told of them after its prompt.
    servesObjectives: ClassVar[bool] = True
    # The role in `systemPrompt.json` whose prompt it sends when its
    # config has none.
    role: ClassVar[str] = DEFAULT_ROLE

    def __init__(self, nodeId: str, name: str) -> None:
        """The template node `nodeId`, named `name`, with no chat model
        until it is configured."""
        super().__init__(nodeId, name)
        self.chatModel: ChatModel | None = None
        # Its system prompt, filled in with the agent's details.
        self.systemPrompt: str | None = None

    def configure(
        self,
        credential: Credential | None = None,
        config: dict | None = None,
    ) -> None:
        """Take the config, build the chat model it picks, and fill
        its system prompt in with the agent's details.

        Raises:
            KeyError: If the config names no model, or one `configLLM.json`
                does not list for the provider.
        """
        super().configure(credential, config)
        overrides = {
            setting: self.config[setting]
            for setting in CONFIG_SETTINGS
            if setting in self.config
        }
        overrides.update(self.reasoningOverrides())
        self.chatModel = buildChatModel(
            self.role, self.provider, self.config["model"], overrides
        )
        self.systemPrompt = self.filledPrompt(
            self.config.get("system_prompt") or self.chatModel.systemPrompt
        )
        if self.config.get(CALCULATOR):
            self.systemPrompt = f"{self.systemPrompt}\n\n{CALCULATOR_ABOUT}"
        objectives = objectivesOf(self.config.get(OBJECTIVE_CONTEXT))
        if objectives and self.servesObjectives:
            self.systemPrompt = f"{self.systemPrompt}\n\n{objectives}"

    def filledPrompt(self, prompt: str) -> str:
        """`prompt`, its placeholders filled in with the agent's
        details, as the config holds them; one the agent has no text
        for left empty, and logged."""
        filled, missing = fillPrompt(
            prompt, self.config.get(AGENT_DETAILS, {})
        )
        if missing:
            LOGGER.warning(
                "The prompt of node %r names %s, which its agent has "
                "no text for: left empty.",
                self.name,
                ", ".join(missing),
            )
        return filled

    def reasoningOverrides(self) -> dict:
        """The model's settings for how much it reasons, as the config
        says: its `reasoningSetting`, if the config has it."""
        if self.reasoningSetting not in self.config:
            return {}
        return {self.reasoningSetting: self.config[self.reasoningSetting]}

    def deconfigure(self) -> None:
        """Delete the chat model and its prompt, then the credential
        and config."""
        self.chatModel = None
        self.systemPrompt = None
        super().deconfigure()

    async def __call__(self, state: dict) -> dict:
        """Add the model's answer to the conversation in `messages` - its
        calls of its tools before it, if it has any - and keep it as the
        run's answer."""
        messages = await self._messagesFor(state)
        if self.toolsOf():
            added = await self._answerWithTools(messages)
        else:
            added = [await self.chatModel.llm.ainvoke(messages)]
        return {"messages": added, "answer": added[-1].text}

    def toolsOf(self) -> list[dict]:
        """The tools its model may call: RAG_TOOL, with a rag to search,
        and CALCULATOR_TOOL, with the calculator."""
        tools = []
        if self.config.get("rag"):
            tools.append(RAG_TOOL)
        if self.config.get(CALCULATOR):
            tools.append(CALCULATOR_TOOL)
        return tools

    async def _answerWithTools(
        self, messages: list[BaseMessage]
    ) -> list[BaseMessage]:
        """The model's calls of its tools, each with its result, then its
        answer: the messages it adds to `messages`."""
        tools = self.toolsOf()
        added: list[BaseMessage] = []
        caller = self.chatModel.llm.bind_tools(tools)
        for _ in range(MAX_TOOL_ROUNDS):
            answer = await caller.ainvoke([*messages, *added])
            added.append(answer)
            if not answer.tool_calls:
                return added
            for toolCall in answer.tool_calls:
                result = await self._callTool(toolCall)
                added.append(
                    ToolMessage(result, tool_call_id=toolCall["id"])
                )
        answerer = self.chatModel.llm
        if self.takesNoToolChoice:
            answerer = answerer.bind_tools(tools, tool_choice="none")
        added.append(await answerer.ainvoke([*messages, *added]))
        return added

    async def _callTool(self, toolCall: dict) -> str:
        """What a call of one of its tools gives, as the model reads it:
        a search's parts found, a sum's value - or, for a tool it does
        not have, that it has none."""
        if toolCall["name"] == CALCULATOR_TOOL_NAME and self.config.get(
            CALCULATOR
        ):
            expression = toolCall["args"].get("expression")
            result = calculate(expression)
            LOGGER.info(
                "Node %r calculated %r: %s", self.name, expression, result
            )
            return result
        if toolCall["name"] == RAG_TOOL_NAME and self.config.get("rag"):
            return await self._search(toolCall)
        return f"No tool {toolCall['name']!r}; call one you were given."

    async def _search(self, toolCall: dict) -> str:
        """What the rag holds for the query of `toolCall`, as the model
        reads it: the text of each part found, closest first."""
        query = toolCall["args"].get("query")
        if toolCall["name"] != RAG_TOOL_NAME or not isinstance(query, str):
            return f"No search but {RAG_TOOL_NAME}, given a query."
        rag = self.config["rag"]
        found = await searchRag(rag["project_id"], rag["rag_id"], query)
        if "error" in found:
            return found["error"]
        texts = [match["text"] for match in found["matches"]]
        return "\n\n".join(texts) or NOTHING_FOUND

    async def choose(
        self, state: dict, choices: dict[str, str]
    ) -> tuple[list[BaseMessage], str]:
        """The messages the node adds - the model's answer to the
        conversation - and the id of the one of `choices` it picks for
        the conversation to go on to.

        `choices` holds the ids of the nodes it may pick, each with what
        the model reads of it. A node with `calculator`, whose class
        `picksWithTools`, may work its sums out first: its calls and their
        results come before its answer.
        """
        # Its answer reaches the customer only if it may pick the output
        # node - a guard turning a message away - not a reviewer's note.
        toCustomer = OUTPUT_NODE_ID in choices
        tools = []
        if self.picksWithTools and self.config.get(CALCULATOR):
            tools.append(CALCULATOR_TOOL)
        worked, message, nextNodeId = await pickNextStep(
            self.chatModel.llm,
            choices,
            await self._messagesFor(state, toCustomer),
            self.name,
            tools,
            self._callTool,
        )
        answered = [] if message is None else [AIMessage(message)]
        return [*worked, *answered], nextNodeId

    async def _messagesFor(
        self, state: dict, toCustomer: bool = True
    ) -> list[BaseMessage]:
        """What the model is sent: the system prompt - how the run's
        channel shows a reply after it, if the reply may reach the
        customer - the summary of the conversation's chat history, its
        messages, then every message in `state` - once the history is
        loaded."""
        await awaitChatHistory()
        chatHistory = state.get("chatHistory", {})
        systemPrompt = self.systemPrompt
        channelFormat = formatOf(state.get("channel")) if toCustomer else ""
        if channelFormat:
            systemPrompt = f"{systemPrompt}\n\n{channelFormat}"
        summary = summaryOf(chatHistory)
        if summary:
            systemPrompt = f"{systemPrompt}\n\n{SUMMARY_ABOUT}\n{summary}"
        return [
            SystemMessage(systemPrompt),
            *historyMessagesOf(chatHistory),
            *state["messages"],
        ]


class OpenAIChatNode(ChatModelNode):
    """A chat model node on OpenAI."""

    handler = "openai_chat"
    provider = "openai"
    reasoningSetting = "reasoning_effort"
    picksWithTools = True
    description = "Answers the conversation with an OpenAI chat model."


class GeminiChatNode(ChatModelNode):
    """A chat model node on Google's Gemini."""

    handler = "gemini_chat"
    provider = "google_genai"
    reasoningSetting = "reasoning_effort"
    description = "Answers the conversation with a Google Gemini chat model."


class DeepSeekChatNode(ChatModelNode):
    """A chat model node on DeepSeek."""

    handler = "deepseek_chat"
    provider = "deepseek"
    description = "Answers the conversation with a DeepSeek chat model."

    def reasoningOverrides(self) -> dict:
        """DeepSeek's thinking, on or off as the config's `thinking` says:
        sent in the request's body, as DeepSeek's API takes it."""
        if "thinking" not in self.config:
            return {}
        thinking = "enabled" if self.config["thinking"] else "disabled"
        return {"extra_body": {"thinking": {"type": thinking}}}


class XAIChatNode(ChatModelNode):
    """A chat model node on xAI."""

    handler = "xai_chat"
    provider = "xai"
    description = "Answers the conversation with an xAI Grok chat model."


class MetaChatNode(ChatModelNode):
    """A chat model node on Meta's Model API: a Muse model, called over
    its OpenAI-compatible API."""

    handler = "meta_chat"
    provider = "meta"
    reasoningSetting = "reasoning_effort"
    picksWithTools = True
    takesNoToolChoice = False
    description = "Answers the conversation with a Meta Muse chat model."


class ChoosingNode:
    """A chat model node with several edges out, run so that it picks
    which of the nodes they lead to the run goes on to - each as often as
    its `pick_limits` let it.

        graph.add_node(
            node.nodeId,
            ChoosingNode(node, choices),
            destinations=tuple(choices),
        )
    """

    def __init__(self, node: ChatModelNode, choices: dict[str, str]) -> None:
        """`node`, picking out of `choices`: the ids of the nodes its edges
        lead to, each with what its model reads of that node."""
        self.node = node
        self.nodeId = node.nodeId
        self.choices = choices

    async def __call__(self, state: dict) -> Command:
        """The node's messages added to the conversation, the pick
        counted, and the run sent on to the node it picked: one of those
        it has picked fewer times than its limits say. With one of them
        left, the node is not asked: the run goes on there."""
        picks = state["nodeDetails"].get(self.nodeId, {}).get("picks", {})
        limits = self.node.config.get(PICK_LIMITS, {})
        choices = {
            choiceId: about
            for choiceId, about in self.choices.items()
            if picks.get(choiceId, 0) < limits.get(choiceId, math.inf)
        }
        update = {}
        if len(choices) == 1:
            [nextNodeId] = choices
        else:
            added, nextNodeId = await self.node.choose(state, choices)
            update["messages"] = added
        picks = {**picks, nextNodeId: picks.get(nextNodeId, 0) + 1}
        update["nodeDetails"] = {self.nodeId: {"picks": picks}}
        return Command(goto=nextNodeId, update=update)
