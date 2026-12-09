"""The knowledge gap node: once a turn is answered, what the business's
own information lacked to answer it - for the business to fill in.

    input -> guard -> support -> gaps -> history -> output
               |
               +-> output   (turned away: no gaps looked for)

A business seldom gives its agent all a customer asks: a check-in time,
a refund rule, a price for children. After the run has replied - it
`runsAfterReply`, so the customer never waits on it - the node's model
reads the turn as one text, `turnOf`: the conversation before it - the
last HISTORY_TURNS turns of its chat history, enough for a follow-up
to read as one, no summary of older ones - the customer's message and
the answer given,
and judges the answer - where it said it did not know,
stayed vague or answered only part, the information lacked something.
It reads nothing the rag's searches found: a whole document, at times,
costs far more than the judgment needs. It answers in KNOWLEDGE_GAPS'
shape: each gap the `question` the customer wanted answered, and
`whatToAdd` to the business's information to answer it; none, when the
information held all that was asked. Anything a customer of the
business could fairly ask it counts - not what it sells alone - so
the model is told what the business is, `businessOf` the agent's
details: its business's name, its own name, its description and its
main goal, each the agent has, after its prompt.

The gaps go into the run's `knowledgeGaps`, as `{"question",
"what_to_add"}`, which the agent saves once the run ends, under the
agent, in the conversation's document - see `agentStore`. A turn whose
check fails is logged, and has no gaps: the turn, and its chat history,
are saved all the same.

It goes before the history node, as above: after it, the history
would hold the turn already, and the model read it twice.

Its config is an `openai_chat` node's - `model`, `system_prompt`,
`reasoning_effort` - its prompt, unless the config has one, the
`knowledgeGap` role's in `systemPrompt.json`; either a base prompt the
agent's details fill in, as any chat model node's is.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.nodes.chatHistoryNode import transcriptOf
from agents.nodes.chatModelNode import OpenAIChatNode
from agents.nodes.credential import Credential
from agents.nodes.promptTemplate import AGENT_DETAILS
from agents.nodes.specialNodes import answerOf, awaitChatHistory

LOGGER = logging.getLogger(__name__)

# The role whose system prompt the node sends, unless its config has one.
KNOWLEDGE_GAP_ROLE = "knowledgeGap"
# The state key a run's gaps are kept in, for the agent to save.
KNOWLEDGE_GAPS = "knowledgeGaps"
# What the model reads before what it is told of the business, and the
# agent's details it is told, each with its label.
BUSINESS_ABOUT = "The business this chat is for:"
# What the model reads before the conversation before the turn, and
# the turns of it it reads: each a message and its answer.
HISTORY_ABOUT = "The conversation before this turn:"
HISTORY_TURNS = 5
BUSINESS_DETAILS = (
    ("businessName", "Business"),
    ("name", "Its agent"),
    ("description", "About it"),
    ("primaryObjective", "Its agent's main goal"),
)


class KnowledgeGap(BaseModel):
    """One thing the business's information lacked to answer the
    customer."""

    question: str = Field(
        description="What the customer wanted to know, as one question."
    )
    whatToAdd: str = Field(
        description=(
            "What the business should add to its information to answer "
            "it, specific."
        )
    )


class KnowledgeGapsFound(BaseModel):
    """What the business's information lacked to answer the turn: no
    gaps, when it held all that was asked."""

    gaps: list[KnowledgeGap]


def businessOf(details: dict) -> str:
    """What the model is told of the business: each of BUSINESS_DETAILS
    the agent's `details` hold text for, under BUSINESS_ABOUT; nothing,
    if they hold none."""
    lines = [
        f"- {label}: {details[key].strip()}"
        for key, label in BUSINESS_DETAILS
        if isinstance(details.get(key), str) and details[key].strip()
    ]
    return "\n".join([BUSINESS_ABOUT, *lines]) if lines else ""


def turnOf(state: dict) -> str:
    """The turn, as the model reads it: the conversation before it, if
    any - its chat history's last HISTORY_TURNS turns - the customer's
    message, and the answer given."""
    messages = state.get("chatHistory", {}).get("messages", [])
    before = transcriptOf(None, messages[-2 * HISTORY_TURNS :])
    parts = [
        f"The customer's message:\n{state['inputMessage']}",
        f"The answer the customer was given:\n{answerOf(state)}",
    ]
    if before:
        parts.insert(0, f"{HISTORY_ABOUT}\n{before}")
    return "\n\n".join(parts)


class KnowledgeGapNode(OpenAIChatNode):
    """Finds what the business's information lacked to answer a turn."""

    handler = "openai_knowledge_gap"
    description = "Finds what the business's information lacked."
    runsAfterReply = True
    servesObjectives = False
    role = KNOWLEDGE_GAP_ROLE

    def configure(
        self,
        credential: Credential | None = None,
        config: dict | None = None,
    ) -> None:
        """Build the model and fill its prompt in, as a chat model node
        does, then add what it is told of the business.

        Raises:
            KeyError: If the config names no model, or one
                `configLLM.json` does not list.
        """
        super().configure(credential, config)
        business = businessOf(self.config.get(AGENT_DETAILS, {}))
        if business:
            self.systemPrompt = f"{self.systemPrompt}\n\n{business}"

    async def __call__(self, state: dict) -> dict:
        """The turn's gaps, in KNOWLEDGE_GAPS - none, if the check
        fails, which is logged - once the chat history is loaded."""
        await awaitChatHistory()
        try:
            found = await self.chatModel.llm.with_structured_output(
                KnowledgeGapsFound
            ).ainvoke(
                [SystemMessage(self.systemPrompt), HumanMessage(turnOf(state))]
            )
        except Exception:
            LOGGER.exception(
                "Node %r could not look for knowledge gaps; the turn has "
                "none.",
                self.name,
            )
            return {KNOWLEDGE_GAPS: []}
        gaps = [
            {
                "question": gap.question.strip(),
                "what_to_add": gap.whatToAdd.strip(),
            }
            for gap in found.gaps
            if gap.question.strip() and gap.whatToAdd.strip()
        ]
        if gaps:
            LOGGER.info(
                "Node %r found %s knowledge gaps: %s",
                self.name,
                len(gaps),
                [gap["question"] for gap in gaps],
            )
        return {KNOWLEDGE_GAPS: gaps}
