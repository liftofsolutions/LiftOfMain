"""Request and response models for the agent endpoints."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class ObjectiveContextRequest(BaseModel):
    """The agent's objectives besides answering: a helper context is built
    for each one given, from its rag."""

    secondaryObjective: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "What else the agent is after as it answers: something to "
            "offer, recommend or bring up."
        ),
    )
    marketResearchObjective: str | None = Field(
        default=None,
        min_length=1,
        description="What the agent learns from customers as it answers.",
    )

    @model_validator(mode="after")
    def checkAnObjectiveIsGiven(self) -> "ObjectiveContextRequest":
        """Refuse a request with no objective."""
        if not (self.secondaryObjective or self.marketResearchObjective):
            raise ValueError(
                "Give secondaryObjective, marketResearchObjective or both."
            )
        return self


class ObjectiveContext(BaseModel):
    """An objective, and the helper context built for it."""

    objective: str
    context: str


class ObjectiveContextResponse(BaseModel):
    """The agent, and each objective it was given, with its helper
    context: what its chat models now read to serve it."""

    agentId: str
    secondaryObjective: ObjectiveContext | None = None
    marketResearchObjective: ObjectiveContext | None = None


class ConfigureRagRequest(BaseModel):
    """The rag of the project the agent searches."""

    ragId: UUID = Field(description="A rag of the project, ready.")


class ConfigureRagResponse(BaseModel):
    """The agent, and the rag it searches."""

    agentId: str
    ragId: str


class QueryAgentRequest(BaseModel):
    """What to ask the agent, and in which conversation, if any."""

    message: str = Field(min_length=1, description="The message to answer.")
    convoId: UUID | None = Field(
        default=None,
        description=(
            "The conversation to go on with, or start; without one, the "
            "message is of no conversation."
        ),
    )


class ProviderEventResponse(BaseModel):
    """A provider's event, taken: its messages are answered in the
    background, and the answers sent back through the provider."""

    status: str
    messages: int


class WarmUpAgentResponse(BaseModel):
    """What a warm-up found the agent: `available` - kept, answering at
    once, however many queries it is running - or `creating`, being
    built in the background."""

    agentId: str
    status: Literal["available", "creating"]


class QueryAgentResponse(BaseModel):
    """The agent's answer, and the conversation it was given in."""

    agentId: str
    convoId: str | None
    answer: str
