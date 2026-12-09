"""Route declarations for the agent endpoints.

An agent's record is made by the platform. It is configured by a member
of its project, so those endpoints are scoped to an account and a
project, as the rag endpoints are:

    POST /agents/{accountUuid}/{projectId}/{agentId}/rag   give it a rag
    POST /agents/{accountUuid}/{projectId}/{agentId}/objectiveContext
        its objectives besides answering - secondary, market research:
        a helper context built for each from its rag, which its chat
        models then read, handed back

An agent is for public use, so it is asked under its project, with no
account:

    POST /agents/{projectId}/{agentId}/query   the agent's answer
    POST /agents/{agentId}/warmup              have it ready, by id alone

There is no stop: a query builds the agent if it is not kept, and a
warm-up builds it ahead of the query - `available` if kept, `creating`
if being built. A query may name its conversation by a `convoId`, and goes on
with it - or starts it - keeping its chat history.

The query URL is the agent's webhook too, for every provider, named by
`channel` - so there is no URL to make for one:

    POST /agents/{projectId}/{agentId}/query?channel=whatsapp
    POST /agents/{projectId}/{agentId}/query?channel=line
        the provider's event: taken at once, its messages answered in
        the background and sent back through the provider

An agent with no enabled trigger of the provider is "Page not found.".
A provider's check of the webhook - WhatsApp's GET with
`hub.challenge`, LINE's Verify - is answered by another server, not
here.
"""

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from agents import service
from agents.model import (
    ConfigureRagRequest,
    ConfigureRagResponse,
    ObjectiveContextRequest,
    ObjectiveContextResponse,
    ProviderEventResponse,
    QueryAgentRequest,
    QueryAgentResponse,
    WarmUpAgentResponse,
)

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/agents", tags=["agents"])

# What a caller is told when a handler breaks: never the exception itself,
# which goes to the log instead.
INTERNAL_ERROR_DETAIL = "Internal server error."

STATUS_INTERNAL_ERROR = 500
STATUS_INVALID = 422
ERROR_STATUS_CODES = {
    service.ERROR_NOT_FOUND: 404,
    service.ERROR_FORBIDDEN: 403,
    service.ERROR_CONFLICT: 409,
}


# The query's body, as the query route documents it: it reads the body
# itself, as a query, or as a provider's event.
QUERY_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": QueryAgentRequest.model_json_schema()
            }
        },
    }
}


def invalidBodyOf(error: ValidationError) -> str:
    """What is wrong with a query's body, field by field."""
    return "Invalid query: " + "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'body'}: "
        f"{item['msg']}"
        for item in error.errors()
    )


def errorResponse(statusCode: int, message: str) -> JSONResponse:
    """The error, handed back to the caller rather than raised at them.

    Returning a `JSONResponse` sends the body as it is: a route's
    `response_model` describes a success, and is not applied to it.
    """
    return JSONResponse(status_code=statusCode, content={"error": message})


def toResponse(result: dict) -> dict | JSONResponse:
    """The service's result, or the error it reported."""
    if "errorKind" in result:
        return errorResponse(
            ERROR_STATUS_CODES[result["errorKind"]], result["error"]
        )
    return result


def logRequest(request: Request, parameters: dict) -> None:
    """Log which route `request` reached, and the parameters it carried."""
    LOGGER.info(
        "%s %s received: %s", request.method, request.url.path, parameters
    )


def logResponse(
    request: Request, response: dict | JSONResponse
) -> dict | JSONResponse:
    """Log what the route answers `request` with, then hand it back."""
    if isinstance(response, JSONResponse):
        LOGGER.info(
            "%s %s answered %s: %s",
            request.method,
            request.url.path,
            response.status_code,
            response.body.decode(),
        )
    else:
        LOGGER.info(
            "%s %s answered: %s", request.method, request.url.path, response
        )
    return response


@router.post(
    "/{agentId}/warmup",
    response_model=WarmUpAgentResponse,
    summary="Warm up an agent",
    description=(
        "Have the agent ready before its first message, by its id alone. "
        "`available`: this server keeps it, and it answers at once, "
        "however many queries it is running. `creating`: it is being "
        "built in the background, and a query now waits for the same "
        "build."
    ),
)
async def warmUpAgent(request: Request, agentId: str) -> dict | JSONResponse:
    """The agent, kept or being built, for anyone who asks."""
    logRequest(request, {"agentId": agentId})
    try:
        warmed = await service.warmUpAgent(agentId)
    except Exception:
        LOGGER.exception("Warming up agent %s failed.", agentId)
        return logResponse(
            request,
            errorResponse(STATUS_INTERNAL_ERROR, INTERNAL_ERROR_DETAIL),
        )
    return logResponse(request, toResponse(warmed))


@router.post(
    "/{accountUuid}/{projectId}/{agentId}/rag",
    response_model=ConfigureRagResponse,
    summary="Configure an agent's rag",
)
async def configureRag(
    request: Request,
    accountUuid: str,
    projectId: str,
    agentId: str,
    ragConfig: ConfigureRagRequest,
) -> dict | JSONResponse:
    """Give an agent of an account's project a rag of the project, as its
    knowledge base."""
    logRequest(
        request,
        {
            "accountUuid": accountUuid,
            "projectId": projectId,
            "agentId": agentId,
            **ragConfig.model_dump(mode="json"),
        },
    )
    try:
        configured = await service.configureRag(
            accountUuid, projectId, agentId, str(ragConfig.ragId)
        )
    except Exception:
        LOGGER.exception("Configuring the rag of agent %s failed.", agentId)
        return logResponse(
            request,
            errorResponse(STATUS_INTERNAL_ERROR, INTERNAL_ERROR_DETAIL),
        )
    return logResponse(request, toResponse(configured))


@router.post(
    "/{accountUuid}/{projectId}/{agentId}/objectiveContext",
    response_model=ObjectiveContextResponse,
    summary="Build an agent's objective context",
    description=(
        "For each objective given - secondary, market research - a chat "
        "model searches the agent's rag and writes a helper context, 500 "
        "tokens at most: saved for the agent's chat models to read as "
        "they answer, in place of any it had, and handed back. The agent "
        "needs its rag first."
    ),
)
async def buildObjectiveContext(
    request: Request,
    accountUuid: str,
    projectId: str,
    agentId: str,
    objectives: ObjectiveContextRequest,
) -> dict | JSONResponse:
    """Build, save and hand back the helper context of each objective of
    an agent of an account's project, from its rag."""
    logRequest(
        request,
        {
            "accountUuid": accountUuid,
            "projectId": projectId,
            "agentId": agentId,
            **objectives.model_dump(),
        },
    )
    try:
        built = await service.buildObjectiveContext(
            accountUuid,
            projectId,
            agentId,
            objectives.model_dump(exclude_none=True),
        )
    except Exception:
        LOGGER.exception(
            "Building the objective context of agent %s failed.", agentId
        )
        return logResponse(
            request,
            errorResponse(STATUS_INTERNAL_ERROR, INTERNAL_ERROR_DETAIL),
        )
    return logResponse(request, toResponse(built))


@router.post(
    "/{projectId}/{agentId}/query",
    response_model=QueryAgentResponse,
    summary="Query an agent",
    description=(
        "With no `channel`, the body is a query, and the answer comes "
        "back. With one - `whatsapp` or `line` - the body is that "
        "channel's event: it is taken at once, and the agent's answers "
        "are sent back through the channel."
    ),
    openapi_extra=QUERY_BODY,
)
async def queryAgent(
    request: Request,
    projectId: str,
    agentId: str,
    channel: str | None = None,
) -> dict | JSONResponse:
    """The agent's answer to the message, in the conversation named, if
    any; the agent is built if not kept. With a `channel`, its event,
    taken."""
    if channel is not None:
        return await receiveProviderEvent(
            request, projectId, agentId, channel
        )
    try:
        agentQuery = QueryAgentRequest.model_validate_json(
            await request.body()
        )
    except ValidationError as error:
        return logResponse(
            request, errorResponse(STATUS_INVALID, invalidBodyOf(error))
        )
    logRequest(
        request,
        {
            "projectId": projectId,
            "agentId": agentId,
            **agentQuery.model_dump(),
        },
    )
    convoId = agentQuery.convoId and str(agentQuery.convoId)
    try:
        answered = await service.queryAgent(
            projectId, agentId, agentQuery.message, convoId
        )
    except Exception:
        LOGGER.exception("Querying agent %s failed.", agentId)
        return logResponse(
            request,
            errorResponse(STATUS_INTERNAL_ERROR, INTERNAL_ERROR_DETAIL),
        )
    return logResponse(request, toResponse(answered))


async def receiveProviderEvent(
    request: Request, projectId: str, agentId: str, provider: str
) -> JSONResponse:
    """The provider's event for the agent, taken: its messages, answered
    in the background and sent back through the provider."""
    body = await request.body()
    logRequest(
        request,
        {
            "projectId": projectId,
            "agentId": agentId,
            "channel": provider,
            "bodyBytes": len(body),
        },
    )
    try:
        received = await service.receiveProviderEvent(
            projectId, agentId, provider, body, dict(request.headers)
        )
    except Exception:
        LOGGER.exception(
            "Taking a %s event for agent %s failed.", provider, agentId
        )
        return logResponse(
            request,
            errorResponse(STATUS_INTERNAL_ERROR, INTERNAL_ERROR_DETAIL),
        )
    response = toResponse(received)
    if isinstance(response, JSONResponse):
        return logResponse(request, response)
    return logResponse(
        request,
        JSONResponse(content=ProviderEventResponse(**received).model_dump()),
    )
