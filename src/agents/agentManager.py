"""The agents this process keeps, and the queries they answer.

    reply = await getAgentManager().query(projectId, agentId, "Hi!")
    reply = await getAgentManager().query(
        projectId, agentId, "And then?", convoId
    )
    status = getAgentManager().warmUp(projectId, agentId)  # "available"

`query` answers a message with the agent `agentId` of `projectId`, which
`getAgent` hands it: the agent kept, used as it is, else one loaded -
read from its record and built - and kept; in the conversation named,
if any. An agent is never stopped as a step of its own, and is loaded
when a query needs it and none is kept - or ahead of its queries, by
`warmUp`, which answers AGENT_AVAILABLE for an agent kept and
AGENT_CREATING for one it starts loading, in the background. It is
loaded once: queries and warm-ups at once for an agent not kept all
share the one load, rather than each loading it.

One kept agent answers any number of queries at once: each run has a
state of its own - its message, its conversation's chat history, its
reply - and its nodes keep nothing of a run, so a busy agent is
available, and no second one is ever built for it.

An agent is a big object - its graph, and its nodes with their models -
so the manager keeps up to `maxAgents` of them - MAX_AGENTS unless it is
built with another limit - in an LRU of its own: a query makes its agent
the most recently used, and keeping one past the limit drops the least
recently used. The manager holds the only lasting reference to an
agent, so a dropped one is destroyed as soon as its running queries are
answered, as `agents.agent` says: its destructor hands its nodes back,
wiped, and its graph and triggers go with it. It is the manager's own
dict, not memoryDb, which caches the records an agent is built from. A
dropped agent is loaded again on its next query.

A kept agent is not read from Firestore again while it is kept, nor are
its records while memoryDb caches them: pausing an agent, or editing its
template, reaches it once it is dropped and its records are gone from
memoryDb, or the process restarts. An agent this process changes, as
the service does to give it a rag, is changed at once: `dropAgent`
drops it if kept, to be destroyed, and the cache holds its record as
changed, so its next query builds it afresh.
"""

import asyncio
import functools
import logging
from collections import OrderedDict

from agents.agent import Agent, AgentNotFoundError, Reply, loadAgent
from agents.nodeManager import NodeManager, getNodeManager
from agents.nodes.channelFormat import WEB

LOGGER = logging.getLogger(__name__)

# Agents kept; past this, the least recently used is dropped, to be
# destroyed.
MAX_AGENTS = 10
# What a warm-up finds an agent: kept, so it answers at once; or not, so
# it is being built.
AGENT_AVAILABLE = "available"
AGENT_CREATING = "creating"


class AgentManager:
    """Loads agents, keeps the most recently used, and runs queries."""

    def __init__(
        self,
        nodeManager: NodeManager | None = None,
        maxAgents: int = MAX_AGENTS,
    ) -> None:
        """A manager with no agent kept, whose agents reserve their nodes
        from `nodeManager` - the process wide one unless given."""
        self.nodeManager = nodeManager or getNodeManager()
        self.maxAgents = maxAgents
        # Kept agents by id, the least recently used first.
        self.agents: OrderedDict[str, Agent] = OrderedDict()
        # Loads under way, by project and agent id; each is dropped once
        # done, so a load that failed is tried afresh on the next query.
        self.loading: dict[tuple[str, str], asyncio.Task] = {}

    async def getAgent(self, projectId: str, agentId: str) -> Agent:
        """The agent `agentId` of `projectId`, kept and now the most
        recently used: the one kept, used as it is; else the one loading,
        once loaded; else one loaded now.

        Raises:
            AgentNotFoundError: If the project has no such agent.
            AgentNotRunnableError: If the agent, or its template, cannot
                be run as it is.
        """
        while True:
            agent = self._keptAgent(projectId, agentId)
            if agent is not None:
                return agent
            # Shielded: a query cancelled while it waits leaves the load
            # to the others. Once loaded, the agent is looked up again: it
            # may have been dropped while this one waited.
            await asyncio.shield(self._loadOf(projectId, agentId))

    def warmUp(self, projectId: str, agentId: str) -> str:
        """Have the agent `agentId` of `projectId` ready for its queries:
        AGENT_AVAILABLE if it is kept, now the most recently used; else
        AGENT_CREATING, its load started in the background, or the load
        under way joined. Nothing waits on it here: a load that fails is
        logged, and the next warm-up or query tries again.

        A kept agent is available however many queries it is running:
        each run has a state of its own, so one agent answers them all,
        and no second one is built.

        Raises:
            AgentNotFoundError: If the agent kept is of another project.
        """
        if self._keptAgent(projectId, agentId) is not None:
            return AGENT_AVAILABLE
        self._loadOf(projectId, agentId)
        return AGENT_CREATING

    def _keptAgent(self, projectId: str, agentId: str) -> Agent | None:
        """The agent `agentId`, if kept, now the most recently used.

        Raises:
            AgentNotFoundError: If the agent kept is of another project.
        """
        agent = self.agents.get(agentId)
        if agent is None:
            return None
        if agent.projectId != projectId:
            raise AgentNotFoundError(
                f"Project {projectId!r} has no agent {agentId!r}."
            )
        self.agents.move_to_end(agentId)
        return agent

    def _loadOf(self, projectId: str, agentId: str) -> asyncio.Task:
        """The load of the agent under way, started now if none is. It is
        held in `loading` until done, so it is never collected while it
        runs, though nothing awaits it."""
        key = (projectId, agentId)
        load = self.loading.get(key)
        if load is None:
            load = asyncio.create_task(self._loadAndKeep(projectId, agentId))
            load.add_done_callback(functools.partial(self._forgetLoad, key))
            self.loading[key] = load
        return load

    def _forgetLoad(self, key: tuple[str, str], load: asyncio.Task) -> None:
        """Forget the load of `key` once it is done - loaded, failed or
        cancelled - so the next query of an agent not kept loads it
        afresh; a failure is logged, as a warm-up awaits no load. asyncio
        calls it with `load`, the task that is done."""
        self.loading.pop(key)
        if not load.cancelled() and load.exception() is not None:
            projectId, agentId = key
            LOGGER.warning(
                "Loading agent %s of project %s failed: %s",
                agentId,
                projectId,
                load.exception(),
            )

    async def _loadAndKeep(self, projectId: str, agentId: str) -> None:
        """Load the agent and keep it as the most recently used; past the
        limit, the least recently used is dropped, to be destroyed."""
        agent = await loadAgent(self.nodeManager, projectId, agentId)
        self.agents[agentId] = agent
        self.agents.move_to_end(agentId)
        LOGGER.info("Kept %s; %s agents kept.", agent, len(self.agents))
        if len(self.agents) > self.maxAgents:
            droppedId, _ = self.agents.popitem(last=False)
            LOGGER.info("Dropped agent %s, the least recently used.", droppedId)

    def dropAgent(self, agentId: str) -> bool:
        """Drop the agent `agentId` if it is kept, to be destroyed, so it
        is built afresh on its next query, from its records as they are
        now; whether it was kept."""
        if self.agents.pop(agentId, None) is None:
            return False
        LOGGER.info("Dropped agent %s, as it changed.", agentId)
        return True

    async def settle(self) -> None:
        """Wait until every run of the kept agents has ended, its chat
        history saved after its reply."""
        await asyncio.gather(
            *(agent.settle() for agent in list(self.agents.values()))
        )

    async def query(
        self,
        projectId: str,
        agentId: str,
        message: str,
        convoId: str | None = None,
        channel: str = WEB,
    ) -> Reply:
        """The agent's answer to `message`, in the conversation `convoId`
        if one is named, and that id, written for `channel`, the one it
        came in on - the web, unless a provider's; the agent is loaded
        if not kept.

        Raises:
            AgentNotFoundError: If the project has no such agent.
            AgentNotRunnableError: If the agent, or its template, cannot
                be run as it is.
        """
        agent = await self.getAgent(projectId, agentId)
        return await agent.query(message, convoId, channel)


_AGENT_MANAGER: AgentManager | None = None


def getAgentManager() -> AgentManager:
    """The process wide agent manager, built once and shared."""
    global _AGENT_MANAGER
    if _AGENT_MANAGER is None:
        _AGENT_MANAGER = AgentManager()
    return _AGENT_MANAGER
