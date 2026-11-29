"""Btest for `agents.nodes.channelFormat` - how a run's answer is
written for the channel it is read on - and an agent's run on each.

1. `splitOptions` takes a reply's options line out of it - wherever it
   is, however it is cased - and hands back the options, in order;
   `optionsFor` fits them to a channel: cut to 20 characters, each once,
   no more than the channel takes - none on the web.
2. `formatOf` tells a model how the web, WhatsApp and LINE show a reply,
   and on each that a reply may run to about 300 tokens and must keep
   technical terms of the agent out; nothing, of a channel not known.
3. A run: its chat model is told how its channel shows a reply, after
   its prompt - the web's, unless a provider's - and the reply comes back
   without its options line, the options beside it.

    uv run pytest Btest/agents -q
"""

import asyncio

import pytest

# The fakes and fixtures the agent manager's Btest has: `memoryDb`,
# `firestore`, `builtModels` and `agentManager` are fixtures of this
# module too, as imported.
from AgentManagerTest import (  # noqa: F401
    AGENT_ID,
    PROJECT_ID,
    QUESTION,
    SYSTEM_PROMPT,
    agentManager,
    builtModels,
    firestore,
    memoryDb,
)

from agents.nodes.channelFormat import (
    LINE,
    MAX_OPTION_LENGTH,
    MAX_REPLY_TOKENS,
    NO_TECHNICAL_TERMS,
    REPLY_LENGTH,
    WEB,
    WHATSAPP,
    formatOf,
    optionsFor,
    splitImages,
    splitOptions,
)


class TestSplitOptions:
    def testTheOptionsLineIsTakenOut(self):
        text, options = splitOptions(
            "We have two packages.\n[[options: Standard | Premium ]]"
        )

        assert text == "We have two packages."
        assert options == ["Standard", "Premium"]

    def testAReplyWithNoneIsKept(self):
        assert splitOptions("Check-in is at noon.") == (
            "Check-in is at noon.",
            [],
        )

    def testWhereverItIsAndHoweverCased(self):
        text, options = splitOptions(
            "Which one? [[OPTIONS: Yes | | No]] Just tell me."
        )

        assert text == "Which one?\nJust tell me."
        assert options == ["Yes", "No"]

    def testAnImagesLineIsNotOptions(self):
        reply = "Here it is.\n[[images: https://a.example/1.jpg]]"

        assert splitOptions(reply) == (reply, [])

    def testImagesAreTakenOutForLine(self):
        text, images = splitImages(
            "Our campsite.\n[[images: https://a.example/1.jpg | "
            "http://not-https.jpg | https://a.example/1.jpg]]",
            LINE,
        )

        assert text == "Our campsite."
        assert images == ["https://a.example/1.jpg"]

    def testImagesAreKeptForAChannelSendingNone(self):
        reply = "Our campsite.\n[[images: https://a.example/1.jpg]]"

        assert splitImages(reply, WEB) == (reply, [])

    def testALineWithoutItsOptionsWordIsTakenOut(self):
        text, options = splitOptions(
            "Which one sounds closest? [[Standard | Premium | Day pass]]"
        )

        assert text == "Which one sounds closest?"
        assert options == ["Standard", "Premium", "Day pass"]


class TestOptionsFor:
    def testEachIsCutToTheLongestAChannelTakes(self):
        [option] = optionsFor(["A very long option for a button"], LINE)

        assert option == "A very long option f"
        assert len(option) == MAX_OPTION_LENGTH

    def testEachOnceAndNoMoreThanTheChannelTakes(self):
        offered = ["Yes", "yes", "No", "Maybe", "Later", "Never"]

        assert optionsFor(offered, WHATSAPP) == ["Yes", "No", "Maybe"]
        assert optionsFor(offered, LINE) == ["Yes", "No", "Maybe", "Later"]
        assert optionsFor(offered, WEB) == []


class TestFormatOf:
    @pytest.mark.parametrize(
        ("channel", "says"),
        [(WEB, "Markdown"), (WHATSAPP, "WhatsApp"), (LINE, "plain text")],
    )
    def testEachChannelSaysHowItShowsAReply(self, channel, says):
        assert says in formatOf(channel)

    @pytest.mark.parametrize("channel", ["email", "", None])
    def testAChannelNotKnownSaysNothing(self, channel):
        assert formatOf(channel) == ""

    @pytest.mark.parametrize("channel", [WEB, WHATSAPP, LINE])
    def testEachChannelKeepsTechnicalTermsOut(self, channel):
        assert formatOf(channel).endswith(f" {NO_TECHNICAL_TERMS}")
        assert "internal id" in NO_TECHNICAL_TERMS

    @pytest.mark.parametrize("channel", [WEB, WHATSAPP, LINE])
    def testEachChannelAllowsAReplyOfUpTo300Tokens(self, channel):
        assert f" {REPLY_LENGTH} " in formatOf(channel)
        assert MAX_REPLY_TOKENS == 300
        assert "about 300 tokens" in REPLY_LENGTH

    def testOnlyTheProvidersOfferOptions(self):
        assert "[[options:" not in formatOf(WEB)
        assert "[[options:" in formatOf(WHATSAPP)
        assert "[[options:" in formatOf(LINE)


def askOn(agentManager, builtModels, channel: str | None, answer: str):
    """The agent's reply to QUESTION on `channel` - the web, if None - its
    model answering `answer`; and what the model was sent."""
    asyncio.run(agentManager.getAgent(PROJECT_ID, AGENT_ID))
    [model] = builtModels
    model.answer = answer
    channelOf = {} if channel is None else {"channel": channel}
    reply = asyncio.run(
        agentManager.query(PROJECT_ID, AGENT_ID, QUESTION, **channelOf)
    )
    [sent] = model.received
    return reply, sent


class TestARun:
    @pytest.mark.parametrize("channel", [None, WEB, WHATSAPP, LINE])
    def testTheModelIsToldHowItsChannelShowsAReply(
        self, agentManager, builtModels, channel
    ):
        _, sent = askOn(agentManager, builtModels, channel, "Hi!")

        assert sent[0].content == (
            f"{SYSTEM_PROMPT}\n\n{formatOf(channel or WEB)}"
        )

    def testTheReplyComesBackWithoutItsOptionsLine(
        self, agentManager, builtModels
    ):
        reply, _ = askOn(
            agentManager,
            builtModels,
            LINE,
            "Which package?\n[[options: Standard | Premium]]",
        )

        assert reply.answer == "Which package?"
        assert reply.options == ("Standard", "Premium")

    def testAReplyOfferingNoneHasNoOptions(self, agentManager, builtModels):
        reply, _ = askOn(agentManager, builtModels, WEB, "**Yes**, we do.")

        assert reply.answer == "**Yes**, we do."
        assert reply.options == ()
