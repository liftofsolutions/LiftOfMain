"""Btest for `topicDetector`: the model's sections made to cover a file,
their summaries cut to three lines, the lists it marks kept whole in one
section, what earlier files covered fed to the model, and what happens
when the model fails.

The chat model is faked: it answers with the sections a test gives it, or
raises, and keeps the messages it was sent.

    uv run pytest Btest/documentProcessing/TopicDetectorTest.py -q
"""

import asyncio
import logging

from LLM import buildChatModel
from LLM.agentChatModel import CONFIG_LLM, getSystemPrompt
from documentProcessing import topicDetector
from documentProcessing.documentAnalyzer import countTokens
from documentProcessing.topicDetector import (
    NOTHING_COVERED,
    TOPIC_MODEL,
    TOPIC_PROVIDER,
    TOPIC_ROLE,
    TOPIC_SETTINGS,
    CoveredTopics,
    FoundList,
    FoundSection,
    TopicSection,
    TopicsFound,
    detectTopics,
    listLinesOf,
    numberedTextOf,
    sectionsOf,
)

FILE_NAME = "guide.txt"
SYSTEM_PROMPT = "Find the topics."


def buildFound(lineOfSeparation: int, **overrides) -> FoundSection:
    """A section as the model names it."""
    fields = {
        "topicName": f"Topic at {lineOfSeparation}",
        "lineOfSeparation": lineOfSeparation,
        "context": f"What line {lineOfSeparation} on is about.",
    }
    fields.update(overrides)
    return FoundSection(**fields)


def buildList(firstLine: int, lastLine: int) -> FoundList:
    """A list as the model marks it."""
    return FoundList(firstLine=firstLine, lastLine=lastLine)


class FakeStructuredModel:
    """The model bound to a schema: answers `answer`, or raises it."""

    def __init__(self, answer, sent: list) -> None:
        self.answer = answer
        self.sent = sent

    async def ainvoke(self, messages, config=None):
        self.sent.append(messages)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class FakeLlm:
    """LangChain's chat model, as far as `detectTopics` uses it."""

    def __init__(self, answer, sent: list) -> None:
        self.answer = answer
        self.sent = sent
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return FakeStructuredModel(self.answer, self.sent)


class FakeChatModel:
    """A role's chat model, answering with `answer`."""

    def __init__(self, answer) -> None:
        self.systemPrompt = SYSTEM_PROMPT
        self.sent: list = []
        self.llm = FakeLlm(answer, self.sent)


def useModel(monkeypatch, answer) -> FakeChatModel:
    """Have `detectTopics` build a fake model answering `answer`."""
    chatModel = FakeChatModel(answer)
    built = []

    def fakeBuildChatModel(role, provider, model, overrides=None):
        built.append((role, provider, model, overrides))
        return chatModel

    monkeypatch.setattr(topicDetector, "buildChatModel", fakeBuildChatModel)
    chatModel.built = built
    return chatModel


class TestSectionsOf:
    """The model's sections, covering every line of the file in order."""

    def testSectionsRunUpToTheNext(self):
        sections = sectionsOf(
            [buildFound(1), buildFound(10), buildFound(25)], 40
        )

        assert [(s.startLine, s.endLine) for s in sections] == [
            (1, 9),
            (10, 24),
            (25, 40),
        ]
        assert sections[1] == TopicSection(
            "Topic at 10", "What line 10 on is about.", 10, 24
        )

    def testSectionsComeInLineOrder(self):
        sections = sectionsOf([buildFound(20), buildFound(1)], 30)

        assert [s.topicName for s in sections] == ["Topic at 1", "Topic at 20"]

    def testFirstSectionStartsOnLineOne(self):
        sections = sectionsOf([buildFound(4), buildFound(9)], 12)

        assert sections[0].startLine == 1
        assert sections[0].topicName == "Topic at 4"

    def testLinesOutsideTheFileAreKeptWithinIt(self):
        sections = sectionsOf([buildFound(-3), buildFound(99)], 10)

        assert [(s.startLine, s.endLine) for s in sections] == [
            (1, 9),
            (10, 10),
        ]

    def testOnlyTheLastSectionOnALineIsKept(self):
        sections = sectionsOf(
            [
                buildFound(1),
                buildFound(5, topicName="Empty"),
                buildFound(5, topicName="Kept"),
            ],
            10,
        )

        assert [s.topicName for s in sections] == ["Topic at 1", "Kept"]

    def testTopicThatComesBackIsASectionEachTime(self):
        sections = sectionsOf(
            [
                buildFound(1, topicName="Pricing"),
                buildFound(8, topicName="Refunds"),
                buildFound(15, topicName="Pricing"),
            ],
            20,
        )

        assert [(s.topicName, s.startLine) for s in sections] == [
            ("Pricing", 1),
            ("Refunds", 8),
            ("Pricing", 15),
        ]

    def testNoSectionsIsTheWholeFile(self):
        assert sectionsOf([], 7) == [TopicSection("", "", 1, 7)]

    def testNamesAndContextAreStripped(self):
        sections = sectionsOf(
            [buildFound(1, topicName="  Hours ", context=" When open.\n")], 3
        )

        assert (sections[0].topicName, sections[0].context) == (
            "Hours",
            "When open.",
        )

    def testSummaryIsCutToThreeLines(self):
        sections = sectionsOf(
            [buildFound(1, context="One.\n\n Two. \nThree.\nFour.")], 3
        )

        assert sections[0].context == "One.\nTwo.\nThree."

    def testSectionStartingInsideAListStartsAtTheList(self):
        sections = sectionsOf(
            [buildFound(1), buildFound(6)], 20, [buildList(4, 9)]
        )

        assert [(s.startLine, s.endLine) for s in sections] == [
            (1, 3),
            (4, 20),
        ]
        assert [s.listLines for s in sections] == [[], [(4, 9)]]

    def testSectionMayStartOnAListOrAfterIt(self):
        sections = sectionsOf(
            [buildFound(1), buildFound(4), buildFound(10)],
            20,
            [buildList(4, 9)],
        )

        assert [s.startLine for s in sections] == [1, 4, 10]

    def testEachSectionHoldsItsLists(self):
        sections = sectionsOf(
            [buildFound(3), buildFound(10)],
            20,
            [buildList(1, 2), buildList(12, 15), buildList(18, 20)],
        )

        assert [s.listLines for s in sections] == [
            [(1, 2)],
            [(12, 15), (18, 20)],
        ]

    def testNoSectionsKeepsTheLists(self):
        assert sectionsOf([], 7, [buildList(2, 4)]) == [
            TopicSection("", "", 1, 7, [(2, 4)])
        ]


class TestListLinesOf:
    """The model's lists, kept within the file, in order, not overlapping."""

    def testListsAreKeptWithinTheFileInOrder(self):
        found = [
            buildList(8, 12),
            buildList(2, 4),
            buildList(-3, 1),
            buildList(15, 99),
            buildList(30, 40),
        ]

        assert listLinesOf(found, 20) == [(1, 1), (2, 4), (8, 12), (15, 20)]

    def testOverlappingListsAreOne(self):
        found = [buildList(2, 6), buildList(4, 9), buildList(5, 5)]

        assert listLinesOf(found, 20) == [(2, 9)]

    def testListsSideBySideStayTwo(self):
        found = [buildList(5, 7), buildList(2, 4)]

        assert listLinesOf(found, 20) == [(2, 4), (5, 7)]

    def testListEndingBeforeItStartsIsDropped(self):
        assert listLinesOf([buildList(9, 3)], 20) == []


class TestCoveredTopics:
    """What earlier files covered, kept to go with the next file."""

    def testNothingCoveredIsEmpty(self):
        assert CoveredTopics().text() == ""

    def testFileTopicsAndSummariesAreKept(self):
        covered = CoveredTopics()

        covered.add(
            "shop.md",
            [
                TopicSection("Hours", "Open 9 to 5.\nShut Sundays.", 1, 4),
                TopicSection("Prices", "Tea costs 3.", 5, 9),
            ],
        )

        assert covered.text() == (
            "File shop.md:\n"
            "- Hours\n  Open 9 to 5.\n  Shut Sundays.\n"
            "- Prices\n  Tea costs 3."
        )

    def testFilesComeOldestFirst(self):
        covered = CoveredTopics()

        covered.add("a.md", [TopicSection("Hours", "Open.", 1, 2)])
        covered.add("b.md", [TopicSection("Prices", "Cheap.", 1, 2)])

        assert covered.text() == (
            "File a.md:\n- Hours\n  Open.\n\n"
            "File b.md:\n- Prices\n  Cheap."
        )

    def testFileWithNoTopicAddsNothing(self):
        covered = CoveredTopics()

        covered.add("broken.md", [TopicSection("", "", 1, 30)])

        assert covered.text() == ""

    def testOldestFilesAreLeftOutPastTheBudget(self, monkeypatch):
        covered = CoveredTopics()
        for name in ("a.md", "b.md", "c.md"):
            covered.add(name, [TopicSection(f"Topic {name}", "Facts.", 1, 2)])
        newest = covered.fileBlocks[1:]
        monkeypatch.setattr(
            topicDetector,
            "MAX_COVERED_TOKENS",
            sum(countTokens(block) for block in newest),
        )

        assert covered.text() == "\n\n".join(newest)


class TestNumberedTextOf:
    """Each line headed by its number, as the model reads the file."""

    def testLinesAreNumberedFromOne(self):
        assert numberedTextOf(["Intro", "", "Prices"]) == (
            "1: Intro\n2: \n3: Prices"
        )


class TestDetectTopics:
    """The sections the model finds, or the whole file when it fails."""

    def testModelReadsTheNumberedFile(self, monkeypatch):
        chatModel = useModel(
            monkeypatch,
            TopicsFound(sections=[buildFound(1), buildFound(3)], lists=[]),
        )

        sections = asyncio.run(detectTopics("a\nb\nc\nd", FILE_NAME))

        assert chatModel.built == [
            (TOPIC_ROLE, TOPIC_PROVIDER, TOPIC_MODEL, TOPIC_SETTINGS)
        ]
        assert chatModel.llm.schema is TopicsFound
        [messages] = chatModel.sent
        assert messages[0].content == SYSTEM_PROMPT
        assert messages[2].content == (
            f"File {FILE_NAME}, each line numbered:\n1: a\n2: b\n3: c\n4: d"
        )
        assert [(s.startLine, s.endLine) for s in sections] == [
            (1, 2),
            (3, 4),
        ]

    def testModelListsGoToTheirSections(self, monkeypatch):
        useModel(
            monkeypatch,
            TopicsFound(
                sections=[buildFound(1), buildFound(5)],
                lists=[buildList(6, 7), buildList(2, 3)],
            ),
        )

        sections = asyncio.run(detectTopics("a\nb\nc\nd\ne\nf\ng", FILE_NAME))

        assert [s.listLines for s in sections] == [[(2, 3)], [(6, 7)]]

    def testFirstFileIsToldNothingIsCovered(self, monkeypatch):
        chatModel = useModel(monkeypatch, TopicsFound(sections=[], lists=[]))

        asyncio.run(detectTopics("a", FILE_NAME))

        [messages] = chatModel.sent
        assert messages[1].content.endswith(NOTHING_COVERED)

    def testModelIsToldWhatEarlierFilesCovered(self, monkeypatch):
        chatModel = useModel(monkeypatch, TopicsFound(sections=[], lists=[]))
        covered = "File shop.md:\n- Hours\n  Open 9 to 5."

        asyncio.run(detectTopics("a", FILE_NAME, covered))

        [messages] = chatModel.sent
        assert messages[1].content.endswith(covered)
        assert NOTHING_COVERED not in messages[1].content

    def testFailedModelGivesTheWholeFile(self, monkeypatch, caplog):
        useModel(monkeypatch, TimeoutError("took too long"))

        with caplog.at_level(logging.WARNING):
            sections = asyncio.run(detectTopics("a\nb\nc", FILE_NAME))

        assert sections == [TopicSection("", "", 1, 3)]
        assert FILE_NAME in caplog.text
        assert "took too long" in caplog.text


class TestTopicModel:
    """The model and prompt the detector asks for exist and build."""

    def testRoleHasAPrompt(self):
        prompt = getSystemPrompt(TOPIC_ROLE, TOPIC_PROVIDER, TOPIC_MODEL)

        assert "lineOfSeparation" in prompt
        assert "at most three" in prompt
        assert "Never break a list" in prompt
        assert "firstLine" in prompt and "lastLine" in prompt

    def testModelIsConfigured(self):
        assert TOPIC_MODEL in CONFIG_LLM[TOPIC_PROVIDER]

    def testModelBuildsWithItsSettings(self, monkeypatch):
        # Only used when the env file has no key; nothing is called.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-btest")

        chatModel = buildChatModel(
            TOPIC_ROLE, TOPIC_PROVIDER, TOPIC_MODEL, TOPIC_SETTINGS
        )

        assert chatModel.llm.reasoning_effort == "low"
        assert chatModel.llm.max_tokens == TOPIC_SETTINGS["max_tokens"]
