"""Where a file's text changes topic, as a chat model reads it.

    covered = CoveredTopics()
    sections = await detectTopics(text, fileName, covered.text())
    covered.add(fileName, sections)

The whole text goes to TOPIC_MODEL, each line numbered, under the
`topicDetector` role's prompt in `systemPrompt.json`. Ahead of it goes
what the document's files before it already covered: each one's topics
and their summaries, as the model gave them. So the model sees what is
done and names this file's topics against it - the same name for a topic
that goes on, a name that sets it apart for one that does not.

The model names each section it finds: its topic, the line it starts on
and a summary of at most MAX_SUMMARY_LINES lines. A topic that ends and
comes back later is a section of its own each time, even under the same
name. Bounds are rough - the prompt says they need not be exact - so
`ragStrategy` carries a few lines of the section before into each one as
it chunks it.

The model also marks each list in the file - its first and last lines -
so that no list is broken: a section never starts inside one, and
`ragStrategy` keeps each in one chunk.

The answer is tidied, not trusted, by `sectionsOf`: the sections are put
in order and made to cover every line, each running up to the next, and
each summary is cut to MAX_SUMMARY_LINES lines. Lists are kept within the
file, overlapping ones made one, and a section the model starts inside a
list starts at the list instead; each section holds the lists in it.

A model that fails - no key, a file past what it can read, an answer that
does not parse - is logged, and the file is one section with no topic, so
it is chunked all the same.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from documentProcessing.documentAnalyzer import countTokens
from LLM import USAGE_LOG, buildChatModel

LOGGER = logging.getLogger(__name__)

TOPIC_ROLE = "topicDetector"
TOPIC_PROVIDER = "openai"
TOPIC_MODEL = "gpt-6-luna"
# A whole file is long to read and may hold many sections, so the model
# gets more time and room to answer than `configLLM.json` gives, and
# reasons little: finding topics needs reading, not thought.
TOPIC_SETTINGS = {
    "max_tokens": 16_384,
    "timeout": 300,
    "reasoning_effort": "low",
}
MAX_SUMMARY_LINES = 3
# The most of what earlier files covered that goes with a file; past it
# the oldest files are left out, so a large document still fits.
MAX_COVERED_TOKENS = 30_000
NOTHING_COVERED = "Nothing yet: this is the document's first file."


class FoundSection(BaseModel):
    """One section of the file, as the model names it."""

    topicName: str
    # The line the section starts on, as numbered for the model.
    lineOfSeparation: int
    # Its summary, at most MAX_SUMMARY_LINES lines.
    context: str


class FoundList(BaseModel):
    """One list in the file, as the model marks it."""

    # Its first and last lines, as numbered for the model.
    firstLine: int
    lastLine: int


class TopicsFound(BaseModel):
    """Every section and list of the file, in the shape the model answers
    in."""

    sections: list[FoundSection]
    lists: list[FoundList]


@dataclass(slots=True)
class TopicSection:
    """A run of a file's lines about one topic."""

    # Empty when no topic was found.
    topicName: str
    context: str
    # Its lines, from 1, both included.
    startLine: int
    endLine: int
    # The first and last lines of each list in it, in order.
    listLines: list[tuple[int, int]] = field(default_factory=list)


@dataclass(slots=True)
class CoveredTopics:
    """What the files read so far cover, to go with the next one.

    One block per file: its name, then each of its topics with its
    summary, as the model gave them.
    """

    fileBlocks: list[str] = field(default_factory=list)

    def add(self, fileName: str, sections: list[TopicSection]) -> None:
        """Keep the topics a file's sections cover. A file with none -
        its model failed - adds nothing."""
        named = [section for section in sections if section.topicName]
        if not named:
            return
        lines = [f"File {fileName}:"]
        for section in named:
            lines.append(f"- {section.topicName}")
            lines.extend(
                f"  {line}" for line in section.context.split("\n") if line
            )
        self.fileBlocks.append("\n".join(lines))

    def text(self) -> str:
        """The files' blocks, oldest first: as many of the newest as fit
        in MAX_COVERED_TOKENS. Empty when nothing is covered."""
        kept: list[str] = []
        tokens = 0
        for block in reversed(self.fileBlocks):
            tokens += countTokens(block)
            if tokens > MAX_COVERED_TOKENS:
                break
            kept.append(block)
        return "\n\n".join(reversed(kept))


def numberedTextOf(lines: list[str]) -> str:
    """The lines, each headed by its number from 1, as the model reads
    them."""
    return "\n".join(
        f"{number}: {line}" for number, line in enumerate(lines, start=1)
    )


def summaryOf(context: str) -> str:
    """The model's summary, its blank lines dropped, cut to its first
    MAX_SUMMARY_LINES lines."""
    lines = [line.strip() for line in context.split("\n") if line.strip()]
    return "\n".join(lines[:MAX_SUMMARY_LINES])


def wholeFileSection(lineCount: int) -> TopicSection:
    """The whole file as one section, with no topic."""
    return TopicSection("", "", 1, lineCount)


def listLinesOf(
    found: Sequence[FoundList], lineCount: int
) -> list[tuple[int, int]]:
    """The model's lists, as (first, last) lines kept within the file, in
    order. One that ends before it starts is dropped; ones that overlap
    are made one."""
    listLines: list[tuple[int, int]] = []
    for firstLine, lastLine in sorted(
        (max(item.firstLine, 1), min(item.lastLine, lineCount))
        for item in found
    ):
        if firstLine > lastLine:
            continue
        if listLines and firstLine <= listLines[-1][1]:
            listLines[-1] = (
                listLines[-1][0],
                max(listLines[-1][1], lastLine),
            )
        else:
            listLines.append((firstLine, lastLine))
    return listLines


def sectionsOf(
    found: list[FoundSection],
    lineCount: int,
    foundLists: Sequence[FoundList] = (),
) -> list[TopicSection]:
    """The model's sections, made to cover the file's lines in order, each
    holding the lists in it.

    Each starts on the line the model gave, kept within the file - or, if
    that is inside a list, on the list's first line - and runs up to the
    next. The first starts on line 1, so no line is left out; of sections
    starting on the same line only the last is kept, as the others would
    hold nothing. No sections - the whole file, no topic.
    """
    listLines = listLinesOf(foundLists, lineCount)
    startsAt: dict[int, FoundSection] = {}
    for section in found:
        startLine = min(max(section.lineOfSeparation, 1), lineCount)
        for firstLine, lastLine in listLines:
            if firstLine < startLine <= lastLine:
                startLine = firstLine
        startsAt[startLine] = section
    if not startsAt:
        return [TopicSection("", "", 1, lineCount, listLines)]

    startLines = sorted(startsAt)
    nextStarts = [*startLines[1:], lineCount + 1]
    sections = []
    for number, (startLine, nextStart) in enumerate(
        zip(startLines, nextStarts)
    ):
        firstLine = 1 if number == 0 else startLine
        sections.append(
            TopicSection(
                topicName=startsAt[startLine].topicName.strip(),
                context=summaryOf(startsAt[startLine].context),
                startLine=firstLine,
                endLine=nextStart - 1,
                listLines=[
                    lines
                    for lines in listLines
                    if firstLine <= lines[0] < nextStart
                ],
            )
        )
    return sections


async def detectTopics(
    text: str, fileName: str, covered: str = ""
) -> list[TopicSection]:
    """The topic sections of a file's text, covering all of its lines.

    `covered` is what the document's files before it cover, as
    `CoveredTopics.text` gives it; empty for the first. Lines are the
    text's, split at each newline. A model that fails is logged, and the
    whole file is one section with no topic.
    """
    lines = text.split("\n")
    try:
        chatModel = buildChatModel(
            TOPIC_ROLE, TOPIC_PROVIDER, TOPIC_MODEL, TOPIC_SETTINGS
        )
        found = await chatModel.llm.with_structured_output(
            TopicsFound
        ).ainvoke(
            [
                SystemMessage(chatModel.systemPrompt),
                HumanMessage(
                    "Already covered by the files before this one:\n"
                    f"{covered or NOTHING_COVERED}"
                ),
                HumanMessage(
                    f"File {fileName}, each line numbered:\n"
                    f"{numberedTextOf(lines)}"
                ),
            ],
            config={"callbacks": [USAGE_LOG]},
        )
    except Exception as error:
        LOGGER.warning(
            "Could not find the topics of %s: %s. Chunking it as one "
            "section.",
            fileName,
            error,
        )
        return [wholeFileSection(len(lines))]
    sections = sectionsOf(found.sections, len(lines), found.lists)
    LOGGER.info(
        "%s holds %s topic sections and %s lists: %s",
        fileName,
        len(sections),
        sum(len(section.listLines) for section in sections),
        [section.topicName for section in sections],
    )
    return sections
