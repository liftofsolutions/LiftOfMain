"""Btest for how `ragStrategy` chunks a document: each topic section on
its own, at sentence ends, within its sizes, each list whole in one chunk,
each chunk knowing its topic and lines.

The chunk settings are pinned to their defaults, topics are found by a
fake in place of the chat model, and Pinecone is faked to keep the records
it is given.

    uv run pytest Btest/documentProcessing/RagStrategyTest.py -q
"""

import asyncio
import logging
from pathlib import Path

import pytest

from config import ServerConfig
from documentProcessing import ragStrategy
from documentProcessing.documentAnalyzer import (
    DocumentAnalysis,
    FileAnalysis,
    countTokens,
)
from documentProcessing.ragStrategy import (
    Chunk,
    chunkDocument,
    LIST_MARK_START,
    chunkFile,
    overlapStartOf,
    saveChunks,
)
from documentProcessing.topicDetector import TopicSection

RAG_ID = "rag-1"
PROJECT_ID = "project-1"

# What chunking is held to, as its spec sets it - written out here, not
# imported, so a change to the module's own numbers fails a test.
CHUNK_MAX_TOKENS = 700
SAME_TOPIC_OVERLAP_TOKENS = 100
TOPIC_OVERLAP_TOKENS = 200
TOPIC_OVERLAP_LINES = 5
SOFT_MAX_FILE_WORDS = 10_000


@pytest.fixture(autouse=True)
def defaultChunkSettings(monkeypatch):
    """Chunk with the default sizes, whatever the env file sets."""
    monkeypatch.setattr(ragStrategy, "getServerConfig", ServerConfig)


def sentenceOf(word: str, number: int) -> str:
    """One sentence about `word`, told apart by its number."""
    return f"The {word} note {number} says the {word} matters here."


def paragraphOf(word: str, sentenceCount: int) -> str:
    """Sentences about `word` on one line."""
    return " ".join(sentenceOf(word, number) for number in range(sentenceCount))


def paragraphOfTokens(word: str, minimumTokens: int) -> str:
    """Sentences about `word` on one line, just past `minimumTokens`."""
    sentences = []
    while countTokens(" ".join(sentences)) <= minimumTokens:
        sentences.append(sentenceOf(word, len(sentences)))
    return " ".join(sentences)


def linesOf(word: str, count: int) -> list[str]:
    """`count` lines of one sentence each about `word`."""
    return [sentenceOf(word, number) for number in range(count)]


def itemsOf(word: str, count: int) -> list[str]:
    """`count` bulleted items about `word`."""
    return [
        f"- The {word} option {number} comes in blue."
        for number in range(count)
    ]


def buildFileAnalysis(path: Path, **overrides) -> FileAnalysis:
    """A readable txt file of the document, as the analyzer leaves it."""
    fields = {
        "fileName": path.name,
        "fileFormat": path.suffix,
        "path": path,
        "sizeBytes": path.stat().st_size if path.exists() else 0,
        "checksumSha256": "0" * 64,
        "wordCount": 100,
    }
    fields.update(overrides)
    return FileAnalysis(**fields)


def buildDocument(files: list[FileAnalysis], tmpPath: Path) -> DocumentAnalysis:
    """A document holding `files`, as an archive would."""
    return DocumentAnalysis(
        fileName="bundle.zip",
        fileFormat=".zip",
        path=tmpPath / "bundle.zip",
        sizeBytes=0,
        checksumSha256="0" * 64,
        isArchive=True,
        files=files,
    )


def chunkingWarningsOf(caplog) -> list[logging.LogRecord]:
    """The warnings `ragStrategy` itself logged."""
    return [
        record
        for record in caplog.records
        if record.name == ragStrategy.LOGGER.name
        and record.levelno == logging.WARNING
    ]


def wholeFile(text: str) -> list[TopicSection]:
    """The whole text as one section."""
    return [TopicSection("Whole", "All of it.", 1, len(text.split("\n")))]


def linesOfChunk(lines: list[str], chunk: Chunk) -> str:
    """The lines a chunk says it spans."""
    return "\n".join(lines[chunk.startLine - 1 : chunk.endLine])


def sharedTokens(lines: list[str], before: Chunk, after: Chunk) -> int:
    """Tokens of the whole lines two chunks both span."""
    return countTokens("\n".join(lines[after.startLine - 1 : before.endLine]))


class TestSplitting:
    """Where a section's text is cut, and how large its chunks are."""

    def testLongParagraphIsCutAtSentenceEnds(self, tmp_path):
        text = paragraphOf("harbour", 200)
        analysis = buildFileAnalysis(tmp_path / "harbour.txt")

        chunks = chunkFile(analysis, text, wholeFile(text), 0)

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.text.startswith("The harbour note")
            assert chunk.text.endswith("matters here.")

    def testChunksFillUpToTheDefaultSize(self, tmp_path):
        text = paragraphOf("harbour", 200)
        analysis = buildFileAnalysis(tmp_path / "harbour.txt")

        chunks = chunkFile(analysis, text, wholeFile(text), 0)

        sizes = [chunk.tokenCount for chunk in chunks]
        assert max(sizes) <= CHUNK_MAX_TOKENS
        # Larger than the old default of 500 could make.
        assert max(sizes) > CHUNK_MAX_TOKENS - 100
        assert sizes == [countTokens(chunk.text) for chunk in chunks]

    def testMarkdownChunkStartsAtItsHeading(self, tmp_path):
        text = (
            f"# Hours\n\n{paragraphOfTokens('hours', 400)}\n\n"
            f"# Prices\n\n{paragraphOfTokens('prices', 400)}"
        )
        analysis = buildFileAnalysis(tmp_path / "guide.md")

        chunks = chunkFile(analysis, text, wholeFile(text), 0)

        assert [chunk.text.split("\n")[0] for chunk in chunks] == [
            "# Hours",
            "# Prices",
        ]


class TestOverlapStartOf:
    """How far into the section before a section is chunked from."""

    def testGoesBackTheOverlapLines(self):
        lines = linesOf("harbour", 20)

        assert overlapStartOf(lines, 1, 11) == 11 - TOPIC_OVERLAP_LINES

    def testFirstSectionHasNoOverlap(self):
        assert overlapStartOf(linesOf("harbour", 5), 1, 1) == 1

    def testStopsAtTheSectionBefore(self):
        lines = linesOf("harbour", 20)

        assert overlapStartOf(lines, 9, 11) == 9

    def testKeepsWithinTheOverlapTokens(self):
        # Each line well over half the overlap: only one fits.
        lines = [paragraphOf("harbour", 12) for _ in range(20)]

        firstLine = overlapStartOf(lines, 1, 11)

        assert 11 - TOPIC_OVERLAP_LINES < firstLine < 11
        overlap = "\n".join(lines[firstLine - 1 : 10])
        assert countTokens(overlap) <= TOPIC_OVERLAP_TOKENS
        oneMore = "\n".join(lines[firstLine - 2 : 10])
        assert countTokens(oneMore) > TOPIC_OVERLAP_TOKENS

    def testLineTooLongAloneIsNotCarried(self):
        lines = linesOf("harbour", 20)
        lines[9] = paragraphOfTokens("harbour", TOPIC_OVERLAP_TOKENS)

        assert overlapStartOf(lines, 1, 11) == 11


class TestChunkFile:
    """A file's sections chunked one by one, each chunk keeping its
    topic and lines."""

    def buildTwoTopics(self, tmp_path):
        """120 lines on the harbour, then 120 on the orchard."""
        lines = [*linesOf("harbour", 120), *linesOf("orchard", 120)]
        sections = [
            TopicSection("Harbour", "Boats and tides.", 1, 120),
            TopicSection("Orchard", "Trees and fruit.", 121, 240),
        ]
        analysis = buildFileAnalysis(tmp_path / "town.txt")
        return lines, chunkFile(analysis, "\n".join(lines), sections, 7)

    def testChunksSpanTheLinesTheySay(self, tmp_path):
        lines, chunks = self.buildTwoTopics(tmp_path)

        for chunk in chunks:
            assert 1 <= chunk.startLine <= chunk.endLine <= len(lines)
            assert chunk.text == linesOfChunk(lines, chunk)
            assert chunk.fileName == "town.txt"

    def testChunksAreNumberedFromTheFirstIndex(self, tmp_path):
        lines, chunks = self.buildTwoTopics(tmp_path)

        assert [chunk.chunkIndex for chunk in chunks] == list(
            range(7, 7 + len(chunks))
        )

    def testChunksKeepTheirSectionsTopic(self, tmp_path):
        lines, chunks = self.buildTwoTopics(tmp_path)

        harbour = [c for c in chunks if c.topicName == "Harbour"]
        orchard = [c for c in chunks if c.topicName == "Orchard"]
        assert len(harbour) > 1 and len(orchard) > 1
        assert harbour + orchard == chunks
        assert {c.topicContext for c in harbour} == {"Boats and tides."}
        assert {c.topicContext for c in orchard} == {"Trees and fruit."}
        assert all(chunk.endLine <= 120 for chunk in harbour)

    def testSameTopicChunksOverlapWithinTheLimit(self, tmp_path):
        lines, chunks = self.buildTwoTopics(tmp_path)

        for before, after in zip(chunks, chunks[1:]):
            if before.topicName != after.topicName:
                continue
            shared = sharedTokens(lines, before, after)
            assert 0 < shared <= SAME_TOPIC_OVERLAP_TOKENS

    def testSectionStartsWithTheEndOfTheOneBefore(self, tmp_path):
        lines, chunks = self.buildTwoTopics(tmp_path)

        firstOrchard = next(c for c in chunks if c.topicName == "Orchard")
        assert firstOrchard.startLine == 121 - TOPIC_OVERLAP_LINES
        assert firstOrchard.text.startswith(lines[firstOrchard.startLine - 1])
        carried = "\n".join(lines[firstOrchard.startLine - 1 : 120])
        assert countTokens(carried) <= TOPIC_OVERLAP_TOKENS

    def testChunkOfOnlyTheSectionBeforeIsDropped(self, tmp_path):
        # The orchard's first line nearly fills a chunk alone, so the
        # harbour lines carried in front of it would be cut off on their
        # own.
        longLine = paragraphOfTokens("orchard", CHUNK_MAX_TOKENS - 50)
        lines = [*linesOf("harbour", 10), longLine, *linesOf("orchard", 5)]
        sections = [
            TopicSection("Harbour", "Boats.", 1, 10),
            TopicSection("Orchard", "Trees.", 11, 16),
        ]
        analysis = buildFileAnalysis(tmp_path / "town.txt")

        chunks = chunkFile(analysis, "\n".join(lines), sections, 0)

        orchard = [c for c in chunks if c.topicName == "Orchard"]
        assert orchard
        assert all(chunk.endLine >= 11 for chunk in orchard)
        assert longLine in orchard[0].text


class TestLists:
    """Each list the model marked whole in one chunk, however long."""

    def chunkWithList(
        self,
        tmpPath: Path,
        before: list[str],
        items: list[str],
        after: list[str],
    ) -> tuple[list[str], list[Chunk]]:
        """Chunk `before`, then `items` marked as a list, then `after`."""
        lines = [*before, *items, *after]
        listLines = (len(before) + 1, len(before) + len(items))
        sections = [TopicSection("Shop", "", 1, len(lines), [listLines])]
        analysis = buildFileAnalysis(tmpPath / "shop.txt")
        return lines, chunkFile(analysis, "\n".join(lines), sections, 0)

    def testListIsNeverCutAcrossChunks(self, tmp_path):
        prose = linesOf("harbour", 50)
        items = itemsOf("orchard", 30)
        # Unprotected, the list would be cut where the first chunk fills.
        assert countTokens("\n".join(prose)) < CHUNK_MAX_TOKENS
        assert countTokens("\n".join(items)) < CHUNK_MAX_TOKENS
        assert countTokens("\n".join(prose + items)) > CHUNK_MAX_TOKENS

        lines, chunks = self.chunkWithList(tmp_path, prose, items, [])

        holding = [c for c in chunks if any(i in c.text for i in items)]
        assert holding
        assert all("\n".join(items) in chunk.text for chunk in holding)
        assert all(c.tokenCount <= CHUNK_MAX_TOKENS for c in chunks)
        for chunk in chunks:
            assert chunk.text == linesOfChunk(lines, chunk)

    def testListLongerThanAChunkIsOneChunkAndLogged(self, tmp_path, caplog):
        items = itemsOf("orchard", 100)
        listTokens = countTokens("\n".join(items))
        assert listTokens > CHUNK_MAX_TOKENS

        with caplog.at_level(logging.WARNING):
            lines, chunks = self.chunkWithList(
                tmp_path, ["Our options:"], items, ["Ask us for more."]
            )

        [holding] = [c for c in chunks if items[0] in c.text]
        assert "\n".join(items) in holding.text
        assert holding.tokenCount > CHUNK_MAX_TOKENS
        assert (holding.startLine, holding.endLine) == (2, 101)
        [warning] = chunkingWarningsOf(caplog)
        message = warning.getMessage()
        assert "shop.txt" in message and "2-101" in message
        assert str(listTokens) in message

    def testTextHoldingAMarkCharacterIsKept(self, tmp_path):
        markLike = chr(LIST_MARK_START)
        before = [f"Symbol {markLike} here."]
        items = itemsOf("orchard", 3)

        lines, chunks = self.chunkWithList(tmp_path, before, items, [])

        assert [chunk.text for chunk in chunks] == ["\n".join(lines)]


class FakeDetector:
    """`detectTopics`, giving each file one section, named after it, and
    keeping which files it was asked about and what it was told was
    covered before each."""

    def __init__(self) -> None:
        self.fileNames: list[str] = []
        self.covered: list[str] = []

    async def __call__(
        self, text: str, fileName: str, covered: str
    ) -> list[TopicSection]:
        self.fileNames.append(fileName)
        self.covered.append(covered)
        return [
            TopicSection(
                fileName, f"All of {fileName}.", 1, len(text.split("\n"))
            )
        ]


class TestChunkDocument:
    """Every readable file chunked in turn, its topics found first."""

    def writeFile(self, tmpPath: Path, name: str, text: str) -> FileAnalysis:
        path = tmpPath / name
        path.write_text(text, encoding="utf-8")
        return buildFileAnalysis(path)

    def testFilesAreChunkedInTurnAndNumberedAcross(
        self, tmp_path, monkeypatch
    ):
        detector = FakeDetector()
        monkeypatch.setattr(ragStrategy, "detectTopics", detector)
        files = [
            self.writeFile(tmp_path, "a.txt", paragraphOf("harbour", 120)),
            buildFileAnalysis(tmp_path / "broken.pdf", readable=False),
            self.writeFile(tmp_path, "empty.txt", " \n\n "),
            self.writeFile(tmp_path, "b.txt", paragraphOf("orchard", 120)),
        ]

        chunks = asyncio.run(chunkDocument(buildDocument(files, tmp_path)))

        assert detector.fileNames == ["a.txt", "b.txt"]
        assert [chunk.chunkIndex for chunk in chunks] == list(
            range(len(chunks))
        )
        names = [chunk.fileName for chunk in chunks]
        assert names == sorted(names) and set(names) == {"a.txt", "b.txt"}
        assert all(chunk.topicName == chunk.fileName for chunk in chunks)

    def testEachFileIsToldWhatTheFilesBeforeCovered(
        self, tmp_path, monkeypatch
    ):
        detector = FakeDetector()
        monkeypatch.setattr(ragStrategy, "detectTopics", detector)
        files = [
            self.writeFile(tmp_path, "a.txt", paragraphOf("harbour", 20)),
            self.writeFile(tmp_path, "b.txt", paragraphOf("orchard", 20)),
            self.writeFile(tmp_path, "c.txt", paragraphOf("meadow", 20)),
        ]

        asyncio.run(chunkDocument(buildDocument(files, tmp_path)))

        assert detector.covered == [
            "",
            "File a.txt:\n- a.txt\n  All of a.txt.",
            "File a.txt:\n- a.txt\n  All of a.txt.\n\n"
            "File b.txt:\n- b.txt\n  All of b.txt.",
        ]

    def testLongFileIsWarnedOfAndChunked(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(ragStrategy, "detectTopics", FakeDetector())
        analysis = self.writeFile(tmp_path, "long.txt", paragraphOf("a", 50))
        analysis.wordCount = SOFT_MAX_FILE_WORDS + 1

        with caplog.at_level(logging.WARNING):
            chunks = asyncio.run(
                chunkDocument(buildDocument([analysis], tmp_path))
            )

        assert chunks
        warnings = chunkingWarningsOf(caplog)
        assert len(warnings) == 1
        assert "long.txt" in warnings[0].getMessage()
        assert str(SOFT_MAX_FILE_WORDS + 1) in warnings[0].getMessage()

    def testFileAtTheWordLimitIsNotWarnedOf(
        self, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.setattr(ragStrategy, "detectTopics", FakeDetector())
        analysis = self.writeFile(tmp_path, "ok.txt", paragraphOf("a", 50))
        analysis.wordCount = SOFT_MAX_FILE_WORDS

        with caplog.at_level(logging.WARNING):
            asyncio.run(chunkDocument(buildDocument([analysis], tmp_path)))

        assert not chunkingWarningsOf(caplog)


class FakePinecone:
    """Pinecone, keeping every record it is asked to add."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    async def add(self, namespace: str, records: list[dict]) -> int:
        self.records.extend(records)
        return len(records)


class TestSaveChunks:
    """Each chunk saved with its file, topic and lines."""

    def testRecordKeepsTopicAndLines(self, monkeypatch):
        pinecone = FakePinecone()
        monkeypatch.setattr(ragStrategy, "getPineconeDb", lambda: pinecone)
        chunk = Chunk(
            chunkIndex=3,
            fileName="town.txt",
            text="The harbour is deep.",
            tokenCount=5,
            topicName="Harbour",
            topicContext="Boats and tides.",
            startLine=12,
            endLine=14,
        )

        saved = asyncio.run(saveChunks(RAG_ID, PROJECT_ID, [chunk]))

        assert saved == 1
        assert pinecone.records == [
            {
                "_id": f"{RAG_ID}#3",
                "chunkText": "The harbour is deep.",
                "rag_id": RAG_ID,
                "project_id": PROJECT_ID,
                "file_name": "town.txt",
                "chunk": 3,
                "topic_name": "Harbour",
                "topic_context": "Boats and tides.",
                "start_line": 12,
                "end_line": 14,
            }
        ]
