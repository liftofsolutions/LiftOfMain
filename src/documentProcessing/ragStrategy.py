"""Which kind of rag a document gets, and the work each kind does.

    strategy = selectStrategy(analysis.totals()["tokenCount"])

* Up to PLAIN_TEXT_MAX_TOKENS - plain text. The document is small enough
  to give a model whole, so `savePlainText` saves its text and link on the
  rag's record.
* Above that, however large - simple rag. `chunkDocument` takes the files
  one at a time. A file of more than SOFT_MAX_FILE_WORDS words is logged
  as one the rag may answer from less well, and chunked all the same.
  `topicDetector` has a chat model read the whole file and split its lines
  into topic sections, told what the files before it covered: the topics
  and summaries the model gave for them. Each section is cut on its own with
  LangChain's recursive splitter: at paragraphs, then lines, then the
  ends of sentences, and only then words, so a sentence is cut only when
  it alone is too long. Markdown is cut before its headings first, so a
  heading starts the chunk holding its section. A list the model marked
  is never cut: it goes whole into one chunk, alone and logged if it is
  longer than a chunk. Tokens are counted as `documentAnalyzer` counts
  them.

A chunk holds up to `RAG_CHUNK_MAX_TOKENS` tokens (700 when not set, at
most CHUNK_MAX_TOKENS_LIMIT), and starts with up to
`RAG_CHUNK_OVERLAP_TOKENS` of the chunk before it in its section (100 when
not set). The overlap is made of whole pieces - paragraphs, lines,
sentences or words, whichever the text was cut into there - so a piece
longer than the overlap is not repeated. A section's first chunk starts
instead with the section before's last BOUNDARY_OVERLAP_LINES lines, as
many of them as fit in BOUNDARY_OVERLAP_TOKENS: topic bounds are rough.

Each chunk keeps its file's name, its section's topic and summary, and the
lines of its file's text it spans - the text as `textOf` reads it.

`saveChunks` then writes a rag's chunks to Pinecone, in the rag's own
namespace, each under the id `{ragId}#{chunkIndex}`; the index embeds
their `chunkText` itself as it stores them. A batch Pinecone fails to save
is sent again on its own, straight away, up to SAVE_ATTEMPTS tries in all.
`saveIndexedRag` saves the rag's chunk count - the ids follow from it, so
none is stored.

Every write here to a rag's record in Firestore goes through `saveRag`,
which merges into the record and stamps `updated_at`; nothing is cached.
Neither strategy marks the rag ready: the job does, as it ends.
"""

import asyncio
import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from config import getServerConfig
from config.serverConfig import (
    CHUNK_MAX_TOKENS_ENV_VAR,
    CHUNK_OVERLAP_TOKENS_ENV_VAR,
    requireCount,
)
from DbAdapters import Document
from DbAdapters.pineconeDb import getPineconeDb
from DbAdapters.pineconeDb.pineconeDb import RECORDS_PER_ADD
from documentProcessing import utilities
from documentProcessing.documentAnalyzer import (
    DocumentAnalysis,
    FileAnalysis,
    countTokens,
    textOf,
)
from documentProcessing.topicDetector import (
    CoveredTopics,
    TopicSection,
    detectTopics,
)

LOGGER = logging.getLogger(__name__)

STRATEGY_PLAIN_TEXT = "plainText"
STRATEGY_SIMPLE_RAG = "simpleRag"

PLAIN_TEXT_MAX_TOKENS = 10_000
# Used when RAG_CHUNK_MAX_TOKENS and RAG_CHUNK_OVERLAP_TOKENS are not set.
DEFAULT_CHUNK_MAX_TOKENS = 700
DEFAULT_CHUNK_OVERLAP_TOKENS = 100
# The largest RAG_CHUNK_MAX_TOKENS taken.
CHUNK_MAX_TOKENS_LIMIT = 1_500

# Words in a file past which the rag may answer from it less well. Not a
# limit: a longer file is chunked all the same, with a warning.
SOFT_MAX_FILE_WORDS = 10_000
# What of the section before a topic section's first chunk starts with:
# its last lines, as many of these as fit in the tokens.
BOUNDARY_OVERLAP_LINES = 5
BOUNDARY_OVERLAP_TOKENS = 200
# Where text is cut, as regexes tried in turn: paragraphs, lines, the
# ends of sentences, words, then characters. Each cut is kept at the
# start of the piece after it, so the pieces join back into the text.
SENTENCE_END = r"(?<=[.!?])\s+"
PLAIN_SEPARATORS = ["\n\n", "\n", SENTENCE_END, " ", ""]
# While a section is cut, each of its lists stands as one character, from
# here on: the supplementary private use area, which text does not use.
# No separator cuts a single character, so no list is broken.
LIST_MARK_START = 0xF0000

RAG_STATUS_READY = "ready"
RAG_STATUS_FAILED = "failed"

# The field the Pinecone index embeds, as the index declares it.
PINECONE_TEXT_FIELD = "chunkText"
# Tries in all for a batch of chunks Pinecone fails to save, one straight
# after another: Pinecone's client already waits out rate limits and server
# errors within a try.
SAVE_ATTEMPTS = 3


@dataclass(slots=True)
class Chunk:
    """One piece of a document's text, ready to be indexed."""

    # Its place in the document, from 0, across all of its files.
    chunkIndex: int
    # The file it came from, by its path through any archives.
    fileName: str
    text: str
    tokenCount: int
    # The topic section it was cut from; empty when none was found.
    topicName: str
    topicContext: str
    # The lines of its file's text it spans, from 1, both included.
    startLine: int
    endLine: int


def selectStrategy(tokenCount: int) -> str:
    """The strategy for a document holding `tokenCount` tokens."""
    if tokenCount <= PLAIN_TEXT_MAX_TOKENS:
        return STRATEGY_PLAIN_TEXT
    return STRATEGY_SIMPLE_RAG


def documentTextOf(document: DocumentAnalysis) -> str:
    """The text of every readable file, one after another.

    In an archive each file's text is headed by its name, so the files can
    still be told apart. Blocking: reads the files.
    """
    texts = []
    for analysis in document.files:
        if not analysis.readable:
            continue
        text = textOf(analysis).strip()
        if document.isArchive:
            text = f"{analysis.fileName}\n\n{text}"
        texts.append(text)
    return "\n\n".join(texts)


async def saveRag(ragId: str, fields: dict) -> None:
    """Merge `fields` into the rag's record in Firestore; not cached."""
    await utilities.getFirestoreAdapter().upsertDocument(
        utilities.RAGS,
        Document(ragId, {**fields, "updated_at": datetime.now(timezone.utc)}),
        merge=True,
    )


async def savePlainText(
    ragId: str, documentLink: str, document: DocumentAnalysis
) -> None:
    """Save the document's text and link on the rag."""
    text = await asyncio.to_thread(documentTextOf, document)
    await saveRag(
        ragId,
        {
            "strategy": STRATEGY_PLAIN_TEXT,
            "document_link": documentLink,
            "text": text,
            "token_count": document.totals()["tokenCount"],
        },
    )


def separatorsFor(fileFormat: str) -> list[str]:
    """Where a file's text is cut, as regexes tried in turn: a markdown
    file's before its headings, code blocks and rules first, then any
    file's at PLAIN_SEPARATORS."""
    if fileFormat != ".md":
        return PLAIN_SEPARATORS
    markdown = RecursiveCharacterTextSplitter.get_separators_for_language(
        Language.MARKDOWN
    )
    return [*markdown[: markdown.index("\n\n")], *PLAIN_SEPARATORS]


def chunkMaxTokens() -> int:
    """The most tokens a chunk holds, as configured.

    Raises:
        ConfigurationError: If the setting is not a usable number.
    """
    return requireCount(
        getServerConfig().chunkMaxTokens,
        CHUNK_MAX_TOKENS_ENV_VAR,
        DEFAULT_CHUNK_MAX_TOKENS,
        minimum=1,
        maximum=CHUNK_MAX_TOKENS_LIMIT,
    )


def splitterFor(
    fileFormat: str, measure: Callable[[str], int] = countTokens
) -> RecursiveCharacterTextSplitter:
    """The splitter for a file's format, sized as configured, in tokens
    as `measure` counts them.

    Raises:
        ConfigurationError: If a chunk setting is not a usable number.
        ValueError: If the overlap is larger than the chunk size.
    """
    settings = {
        "chunk_size": chunkMaxTokens(),
        "chunk_overlap": requireCount(
            getServerConfig().chunkOverlapTokens,
            CHUNK_OVERLAP_TOKENS_ENV_VAR,
            DEFAULT_CHUNK_OVERLAP_TOKENS,
            minimum=0,
        ),
        "length_function": measure,
    }
    return RecursiveCharacterTextSplitter(
        separators=separatorsFor(fileFormat),
        is_separator_regex=True,
        **settings,
    )


def overlapStartOf(
    lines: list[str], previousStartLine: int, startLine: int
) -> int:
    """The line a section starting on `startLine` is chunked from.

    It goes back up to BOUNDARY_OVERLAP_LINES lines into the section
    before, which starts on `previousStartLine`, but no further than fits
    in BOUNDARY_OVERLAP_TOKENS. Blocking: counts tokens.
    """
    firstLine = max(previousStartLine, startLine - BOUNDARY_OVERLAP_LINES)
    while (
        firstLine < startLine
        and countTokens("\n".join(lines[firstLine - 1 : startLine - 1]))
        > BOUNDARY_OVERLAP_TOKENS
    ):
        firstLine += 1
    return firstLine


def piecesOf(
    fileFormat: str,
    lines: list[str],
    section: TopicSection,
    firstLine: int,
    fileName: str,
) -> list[str]:
    """The pieces a section's lines, from `firstLine`, are cut into, each
    list in the section whole in one piece.

    Each list stands as one character - a mark - while the text is cut,
    and the splitter counts a mark as the tokens of the list it stands
    for, so a list is packed into a chunk with the text around it like
    any other piece. A list of more tokens than a chunk holds is a piece
    of its own, as long as it is, and logged. Blocking: counts tokens.
    """
    text = "\n".join(lines[firstLine - 1 : section.endLine])
    maxTokens = chunkMaxTokens()
    unusedMarks = (
        chr(code)
        for code in itertools.count(LIST_MARK_START)
        if chr(code) not in text
    )
    listOfMark: dict[str, str] = {}
    markedLines: list[str] = []
    nextLine = firstLine
    for listFirstLine, listLastLine in section.listLines:
        listText = "\n".join(lines[listFirstLine - 1 : listLastLine])
        listTokens = countTokens(listText)
        if listTokens > maxTokens:
            LOGGER.warning(
                "%s: the list on lines %s-%s holds %s tokens, more than "
                "the %s of a chunk. Keeping it whole in one chunk.",
                fileName,
                listFirstLine,
                listLastLine,
                listTokens,
                maxTokens,
            )
        mark = next(unusedMarks)
        listOfMark[mark] = listText
        markedLines.extend(lines[nextLine - 1 : listFirstLine - 1])
        markedLines.append(mark)
        nextLine = listLastLine + 1
    markedLines.extend(lines[nextLine - 1 : section.endLine])

    def unmarked(piece: str) -> str:
        for mark, listText in listOfMark.items():
            piece = piece.replace(mark, listText)
        return piece

    splitter = splitterFor(
        fileFormat, lambda piece: countTokens(unmarked(piece))
    )
    pieces = splitter.split_text("\n".join(markedLines))
    return [unmarked(piece) for piece in pieces]


def chunkSection(
    fileFormat: str,
    lines: list[str],
    section: TopicSection,
    firstLine: int,
    fileName: str,
    firstIndex: int,
) -> list[Chunk]:
    """Chunk one topic section from `firstLine`, numbered from `firstIndex`.

    The lines from `firstLine` up to the section's start are the end of
    the section before; a chunk holding nothing else is dropped. Each list
    in the section is whole in one chunk, as `piecesOf` cuts it. Blocking:
    counts tokens.
    """
    overlapLength = len("\n".join(lines[firstLine - 1 : section.startLine - 1]))
    text = "\n".join(lines[firstLine - 1 : section.endLine])
    chunks: list[Chunk] = []
    searchFrom = 0
    for piece in piecesOf(fileFormat, lines, section, firstLine, fileName):
        # Pieces come in order and each is the text's own, so its place is
        # the first after the start of the one before.
        start = text.find(piece, searchFrom)
        searchFrom = start + 1
        if start + len(piece) <= overlapLength:
            continue
        startLine = firstLine + text.count("\n", 0, start)
        chunks.append(
            Chunk(
                chunkIndex=firstIndex + len(chunks),
                fileName=fileName,
                text=piece,
                tokenCount=countTokens(piece),
                topicName=section.topicName,
                topicContext=section.context,
                startLine=startLine,
                endLine=startLine + piece.count("\n"),
            )
        )
    return chunks


def chunkFile(
    analysis: FileAnalysis,
    text: str,
    sections: list[TopicSection],
    firstIndex: int,
) -> list[Chunk]:
    """Chunk a file's text, section by section, numbered from `firstIndex`.

    Each section after the first is chunked from `overlapStartOf` it.
    Blocking: counts tokens.
    """
    lines = text.split("\n")
    chunks: list[Chunk] = []
    previousStartLine = 1
    for section in sections:
        firstLine = overlapStartOf(lines, previousStartLine, section.startLine)
        chunks.extend(
            chunkSection(
                analysis.fileFormat,
                lines,
                section,
                firstLine,
                analysis.fileName,
                firstIndex + len(chunks),
            )
        )
        previousStartLine = section.startLine
    return chunks


async def chunkDocument(document: DocumentAnalysis) -> list[Chunk]:
    """Chunk every readable file of the document, numbered file after file.

    A file of more than SOFT_MAX_FILE_WORDS words is logged, and chunked
    all the same; one with no text is passed over. Each file's topics are
    found first, then its sections chunked. What the model found in each
    file - its topics and their summaries - is kept, and goes to the
    model with every file after it. Reading and chunking run in a thread,
    since they block.
    """
    chunks: list[Chunk] = []
    covered = CoveredTopics()
    for analysis in document.files:
        if not analysis.readable:
            continue
        if (analysis.wordCount or 0) > SOFT_MAX_FILE_WORDS:
            LOGGER.warning(
                "%s holds %s words, more than %s: the rag may answer from "
                "it less well. Chunking it all the same.",
                analysis.fileName,
                analysis.wordCount,
                SOFT_MAX_FILE_WORDS,
            )
        text = await asyncio.to_thread(textOf, analysis)
        if not text.strip():
            continue
        sections = await detectTopics(
            text, analysis.fileName, covered.text()
        )
        covered.add(analysis.fileName, sections)
        chunks.extend(
            await asyncio.to_thread(
                chunkFile, analysis, text, sections, len(chunks)
            )
        )
    return chunks


def recordIdOf(ragId: str, chunkIndex: int) -> str:
    """A chunk's id in Pinecone, made from its rag and its place in it."""
    return f"{ragId}#{chunkIndex}"


async def saveBatch(ragId: str, records: list[dict]) -> int:
    """Write one batch to the rag's namespace, trying again if it fails.

    Returns how many records landed. A failed try is followed at once by
    the next; after SAVE_ATTEMPTS tries the last failure is raised.
    """
    attempt = 1
    while True:
        try:
            return await getPineconeDb().add(ragId, records)
        except Exception as error:
            if attempt == SAVE_ATTEMPTS:
                raise
            LOGGER.warning(
                "Saving %s chunks in %s failed, try %s of %s: %s. Trying "
                "again.",
                len(records),
                ragId,
                attempt,
                SAVE_ATTEMPTS,
                error,
            )
            attempt += 1


async def saveChunks(ragId: str, projectId: str, chunks: list[Chunk]) -> int:
    """Write the chunks to the rag's namespace in Pinecone; how many landed.

    Pinecone embeds each chunk's text as it stores it. The chunks go in
    batches of one request each, all at once, and a batch that fails is
    tried again on its own, so chunks already saved are not embedded
    twice. If one still fails, its error is raised once every batch is
    over; the batches that landed stay, and a rerun overwrites them, since
    an id depends only on the rag and the chunk's place.
    """
    records = [
        {
            "_id": recordIdOf(ragId, chunk.chunkIndex),
            PINECONE_TEXT_FIELD: chunk.text,
            "rag_id": ragId,
            "project_id": projectId,
            "file_name": chunk.fileName,
            "chunk": chunk.chunkIndex,
            "topic_name": chunk.topicName,
            "topic_context": chunk.topicContext,
            "start_line": chunk.startLine,
            "end_line": chunk.endLine,
        }
        for chunk in chunks
    ]
    batches = [
        records[start : start + RECORDS_PER_ADD]
        for start in range(0, len(records), RECORDS_PER_ADD)
    ]
    results = await asyncio.gather(
        *(saveBatch(ragId, batch) for batch in batches),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return sum(results)


async def saveIndexedRag(
    ragId: str, documentLink: str, document: DocumentAnalysis, chunkCount: int
) -> None:
    """Save how the rag's document was indexed.

    Its chunks are `{ragId}#0` to `{ragId}#{chunkCount - 1}` in Pinecone.
    """
    await saveRag(
        ragId,
        {
            "strategy": STRATEGY_SIMPLE_RAG,
            "document_link": documentLink,
            "token_count": document.totals()["tokenCount"],
            "chunk_count": chunkCount,
        },
    )
