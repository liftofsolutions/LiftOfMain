"""Write every chunk of a rag, from Pinecone, to one JSON file, for
factGrep.py: by record id, each with its file name, chunk number and
text.

    RAG_ENV=test uv run python dumpChunks.py <ragId> <out.json>
"""

import asyncio
import json
import pathlib
import sys

sys.path.insert(0, "src")

from DbAdapters.pineconeDb import getPineconeDb  # noqa: E402


async def main() -> None:
    ragId, outPath = sys.argv[1], pathlib.Path(sys.argv[2])
    pineconeDb = getPineconeDb()
    try:
        recordIds = await pineconeDb.listIds(ragId)
        records = await pineconeDb.fetch(ragId, recordIds)
    finally:
        await pineconeDb.close()
    chunks = {}
    for recordId, record in records.items():
        metadata = record.metadata or {}
        chunks[recordId] = {
            "id": recordId,
            "fileName": metadata.get("file_name"),
            "chunk": int(metadata.get("chunk", -1)),
            "text": metadata.get("chunkText", ""),
        }
    outPath.write_text(
        json.dumps(chunks, indent=1, ensure_ascii=False), "utf-8"
    )
    print(f"wrote {len(chunks)} chunks of rag {ragId} to {outPath}")


asyncio.run(main())
