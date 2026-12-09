"""Delete a variant agent makeVariant.py made: the agent, its template,
its node types, and the conversation of each run folder given (its chat
history and knowledge gaps, in agent_memory). The kept agent is never
touched.

    RAG_ENV=test uv run python dropVariant.py <records.json> [runDir ...]
"""

import json
import pathlib
import sys

sys.path.insert(0, "Ptest/documentProcessing")

from dummyData import openFirestore  # noqa: E402

BASE_AGENT_ID = "f128f224-1af2-4a0e-a83c-4b1c2317134f"


def main() -> None:
    records = json.loads(pathlib.Path(sys.argv[1]).read_text("utf-8"))
    if records["agentId"] == BASE_AGENT_ID:
        raise SystemExit("Refusing to delete the kept agent.")
    documents = [
        ("agents", records["agentId"]),
        ("agent_templates", records["templateId"]),
        *(("node_types", typeId) for typeId in records["nodeTypeIds"]),
    ]
    for runDir in sys.argv[2:]:
        convoPath = pathlib.Path(runDir) / "convoId.txt"
        if convoPath.exists():
            convoId = convoPath.read_text("utf-8").strip()
            documents.append(
                ("agent_memory", f"{records['agentId']}_{convoId}")
            )
    firestoreClient = openFirestore()
    batch = firestoreClient.batch()
    for collection, documentId in documents:
        batch.delete(
            firestoreClient.collection(collection).document(documentId)
        )
    batch.commit()
    firestoreClient.close()
    for collection, documentId in documents:
        print(f"deleted {collection}/{documentId}")


main()
