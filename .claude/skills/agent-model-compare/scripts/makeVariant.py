"""Clone the kept Solvane agent with every node on one model: guard,
support, knowledge gaps and history. Prompts, edges, agent details and
rag stay the same; only the node types change. The new records go to
<records.json>, with each template node's id and name, for the other
scripts and for dropVariant.py.

    RAG_ENV=test uv run python makeVariant.py <model> <label> <records.json>
        [reasoningEffort]

The model must be in src/LLM/configLLM.json, on a provider with a guard
and a knowledge-gap node: openai, or meta (whose knowledge-gap node
runServer.py adds). Reasoning: `none` on openai and `minimal` on meta,
unless given. The history node takes no reasoning setting.
"""

import json
import pathlib
import sys
import uuid
from datetime import datetime, timezone

sys.path.insert(0, "Ptest/documentProcessing")

from dummyData import openFirestore  # noqa: E402

BASE_AGENT_ID = "f128f224-1af2-4a0e-a83c-4b1c2317134f"
CONFIG_LLM = json.loads(
    pathlib.Path("src/LLM/configLLM.json").read_text("utf-8")
)
# What each node type does, by its handler.
JOB_OF_HANDLER = {
    "openai_guard": "guard",
    "meta_guard": "guard",
    "openai_chat": "chat",
    "meta_chat": "chat",
    "openai_knowledge_gap": "gap",
    "meta_knowledge_gap": "gap",
    "chat_history": "history",
}
# The handler for each job, by provider.
HANDLER_FOR = {
    "openai": {
        "guard": "openai_guard",
        "chat": "openai_chat",
        "gap": "openai_knowledge_gap",
        "history": "chat_history",
    },
    "meta": {
        "guard": "meta_guard",
        "chat": "meta_chat",
        "gap": "meta_knowledge_gap",
        "history": "chat_history",
    },
}
DEFAULT_REASONING = {"openai": "none", "meta": "minimal"}


def providerOf(model: str) -> str:
    """The provider configLLM.json lists `model` under."""
    for provider, models in CONFIG_LLM.items():
        if model in models:
            return provider
    raise SystemExit(f"{model!r} is not in configLLM.json")


def newId() -> str:
    """A fresh UUID v4, as the schemas' ids are."""
    return str(uuid.uuid4())


def main() -> None:
    model, label, recordsPath = sys.argv[1], sys.argv[2], sys.argv[3]
    provider = providerOf(model)
    if provider not in HANDLER_FOR:
        raise SystemExit(f"No guard or gap node on provider {provider!r}")
    reasoning = (
        sys.argv[4] if len(sys.argv) > 4 else DEFAULT_REASONING[provider]
    )
    firestoreClient = openFirestore()
    baseAgent = firestoreClient.collection("agents").document(
        BASE_AGENT_ID
    ).get().to_dict()
    baseTemplate = firestoreClient.collection("agent_templates").document(
        baseAgent["template_id"]
    ).get().to_dict()
    now = datetime.now(timezone.utc)
    stamps = {"created_at": now, "updated_at": now}
    projectId = baseAgent["project_id"]

    nodeTypes, nodeNames, idSwaps = [], {}, {}
    for node in baseTemplate["nodes"]:
        baseType = firestoreClient.collection("node_types").document(
            node["node_type_id"]
        ).get().to_dict()
        job = JOB_OF_HANDLER[baseType["handler"]]
        if job == "history":
            config = {"provider": provider, "model": model}
        else:
            config = {"model": model, "reasoning_effort": reasoning}
        nodeType = {
            "_id": newId(),
            "project_id": projectId,
            "category": baseType["category"],
            "handler": HANDLER_FOR[provider][job],
            "name": f"Compare {label} {node['name']}",
            "config": config,
            "is_active": True,
            **stamps,
        }
        nodeTypes.append(nodeType)
        idSwaps[node["node_type_id"]] = nodeType["_id"]
        idSwaps[node["id"]] = newId()
        nodeNames[idSwaps[node["id"]]] = node["name"]

    templateText = json.dumps(baseTemplate, default=str)
    for oldId, freshId in idSwaps.items():
        templateText = templateText.replace(oldId, freshId)
    template = json.loads(templateText)
    template.update({
        "_id": newId(),
        "name": f"Compare {label} ({model})",
        **stamps,
    })
    for node in template["nodes"]:
        node.update(stamps)
    agent = {
        **baseAgent,
        "_id": newId(),
        "name": f"Compare {label} ({model})",
        "template_id": template["_id"],
        **stamps,
    }

    batch = firestoreClient.batch()
    for nodeType in nodeTypes:
        batch.set(
            firestoreClient.collection("node_types").document(
                nodeType["_id"]
            ),
            nodeType,
        )
    batch.set(
        firestoreClient.collection("agent_templates").document(
            template["_id"]
        ),
        template,
    )
    batch.set(
        firestoreClient.collection("agents").document(agent["_id"]), agent
    )
    batch.commit()
    firestoreClient.close()

    records = {
        "label": label,
        "model": model,
        "provider": provider,
        "reasoning": reasoning,
        "projectId": projectId,
        "agentId": agent["_id"],
        "templateId": template["_id"],
        "nodeTypeIds": [nodeType["_id"] for nodeType in nodeTypes],
        "handlers": {
            nodeType["name"]: nodeType["handler"] for nodeType in nodeTypes
        },
        "nodeNames": nodeNames,
    }
    pathlib.Path(recordsPath).write_text(
        json.dumps(records, indent=1), "utf-8"
    )
    print(json.dumps(records, indent=1))


main()
