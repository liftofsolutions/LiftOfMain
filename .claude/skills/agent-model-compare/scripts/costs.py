"""Tokens and cost of one run: per node (input, cached input, output,
reasoning, calls) over the whole run, the model cost by PRICES; the
rag's Pinecone usage (searches, read units, embedding tokens) and its
cost; and the total. Writes <runDir>/costSummary.json and, per turn,
<runDir>/turnCosts.json.

    uv run python costs.py <runDir> <records.json>
"""

import json
import pathlib
import sys
from collections import Counter

# USD per million tokens: input, cached input, output - as
# Ptest/agents/AgentStressTest.PRICES.
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "muse-ember-1.0": (0.10, 0.004, 0.50),
}
# Pinecone serverless, Standard plan, AWS us-east-1 (pinecone.io/pricing,
# checked 2026-12-09): USD per million read units, and per million
# llama-text-embed-v2 tokens embedded at query time.
PINECONE_READ_UNIT_PRICE = 16.0
PINECONE_EMBED_TOKEN_PRICE = 0.16
NODES = ("guard", "support", "gaps", "history")
KINDS = ("calls", "input", "cachedInput", "output", "reasoning")


def readLines(path: pathlib.Path) -> list[dict]:
    """The JSON lines of `path`; none, if it does not exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def dollarsOf(model: str, call: dict) -> float:
    """The call's cost by PRICES."""
    inputPrice, cachedPrice, outputPrice = PRICES[model]
    fresh = call["input"] - call["cachedInput"]
    return (
        fresh * inputPrice
        + call["cachedInput"] * cachedPrice
        + call["output"] * outputPrice
    ) / 1e6


def main() -> None:
    runDir = pathlib.Path(sys.argv[1])
    records = json.loads(pathlib.Path(sys.argv[2]).read_text("utf-8"))
    nodeNames = records["nodeNames"]
    calls = readLines(runDir / "calls.jsonl")
    turns = readLines(runDir / "turns.jsonl")
    pinecone = readLines(runDir / "pinecone.jsonl")

    byNode = {node: Counter() for node in NODES}
    dollarsByNode = Counter()
    perTurn = {
        turn["turn"]: {"turn": turn["turn"], "dollars": 0.0, **{
            node: Counter() for node in NODES
        }}
        for turn in turns
    }
    for call in calls:
        node = nodeNames.get(call["node"], str(call["node"]))
        dollars = dollarsOf(call["model"], call)
        counts = byNode.setdefault(node, Counter())
        counts["calls"] += 1
        for kind in KINDS[1:]:
            counts[kind] += call[kind]
        dollarsByNode[node] += dollars
        row = perTurn.get(call["turn"])
        if row is not None:
            row.setdefault(node, Counter())["calls"] += 1
            for kind in KINDS[1:]:
                row[node][kind] += call[kind]
            row["dollars"] += dollars

    readUnits = sum(entry["readUnits"] or 0 for entry in pinecone)
    embedTokens = sum(entry["embedTokens"] or 0 for entry in pinecone)
    pineconeDollars = (
        readUnits * PINECONE_READ_UNIT_PRICE
        + embedTokens * PINECONE_EMBED_TOKEN_PRICE
    ) / 1e6
    modelDollars = sum(dollarsByNode.values())
    total = Counter()
    for counts in byNode.values():
        total.update(counts)
    summary = {
        "model": records["model"],
        "messages": len(turns),
        "status200": sum(turn["status"] == 200 for turn in turns),
        "nodes": {
            node: {**dict(counts), "dollars": dollarsByNode[node]}
            for node, counts in byNode.items()
        },
        "total": {**dict(total), "dollars": modelDollars},
        "pinecone": {
            "searches": len(pinecone),
            "readUnits": readUnits,
            "embedTokens": embedTokens,
            "readDollars": readUnits * PINECONE_READ_UNIT_PRICE / 1e6,
            "embedDollars": embedTokens * PINECONE_EMBED_TOKEN_PRICE / 1e6,
            "dollars": pineconeDollars,
        },
        "allDollars": modelDollars + pineconeDollars,
        "seconds": sorted(turn["seconds"] for turn in turns),
    }
    (runDir / "costSummary.json").write_text(
        json.dumps(summary, indent=1), "utf-8"
    )
    (runDir / "turnCosts.json").write_text(
        json.dumps(list(perTurn.values()), indent=1), "utf-8"
    )

    print(f"== {records['label']} ({records['model']}), "
          f"{len(turns)} messages, status 200: {summary['status200']}")
    print(f"{'node':8} {'calls':>5} {'input':>10} {'cached':>9} "
          f"{'output':>8} {'reasoning':>9} {'USD':>8}")
    for node, counts in byNode.items():
        print(f"{node:8} {counts['calls']:5} {counts['input']:10,} "
              f"{counts['cachedInput']:9,} {counts['output']:8,} "
              f"{counts['reasoning']:9,} {dollarsByNode[node]:8.4f}")
    print(f"{'total':8} {total['calls']:5} {total['input']:10,} "
          f"{total['cachedInput']:9,} {total['output']:8,} "
          f"{total['reasoning']:9,} {modelDollars:8.4f}")
    print(f"pinecone: {len(pinecone)} searches, {readUnits} read units, "
          f"{embedTokens:,} embed tokens = ${pineconeDollars:.6f}")
    print(f"all: ${summary['allDollars']:.4f} for {len(turns)} messages = "
          f"${summary['allDollars'] * 1000 / max(len(turns), 1):.2f} "
          f"per 1,000")


main()
