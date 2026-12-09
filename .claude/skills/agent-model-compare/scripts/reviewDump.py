"""Both runs side by side, as text to judge by hand: per turn the
message, the answer key and its evidence, then for each run its searches
(node, query, records found as file #chunk) and its reply.

    uv run python reviewDump.py <out.txt> <label>=<runDir>=<records.json>
        <label>=<runDir>=<records.json> [firstTurn lastTurn]
"""

import json
import pathlib
import sys


def readLines(path: pathlib.Path) -> list[dict]:
    """The JSON lines of `path`."""
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def main() -> None:
    outPath = pathlib.Path(sys.argv[1])
    runs = []
    for spec in sys.argv[2:4]:
        label, runDir, recordsPath = spec.split("=")
        records = json.loads(pathlib.Path(recordsPath).read_text("utf-8"))
        turns = readLines(pathlib.Path(runDir) / "turns.jsonl")
        runs.append((label, turns, records["nodeNames"]))
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    last = int(sys.argv[5]) if len(sys.argv) > 5 else len(runs[0][1])
    lines = []
    for index in range(first - 1, last):
        base = runs[0][1][index]
        lines.append(f"\n######## T{base['turn']} [{base['cat']}] {base['q']}")
        lines.append(f"KEY: {base['expect']}")
        lines.append(f"EVIDENCE: {base['evidence']}")
        for label, turns, nodeNames in runs:
            turn = turns[index]
            lines.append(f"--- {label} ({turn['seconds']}s, status "
                         f"{turn['status']})")
            for search in turn["searches"]:
                node = nodeNames.get(search["node"], search["node"])
                found = " ".join(
                    f"{match['fileName'][:2]}#{match['chunk']}"
                    for match in search["matches"]
                )
                lines.append(f"  [{node}] {search['query'][:110]!r}: {found}")
            lines.append(f"  REPLY: {turn['answer']}")
    outPath.write_text("\n".join(lines), "utf-8")
    print(f"wrote {outPath} ({len(lines)} lines)")


main()
