"""Find a fact in the rag's own records: every line of every chunk that
matches a pattern, with its chunk number and file. For checking a reply
against the documents by hand.

    uv run python factGrep.py <allChunks.json> <regex> [regex ...]

A line is printed when it matches any pattern (case ignored).
"""

import json
import pathlib
import re
import sys


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    chunks = json.loads(pathlib.Path(sys.argv[1]).read_text("utf-8"))
    patterns = [re.compile(pattern, re.I) for pattern in sys.argv[2:]]
    records = chunks.values() if isinstance(chunks, dict) else chunks
    for record in sorted(records, key=lambda item: item["chunk"]):
        fileName = record["fileName"].split("/")[-1][:40]
        for line in (record.get("text") or "").splitlines():
            if any(pattern.search(line) for pattern in patterns):
                text = re.sub(r"\s+", " ", line).strip()[:260]
                print(f"#{record['chunk']} {fileName}: {text}")


main()
