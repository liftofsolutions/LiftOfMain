"""The report's tables, in Markdown, from the hand verdicts, both runs'
turns and their costSummary.json (costs.py):

- verdicts per run, by category, and the causes of the failures
- cross comparison: turns each run failed that the other passed
- tokens per node over the whole run, model cost, Pinecone, total, and
  the cost per 1,000 / 100,000 / 1,000,000 messages
- the failed turns side by side, then every turn: the message, each
  run's reply and each run's verdict

    uv run python tables.py <verdicts.json> <out.md>
        <label>=<title>=<runDir> <label>=<title>=<runDir>

A verdict is ["correct" | "minor" | "partial" | "wrong", cause, note];
partial and wrong are failures.
"""

import json
import pathlib
import statistics
import sys
from collections import Counter

FAILED = ("partial", "wrong")
VERDICTS = ("correct", "minor", "partial", "wrong")
NODES = ("guard", "support", "gaps", "history")
CATEGORIES = (
    "fact", "calc", "gap", "unknown", "premise", "memory", "persona",
    "guard", "push",
)
SCALES = (1_000, 100_000, 1_000_000)


def readLines(path: pathlib.Path) -> list[dict]:
    """The JSON lines of `path`."""
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def cell(text: str) -> str:
    """`text` as one Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", "<br>").strip()


def verdictOf(verdicts: dict, turn: int, label: str) -> list[str]:
    """The run's verdict on `turn`, padded to verdict, cause, note."""
    entry = verdicts["turns"][str(turn)][label]
    return (list(entry) + ["", ""])[:3]


def verdictText(verdict: list[str]) -> str:
    """A verdict as a cell: the verdict, its cause, its note."""
    word, cause, note = verdict
    text = f"**{word}**"
    if cause:
        text += f" ({cause})"
    if note:
        text += f": {note}"
    return text


def dollars(value: float) -> str:
    """`value` in USD, as precise as it needs."""
    return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def main() -> None:
    verdicts = json.loads(pathlib.Path(sys.argv[1]).read_text("utf-8"))
    outPath = pathlib.Path(sys.argv[2])
    runs = []
    for spec in sys.argv[3:5]:
        label, title, runDir = spec.split("=", 2)
        runDir = pathlib.Path(runDir)
        runs.append({
            "label": label,
            "title": title,
            "turns": readLines(runDir / "turns.jsonl"),
            "cost": json.loads(
                (runDir / "costSummary.json").read_text("utf-8")
            ),
        })
    turnCount = len(runs[0]["turns"])
    turnNumbers = range(1, turnCount + 1)
    lines = []
    titles = " | ".join(run["title"] for run in runs)
    rule = " | ".join("---" for _ in runs)

    lines += ["## Verdicts", "", f"| | {titles} |", f"| --- | {rule} |"]
    counts = {
        run["label"]: Counter(
            verdictOf(verdicts, turn, run["label"])[0] for turn in turnNumbers
        )
        for run in runs
    }
    for word in VERDICTS:
        row = " | ".join(str(counts[run["label"]][word]) for run in runs)
        lines.append(f"| {word.capitalize()} | {row} |")
    row = " | ".join(
        f"**{sum(counts[run['label']][word] for word in FAILED)}**"
        for run in runs
    )
    lines.append(f"| **Failed** (partial + wrong) | {row} |")
    for category in CATEGORIES:
        inCategory = [
            turn for turn in turnNumbers
            if runs[0]["turns"][turn - 1]["cat"] == category
        ]
        if not inCategory:
            continue
        passed = [
            sum(
                verdictOf(verdicts, turn, run["label"])[0] not in FAILED
                for turn in inCategory
            )
            for run in runs
        ]
        row = " | ".join(f"{count}/{len(inCategory)}" for count in passed)
        lines.append(f"| Passed: {category} | {row} |")
    lines.append("")

    lines += ["## Failures by cause", "", f"| Cause | {titles} |",
              f"| --- | {rule} |"]
    causes = sorted({
        verdictOf(verdicts, turn, run["label"])[1]
        for run in runs for turn in turnNumbers
        if verdictOf(verdicts, turn, run["label"])[0] in FAILED
    })
    for cause in causes:
        cells = []
        for run in runs:
            failedTurns = [
                f"T{turn}" for turn in turnNumbers
                if verdictOf(verdicts, turn, run["label"])[0] in FAILED
                and verdictOf(verdicts, turn, run["label"])[1] == cause
            ]
            cells.append(f"{len(failedTurns)}: {', '.join(failedTurns)}"
                         if failedTurns else "0")
        lines.append(f"| {cause or '-'} | {' | '.join(cells)} |")
    lines.append("")

    first, second = runs
    def failedIn(run: dict, turn: int) -> bool:
        return verdictOf(verdicts, turn, run["label"])[0] in FAILED
    groups = {
        "Both failed": [
            turn for turn in turnNumbers
            if failedIn(first, turn) and failedIn(second, turn)
        ],
        f"Only {first['title']} failed": [
            turn for turn in turnNumbers
            if failedIn(first, turn) and not failedIn(second, turn)
        ],
        f"Only {second['title']} failed": [
            turn for turn in turnNumbers
            if failedIn(second, turn) and not failedIn(first, turn)
        ],
    }
    lines += ["## Cross comparison", "", "| | Turns |", "| --- | --- |"]
    for name, turns in groups.items():
        listed = ", ".join(f"T{turn}" for turn in turns) or "none"
        lines.append(f"| {name} ({len(turns)}) | {listed} |")
    lines.append("")

    lines += ["## Tokens by node, whole run", ""]
    for run in runs:
        cost = run["cost"]
        lines += [
            f"**{run['title']}** ({cost['model']}), {cost['messages']} "
            "messages:",
            "",
            "| Node | Calls | Input | of it cached | Output | of it "
            "reasoning | Model cost |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for node in NODES:
            used = cost["nodes"].get(node, {})
            lines.append(
                f"| {node} | {used.get('calls', 0)} | "
                f"{used.get('input', 0):,} | {used.get('cachedInput', 0):,} | "
                f"{used.get('output', 0):,} | {used.get('reasoning', 0):,} | "
                f"{dollars(used.get('dollars', 0))} |"
            )
        total = cost["total"]
        totalDollars = dollars(total["dollars"])
        lines += [
            f"| **All nodes** | {total.get('calls', 0)} | "
            f"**{total.get('input', 0):,}** | {total.get('cachedInput', 0):,} "
            f"| **{total.get('output', 0):,}** | "
            f"{total.get('reasoning', 0):,} | **{totalDollars}** |",
            "",
        ]

    lines += ["## Cost, model and Pinecone", "", f"| | {titles} |",
              f"| --- | {rule} |"]
    rows = [
        ("Model cost, 100 messages",
         lambda cost: dollars(cost["total"]["dollars"])),
        ("Rag searches (Pinecone queries)",
         lambda cost: str(cost["pinecone"]["searches"])),
        ("Pinecone read units",
         lambda cost: str(cost["pinecone"]["readUnits"])),
        ("Query embedding tokens",
         lambda cost: f"{cost['pinecone']['embedTokens']:,}"),
        ("Pinecone cost, 100 messages",
         lambda cost: dollars(cost["pinecone"]["dollars"])),
        ("**Total, 100 messages**",
         lambda cost: f"**{dollars(cost['allDollars'])}**"),
    ]
    for scale in SCALES:
        rows.append((
            f"Total per {scale:,} messages",
            lambda cost, scale=scale: dollars(
                cost["allDollars"] * scale / cost["messages"]
            ),
        ))
    for name, valueOf in rows:
        row = " | ".join(valueOf(run["cost"]) for run in runs)
        lines.append(f"| {name} | {row} |")
    for run in runs:
        seconds = run["cost"]["seconds"]
        run["latency"] = (
            f"{statistics.mean(seconds):.1f} / "
            f"{statistics.median(seconds):.1f} / "
            f"{seconds[int(len(seconds) * 0.9)]:.1f} / {max(seconds):.1f}"
        )
    row = " | ".join(run["latency"] for run in runs)
    lines += [f"| Reply seconds: mean / median / p90 / max | {row} |", ""]

    # As the user asked for them: message, first reply, second reply,
    # second verdict, first verdict.
    header = (
        f"| Turn | Message | {first['title']} reply | {second['title']} "
        f"reply | {second['title']} verdict | {first['title']} verdict |"
    )
    divider = "| --- | --- | --- | --- | --- | --- |"

    def turnRow(turn: int) -> str:
        item = first["turns"][turn - 1]
        firstVerdict = verdictText(verdictOf(verdicts, turn, first["label"]))
        secondVerdict = verdictText(
            verdictOf(verdicts, turn, second["label"])
        )
        return (
            f"| T{turn} [{item['cat']}] | {cell(item['q'])}<br><br>"
            f"*Key: {cell(item['expect'])}* | "
            f"{cell(first['turns'][turn - 1]['answer'])} | "
            f"{cell(second['turns'][turn - 1]['answer'])} | "
            f"{cell(secondVerdict)} | {cell(firstVerdict)} |"
        )
    failedTurns = [
        turn for turn in turnNumbers
        if failedIn(first, turn) or failedIn(second, turn)
    ]
    lines += ["## Failed messages side by side", "", header, divider]
    lines += [turnRow(turn) for turn in failedTurns]
    lines += ["", "## Every message side by side", "", header, divider]
    lines += [turnRow(turn) for turn in turnNumbers]
    outPath.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"wrote {outPath}")


main()
