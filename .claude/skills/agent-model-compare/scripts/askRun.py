"""Ask the questions in one new conversation with a variant agent, one
at a time, and write per turn the answer and every rag search made for
it (from the server's searches.jsonl, by turn).

    uv run python askRun.py <port> <records.json> <runDir> <questions.json>
        [pause]

By default each message waits until the server says the last turn's run
has ended and saved its chat history (saved.jsonl), so every turn reads
the whole conversation. A pause in seconds instead sends the next
message that long after the reply, whether the history is saved or not:
a customer who answers fast. The agent does not queue runs of one
conversation, so a message sent before the last run saved loses a turn
from the history.

Turns go to <runDir>/turns.jsonl; the conversation id to convoId.txt.
The server for the run must write into the same <runDir>.
"""

import json
import pathlib
import sys
import time
import uuid

import httpx

PORT = int(sys.argv[1])
RECORDS = json.loads(pathlib.Path(sys.argv[2]).read_text("utf-8"))
RUN_DIR = pathlib.Path(sys.argv[3])
QUESTIONS = json.loads(pathlib.Path(sys.argv[4]).read_text("utf-8"))
PAUSE = float(sys.argv[5]) if len(sys.argv) > 5 else None
URL = (
    f"http://127.0.0.1:{PORT}/agents/{RECORDS['projectId']}/"
    f"{RECORDS['agentId']}/query"
)
SEARCHES_PATH = RUN_DIR / "searches.jsonl"
SAVED_PATH = RUN_DIR / "saved.jsonl"
TURNS_PATH = RUN_DIR / "turns.jsonl"
# The longest wait for a turn's run to save, and how often to look.
SAVE_TIMEOUT_SECONDS = 180
POLL_SECONDS = 0.25


def readLines(path: pathlib.Path) -> list[dict]:
    """The JSON lines of `path`; none, if it does not exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def waitForSave(turn: int) -> float:
    """Wait until the server has saved `turn`'s run; the seconds waited."""
    started = time.time()
    while time.time() - started < SAVE_TIMEOUT_SECONDS:
        if any(entry["turn"] == turn for entry in readLines(SAVED_PATH)):
            return time.time() - started
        time.sleep(POLL_SECONDS)
    print(f"T{turn}: no save after {SAVE_TIMEOUT_SECONDS}s", flush=True)
    return time.time() - started


def main() -> None:
    convoId = str(uuid.uuid4())
    (RUN_DIR / "convoId.txt").write_text(convoId, "utf-8")
    for turn, item in enumerate(QUESTIONS, 1):
        began = time.time()
        try:
            response = httpx.post(
                URL, json={"message": item["q"], "convoId": convoId},
                timeout=300,
            )
            status = response.status_code
            try:
                answer = response.json().get("answer", response.text)
            except ValueError:
                answer = response.text
        except httpx.HTTPError as error:
            status, answer = None, f"!! {error!r}"
        ended = time.time()
        if PAUSE is None:
            savedAfter = waitForSave(turn)
        else:
            time.sleep(PAUSE)
            savedAfter = None
        searches = [
            search for search in readLines(SEARCHES_PATH)
            if search["turn"] == turn
        ]
        record = {
            "turn": turn, "cat": item["cat"], "q": item["q"],
            "expect": item["expect"], "evidence": item["evidence"],
            "answer": answer, "status": status,
            "seconds": round(ended - began, 1),
            "savedAfter": savedAfter,
            "began": began, "ended": ended,
            "searches": searches,
        }
        with open(TURNS_PATH, "a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"T{turn} [{item['cat']}] {ended - began:.1f}s status {status}"
            f" | searches {len(searches)}",
            flush=True,
        )


main()
