---
name: agent-model-compare
description: Compare two LLMs on the Solvane support agent - the 100-turn conversation run side by side with every node (guard, support, knowledge gaps, history) on model A in one run and model B in the other, every reply judged by you (never by another LLM), then a report with verdicts, a conclusion, token cost by node, Pinecone cost, the failed messages per model and cross-compared, and every message side by side. Use when asked to compare models (e.g. gpt-6-luna vs muse-ember-1.0) on the agent, or to rerun such a comparison.
---

# Compare two models on the Solvane agent, 100 turns

The kept Solvane support agent (`f128f224`, project `d1ba22b6`, rag
`4738851b`, 333 chunks) is cloned twice, each clone with **every node on one
model**. Both clones answer the same 100 messages
(`solvaneQuestions100.json`), each in a new conversation, at the same time on
two servers. You then judge all 200 replies yourself and write the report.

Never use Aether or Jungle Drift. Solvane only.

Scripts are in `scripts/`; run them from the repo root. Put everything a run
makes in `Ptest/results/<name>-<yyyymmdd>/` (git-ignored); below `$R`.

## 1. Make the two variant agents

```
RAG_ENV=test uv run python .claude/skills/agent-model-compare/scripts/makeVariant.py gpt-6-luna luna $R/recordsLuna.json
RAG_ENV=test uv run python .claude/skills/agent-model-compare/scripts/makeVariant.py muse-ember-1.0 ember $R/recordsEmber.json
```

- Same prompts, edges, agent details and rag as the kept agent; new node
  types, template and agent. The kept agent is never changed.
- Providers: `openai` (reasoning `none`) and `meta` (reasoning `minimal`);
  pass a 4th argument to change it. Other providers have no guard or
  knowledge-gap node.
- The history node takes no reasoning setting: it uses `configLLM.json`'s
  (Muse: `low`). Say so in the report.

## 2. Start one logging server per variant

```
RAG_ENV=test PYTHONIOENCODING=utf-8 uv run python .claude/skills/agent-model-compare/scripts/runServer.py 8411 $R/runLuna > $R/runLuna/server.log 2>&1   # background
RAG_ENV=test PYTHONIOENCODING=utf-8 uv run python .claude/skills/agent-model-compare/scripts/runServer.py 8412 $R/runEmber > $R/runEmber/server.log 2>&1  # background
```

`runServer.py` wraps `src/` without changing it, and writes to the run folder:
- `calls.jsonl`: every model call, with its turn and graph node
- `searches.jsonl`: every rag search, with its records
- `pinecone.jsonl`: Pinecone's read units and embedding tokens per search
- `saved.jsonl`: when each turn's chat history was saved

It also adds `meta_knowledge_gap`, which `src/` lacks. Wait for "Uvicorn
running" in both logs.

## 3. Run both conversations at once

```
uv run python .claude/skills/agent-model-compare/scripts/askRun.py 8411 $R/recordsLuna.json $R/runLuna .claude/skills/agent-model-compare/solvaneQuestions100.json   # background
uv run python .claude/skills/agent-model-compare/scripts/askRun.py 8412 $R/recordsEmber.json $R/runEmber .claude/skills/agent-model-compare/solvaneQuestions100.json  # background
```

Each message waits until the last turn's history is saved. **Do not use a
fixed pause** (the optional 5th argument) for a model comparison.

The agent does not queue the runs of one conversation. A message sent before
the last run saved loses a turn from the history. A model with a slow
knowledge-gap node then loses about every other turn. On 2026-12-09 with a
1.5 s pause, gpt-6-luna kept 43 of 100 turns. Use a pause only to measure
that race.

The run takes 20-40 minutes. All 100 replies must be status 200; check
`ask.log` and grep the server logs for `Traceback`.

## 4. Judge every reply yourself

Never hand the judging to another model or agent: the user asked for your own
judgment. The old LLM judge flipped its pick on 38% of pairs.

```
RAG_ENV=test uv run python .claude/skills/agent-model-compare/scripts/dumpChunks.py 4738851b-1826-40d6-a26f-e8ccfb5c59d5 $R/allChunks.json
uv run python .claude/skills/agent-model-compare/scripts/reviewDump.py $R/review1.txt luna=$R/runLuna=$R/recordsLuna.json ember=$R/runEmber=$R/recordsEmber.json 1 34
uv run python .claude/skills/agent-model-compare/scripts/factGrep.py $R/allChunks.json "<regex>" ...
```

- Read the dump in three batches (1-34, 35-67, 68-100). Each turn shows the
  message, the answer key, the evidence, each run's searches (node, query,
  records as file #chunk) and each reply.
- Check every claim the key does not cover against the documents with
  `factGrep.py`: extra figures, euro prices, names, reasons. A figure is
  right only if a chunk says it.
  - Seen on 2026-12-09: Luna relabelled USD-only kit prices as EUR, and
    invented an EUR 229 freight fee.
  - Its euro prices for spare parts (e.g. "USD 79 (EUR 74.26)") were real.
- Write `$R/verdicts.json`. Copy the scale and causes from the last run's
  file. Each turn is `{"luna": [verdict, cause, note], "ember": [...]}`.
  - Verdicts:
    - `correct`
    - `minor`: a detail left out, nothing false
    - `partial`: main point right, but a needed part missing or a false
      detail
    - `wrong`
  - Failed = partial + wrong.
- Causes. Blame the rag first: the model is at fault only if the records it
  got held the fact.
  - `rag`: the records lacked the fact
  - `model`: the records held it
  - `guard`: turned away, or answered alone
  - `memory`: the fact was in the chat, and the reply lost it
  - `key`: the answer key is wrong
- Known answer-key flaws: T16 (the A60 Colour three-pack is USD 59.99) and
  T58 (annual billing takes two months off). Replies that use them are
  correct.
- Before cleanup, save each conversation's `agent_memory` document. For
  memory failures, check which turns the stored history kept, and the
  summary.

## 5. Costs and tables

```
uv run python .claude/skills/agent-model-compare/scripts/costs.py $R/runLuna $R/recordsLuna.json
uv run python .claude/skills/agent-model-compare/scripts/costs.py $R/runEmber $R/recordsEmber.json
uv run python .claude/skills/agent-model-compare/scripts/tables.py $R/verdicts.json $R/tables.md "luna=Luna=$R/runLuna" "ember=Muse Ember=$R/runEmber"
```

Prices are in `costs.py`. Check them before each report:
- Models: from `Ptest/agents/AgentStressTest.PRICES`.
- Pinecone, Standard plan, AWS us-east-1: USD 16 per million read units, and
  USD 0.16 per million `llama-text-embed-v2` tokens.

Read units come from Pinecone's own response; at 333 chunks each search was
1 RU. Outside the per-message cost:
- the Standard plan's USD 50 monthly minimum
- storage, a few MB

## 6. Write the report

Write it to `Ptest/results/<name>-<yyyymmdd>.md`, in this order:
1. **What was run**: models per node, reasoning, top-k, rag, how messages
   were paced.
2. **Judge format**: who judged (you), the scale, the causes, the key flaws.
3. **Conclusion**: which model is better, by how much, and why. Say what is
   noise: one run of 100 turns.
4. **Cost analysis**:
   - input tokens per node, and output tokens per node, combined over all
     100 messages
   - model cost, Pinecone searches and read units and their cost
   - the total, per 1,000 / 100,000 / 1M messages
5. **Failed messages**: one analysis per model (each failure's basis and
   cause), then the cross comparison. Cover turns one failed and the other
   passed, turns both failed, and what each gets wrong that the other does
   not.
6. **Every message side by side**: message, Luna reply, Muse reply, Muse
   verdict, Luna verdict. `tables.py` writes these tables; paste them in.

## 7. Clean up

Stop both servers. Then delete the variants and their conversations:

```
RAG_ENV=test uv run python .claude/skills/agent-model-compare/scripts/dropVariant.py $R/recordsLuna.json $R/runLuna
RAG_ENV=test uv run python .claude/skills/agent-model-compare/scripts/dropVariant.py $R/recordsEmber.json $R/runEmber
```

Pass every run folder made with that variant, so every conversation of it is
deleted.
