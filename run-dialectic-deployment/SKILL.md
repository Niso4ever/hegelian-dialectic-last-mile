---
name: run-dialectic-deployment
description: (Historical) Run the classic DSPy Hegelian pipeline (now in archive/). Use to exercise thesis→antithesis→aufhebung on the original engine or understand the pre-Last-Mile design. The active studio is in ../Last Mile/.
---

# Run: Hegelian Dialectic Deployment (classic DSPy pipeline — archived)

A DSPy + GPT-4o-mini pipeline that runs a five-stage Hegelian dialectic on any
question: multi-hop Tavily retrieval → **thesis** → **antithesis** (ReAct +
Tavily) → internal contradiction → **aufhebung/synthesis**. The production
surface is a CLI (`run_deployment.py`); there is also a secondary iterative
engine (`iterative_dialectic.py`) and a Streamlit UI on top of it.

**It needs real API keys** — there is no demo/offline mode. Keys live in
`archive/27-Dialectic_Deployment/.env` (`OPENAI_API_KEY`, `TAVILY_API_KEY`; the iterative
engine also needs `GEMINI_API_KEY`). Every run makes real, billed calls (a few
cents, ~60-120s for the CLI).

**All paths below are relative to the archived classic engine:**
`archive/27-Dialectic_Deployment/` (after Phase 1 consolidation).

The original smoke driver is still inside the archived tree.
See `../archive/README.md`.

## Prerequisites

Python 3.12 with the deps already importable in this repo's active venv
(`/home/niso4ever/AIarch/agents/.venv`). If starting clean:

```bash
pip install dspy-ai tavily-python openai python-dotenv streamlit pydantic-ai
```

Confirm `.env` has the keys (the scripts load it themselves):

```bash
grep -E '^(OPENAI_API_KEY|TAVILY_API_KEY|GEMINI_API_KEY)=' .env
```

## Run (agent path) — the smoke driver

This is the primary handle. It drives the CLI on one question and asserts all
four dialectic stages rendered; exit 0 = healthy pipeline.

```bash
./.claude/skills/run-dialectic-deployment/smoke.sh
./.claude/skills/run-dialectic-deployment/smoke.sh "Should cities ban cars from downtown?"
```

Expected tail:

```
  ✓ stage present: [THESIS]
  ✓ stage present: [ANTITHESIS]
  ✓ stage present: AUFHEBUNG / SYNTHESIS
  ✓ stage present: [FINAL ANSWER]
✅ SMOKE PASSED — full thesis→antithesis→aufhebung→answer chain rendered
```

Use the smoke driver after any change to `dialectic_modules.py`,
`run_deployment.py`, the signatures, or the optimized-weight JSONs — it is the
fastest confirmation the chain still produces all four stages.

## Run (CLI directly)

```bash
python3 run_deployment.py --example                              # built-in demo question
python3 run_deployment.py --question "Is universal basic income viable?"
python3 run_deployment.py --interactive                          # REPL; type 'quit' to exit
python3 run_deployment.py --batch questions.txt                  # one question per line → reports/batch_results.json
python3 run_deployment.py --help
```

Drive interactive mode non-interactively by piping stdin (how the harness can
poke it without a TTY):

```bash
printf 'Should AI be open source?\nquit\n' | python3 run_deployment.py --interactive
```

## Run (Streamlit UI — secondary, iterative engine)

Launches the multi-cycle iterative dialectic with a settings sidebar. Boots
headless and serves on the chosen port (verified: HTTP 200, `/_stcore/health`
returns `ok`):

```bash
python3 -m streamlit run streamlit_dialectic_ui.py --server.headless true --server.port 8533
# probe in another shell:
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8533/      # → 200
curl -s http://localhost:8533/_stcore/health                          # → ok
```

The iterative CLI engine behind it (`python3 iterative_dialectic.py`) needs
`GEMINI_API_KEY` for generation + `OPENAI_API_KEY` for the critic, runs 2-5 min
per question across refinement cycles, and is the heavier path — prefer the
`run_deployment.py` CLI for quick verification.

## Historical note (as of consolidation)

The classic DSPy pipeline originally lived in `27-Dialectic_Deployment/`.
During Phase 1 cleanup that tree (and Dialectic2) was moved to `../archive/`.

The active Dialectic Studio (`../Last Mile/`) now has Opus emit the full
structured dialectic directly (`emit_dialectic` tool) instead of calling a
`run_dialectic` sub-pipeline tool. The skill definition below is kept for
reference / if you want to revive the older "Opus delegates to DSPy engine"
pattern.

```bash
cd ..        # into 1-Course/Last Mile
python3 orchestrator.py            # DEMO_MODE: prints a StudioResponse, zero API calls
python3 -m streamlit run dialectic_studio.py --server.headless true --server.port 8534
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8534/   # → 200
```

- **DEMO_MODE is on by default** → fully clickable at zero cost (canned output).
- Untick "Demo mode" in the sidebar for a real run — needs `ANTHROPIC_API_KEY`
  (Opus) + `OPENAI_API_KEY` (this pipeline) + `TAVILY_API_KEY` in `../.env`.
- **Verified live** (`claude-opus-4-7`, query "Should AI development be open
  source?"): Opus called `run_dialectic` then `web_search` and integrated both —
  transcript at `../reports/live_run_opus47.md`.
- **Opus 4.7+ deprecates `temperature`** — the orchestrator omits it for
  `claude-opus-4-7` / `claude-opus-4-8`; sending it returns HTTP 400.

## Direct invocation (import the pipeline)

To exercise the DSPy pipeline without the CLI wrapper:

```bash
python3 - <<'PY'
from run_deployment import configure_dspy
from dialectic_modules import DialecticalPipeline
configure_dspy()
pipe = DialecticalPipeline(load_optimized=True)
pred = pipe(question="Is remote work better than office work?")
print(pred.thesis[:120]); print(pred.synthesis[:120])
PY
```

## Gotchas

- **Stale docs lie about filenames.** `QUICK_START.md` / `README.md` reference
  `run_deployment_fixed.py` and paths under `/home/niso4ever/score/…` — neither
  exists. The real entrypoint is `run_deployment.py` in this folder. Even the
  script's own `--help` and error strings print `run_deployment_fixed.py`;
  ignore that, use `run_deployment.py`.
- **No DEMO_MODE.** Unlike the course templates, this folder has no offline
  path. The `SKIP_SEARCH` line in `.env` is dead config — not read anywhere in
  the code. Every run hits OpenAI + Tavily for real.
- **`--question` takes the rest of argv** (`" ".join(sys.argv[2:])`), so quoting
  is optional but safe; `--batch` and the default no-arg run, by contrast,
  default to running the example.
- **Errors still exit 0.** On an internal failure the pipeline prints an
  `❌ ERROR` banner but the process exits 0. The smoke driver greps for that
  banner and fails anyway — don't rely on exit code alone if scripting your own.
- **`GOOGLE_API_KEY` + `GEMINI_API_KEY` both set** → pydantic-ai prints
  "Using GOOGLE_API_KEY" repeatedly on import. Harmless noise.
- **`.gitignore` excludes `.env`** but the working copy is present with live
  keys; a fresh clone will not have them.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `❌ CRITICAL: OPENAI_API_KEY missing from .env` | Add `OPENAI_API_KEY=sk-...` to `archive/27-Dialectic_Deployment/.env`. |
| `Tavily search error: ...` in the antithesis stage | Check `TAVILY_API_KEY` in the archived `.env`. |
| `ModuleNotFoundError: dialectic_modules` | cd into `archive/27-Dialectic_Deployment/` first (the scripts rely on local imports). |
| Iterative engine exits with `GEMINI_API_KEY missing` | The iterative path needs Gemini for generation; add `GEMINI_API_KEY` to `.env`. |
