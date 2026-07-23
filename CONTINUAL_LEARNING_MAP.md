# Continual Learning → Last Mile (Claude Structural Memory)

How `../../continual-learning-bench` is mapped into this Studio. The metaphor:
a **lab notebook with four labelled tabs** — every dialectic leaves a short,
reusable note under the right tab, and the next question reads the relevant tabs
before answering.

## Source systems

| Bench system | What it is | What we took |
|---|---|---|
| `src/systems/claude/` | Docker harness around Claude Code's **native file memory** (one fact per file + `MEMORY.md` index + frontmatter) | the **file format**: `mem_*.md` + `MEMORY.md`, already in `dialectic_memory.py` |
| `src/systems/icl_structured_memory/` | In-context memory with **4 named sections**, **model writes facts inline** (`*_add` fields), **drift → `[UNVERIFIED]`** | the **structure**: sections, inline writes, drift |

## Section mapping (DB domain → dialectic domain)

| Bench section | Last Mile section | Stores |
|---|---|---|
| `verified_joins` | `binding_constraints` | recurring deal-killers / veto gates for a topic |
| `format_quirks` | `verified_facts` | current facts grounded via `web_search` (tiers, numbers, dates) |
| `schema_map` | `transcendence_moves` | reusable aufhebung moves that resolved a tension |
| `drift_log` | `drift_log` | facts that went stale / were superseded → re-verify |

## Lifecycle (mirrors the bench)

1. **Empty at start** — `recall()` returns `""` until a topic has facts.
2. **Model writes inline** — `emit_dialectic` carries `memory_<section>` fields; Opus
   saves ≤1 short fact per section (`''` = nothing new). The bench's `*_add` pattern.
3. **Auto-fallback** — if Opus stays silent, the dialectic's own `binding_constraint`
   and `synthesis` are still stored, so memory grows.
4. **Injected before answering** — `_compose_system()` injects `recall(question)` as a
   sectioned block (`StructuralMemory.recall`), grouped by section.
5. **Drift** — a `memory_drift_log` note calls `mark_drift()`, prefixing every
   `verified_facts` entry with `[UNVERIFIED]` so Opus re-verifies before reuse.

## Where it lives

| File | Role |
|---|---|
| `dialectic_memory.py` | `MEMORY_SECTIONS`, sectioned `MemoryEntry`, `StructuralMemory.remember(section=…)`, `recall()` (grouped), `mark_drift()` |
| `orchestrator.py` | `memory_*` fields on `_emit_dialectic_tool`, `_persist_dialectic_memory()`, memory instruction in `SYSTEM_PROMPT` |
| `dialectic_studio.py` | sidebar "🧠 Topic memory" viewer shows the per-topic `MEMORY.md` |

Memory is **per topic**: each sidebar conversation has its own `memory/<slug>/`,
so a "social media liability" thread never recalls a "data-center" thread.

## Not ported (intentionally)

- The bench's Docker/`claude -p` CLI harness — Last Mile is the direct Messages
  API loop (the Phase 5 "From Loop to SDK" pattern); no SDK, no container.
- `mem0` / `ace` vendor systems — `dialectic_memory.ExemplarBank` already covers
  the few-shot-exemplar path; `Dialectic2/` has the full ACE playbook if needed.
