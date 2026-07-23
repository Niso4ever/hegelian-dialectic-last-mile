# 🌀 Last Mile — Dialectic Studio

A Streamlit studio where a user asks a **complex, contested question** and
**Claude Opus** answers it by performing a rigorous Hegelian dialectic
itself (thesis → antithesis → binding constraint → synthesis) while grounding
in live evidence when needed.

| Capability          | How it works |
|---------------------|--------------|
| Hegelian dialectic  | Opus emits full structured result via `emit_dialectic` tool (thesis/antithesis bullets, confrontation matrix, synthesis bullets tagged to tensions, binding_constraint, verdict, concrete answer) |
| Web evidence        | `web_search` tool (Tavily) — Opus calls it first when facts matter |
| Specialized screens | 9-gate hyperscale data-center deal-screen or generalized investment screen (same strict tool pattern) |
| Ensemble mode       | Generate K candidates with different analytic lenses, score with Gemini judge (cross-model), pick best |
| Structural memory   | Per-topic, file-based, human-readable memory (binding constraints, verified facts, transcendence moves, drift_log) injected into prompt |

## Architecture

```
user query
   ↓
Claude Opus (orchestrator.py)  ── Anthropic Messages tool-use loop
   ├── (optional) web_search calls for grounding
   └── emit_dialectic  → full structured DialecticResult / DealScreen / GeneralScreen
   ↓
StudioResponse + UI (confrontation matrix, memory viewer, etc.)
   ↓
dialectic_studio.py (Streamlit)
```

The **Claude Agent SDK is not used**. This is the direct Messages API agentic loop.
Course standards applied: `DEMO_MODE`, Pydantic v2 + Field descriptions, `@dataclass`
config, Google-style docstrings, `match/case` routing, strict tool schemas, and
prompt caching (with 4-breakpoint handling).

## Run

```bash
cd "1-Course/Last Mile"
pip install -r requirements.txt
streamlit run dialectic_studio.py
```

- **DEMO_MODE is ON by default** → the app is fully clickable with **zero API
  calls / zero cost**. Every stage shows canned output.
- Untick **"Demo mode"** in the sidebar to make real calls. Requires keys in
  `Last Mile/.env`: `ANTHROPIC_API_KEY` (Opus), `OPENAI_API_KEY` (dialectic),
  `TAVILY_API_KEY` (web search).

## Files

| File | Role |
|------|------|
| `orchestrator.py` | Pydantic contracts, StudioConfig, tools, public API (thin) |
| `agent_loop.py` | Core execution (demo + live Opus loops, ensemble routing) |
| `judge.py` | Ensemble judge (GPT-5.4 primary + Anthropic fallback + strict scoring) |
| `prompts.py` | All large system prompts (extracted for maintainability) |
| `dialectic_studio.py` | Streamlit multi-thread UI |
| `dialectic_memory.py` | Structural memory + maintenance (compact, prune, export) |
| `evaluate.py` | Offline eval harness (re-uses production judge rubric) |
| `websearch/` | Tavily websearch skill |
| `memory/` + `exemplars/` | Per-topic memory and global few-shot bank |
| `tests/` | Pure DEMO_MODE tests (no keys) |
| `reports/` | Outputs |

**Canonical implementation:** Last Mile is the single active version. Older iterations
(27-Dialectic_Deployment and Dialectic2) have been moved to `../archive/`.

The old DSPy pipeline is preserved in the archive if you ever want to revive the
"Opus calls sub-pipeline" pattern or study the optimized weights.

## Verified (DEMO_MODE)

- `python orchestrator.py` → demo `StudioResponse` JSON, exit 0, no network.
- `streamlit run dialectic_studio.py` → works, fully interactive at zero cost.
- Strict tool schemas (`additionalProperties: false`), correct prompt caching
  (≤4 breakpoints), and DEMO_MODE fidelity are the guardrails.
