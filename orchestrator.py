"""
Last Mile — Dialectic Studio Orchestrator
==========================================
Claude Opus answers complex contested questions by performing a full
Hegelian dialectic (thesis → antithesis → binding constraint → synthesis/aufhebung)
**itself** using strict structured tool calling, while optionally grounding
with current evidence.

Primary tools exposed to Opus:
  • emit_dialectic  → Opus directly emits the complete structured dialectic
                      (thesis_points, antithesis_points, tensions matrix,
                      synthesis_points, binding_constraint, verdict, answer, etc.)
  • web_search      → the `websearch` skill (Tavily) for fresh, citable evidence

Alternative modes: deal-screen (9-gate hyperscale DC) and general investment screen.

Pattern: the Anthropic Messages API agentic loop (Phase 5 "From Loop to SDK").
The Claude Agent SDK is NOT used. Opus decides tool order, thinks between
calls (adaptive thinking), and produces the final structured result in one
or more turns.

Course standards applied:
  • DEMO_MODE = True  → the default path runs with ZERO external calls.
  • Pydantic v2 BaseModel for every data contract (Field descriptions).
  • @dataclass for the stateless config container.
  • Google-style docstrings on the tool functions.
  • match/case only for routing by tool name.
  • Prompt caching on the system prompt + tool schemas.
  • Cross-model ensemble judge (GPT-5.4 by default) to reduce self-bias when enabled.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from dialectic_memory import MEMORY_SECTIONS, ExemplarBank, StructuralMemory

# Judge is now split (judge.py). Re-export here for compatibility + type hints.
from judge import CandidateScore, EnsembleReport, ENSEMBLE_LENSES, judge_dialectics  # noqa: E402

# Prompts extracted for maintainability
from prompts import SYSTEM_PROMPT, DEALSCREEN_SYSTEM, GENERAL_SYSTEM

# ──────────────────────────────────────────────────────────────────────────
# DEMO_MODE: course standard — the demo path must run with zero external calls.
# Flip to False (or untick it in the UI) to make real Opus + Tavily calls.
# ──────────────────────────────────────────────────────────────────────────
DEMO_MODE = True

THIS_DIR = Path(__file__).resolve().parent                     # .../Last Mile
COURSE_ROOT = THIS_DIR.parent                                  # .../50-Hegelian Dialectic
WEBSEARCH_DIR = THIS_DIR / "websearch" / "scripts"
MEMORY_DIR = THIS_DIR / "memory"          # Claude-style structural memory store
EXEMPLARS_DIR = THIS_DIR / "exemplars"    # global few-shot exemplar bank


def get_memory(namespace: str = "") -> StructuralMemory:
    """Return a structural memory store, optionally scoped to a topic namespace.

    Args:
        namespace: Per-topic slug. Empty → the shared root; otherwise the memory
            lives in memory/<namespace>/ so each conversation topic stays separate.
    """
    root = MEMORY_DIR / namespace if namespace else MEMORY_DIR
    return StructuralMemory(root=root)


def get_exemplars() -> ExemplarBank:
    """Return the global few-shot exemplar bank (promoted high-quality dialectics)."""
    return ExemplarBank(root=EXEMPLARS_DIR)

# Default trusted domains for grounding — Opus may override per-query, and the
# user can edit this list in the sidebar. Authoritative sources first.
DEFAULT_TRUSTED_DOMAINS: list[str] = [
    "reuters.com", "apnews.com", "ft.com", "bloomberg.com",
    "iea.org", "europa.eu", "imf.org", "worldbank.org",
]

# Model menu — generator models. "opus7" is strong default for dialectic quality.
# The *judge* uses a different model by default (gpt-5-4) to reduce self-bias.
MODEL_CHOICES: dict[str, str] = {
    "Claude Opus 4.7  (recommended for quality)": "claude-opus-4-7",
    "Claude Opus 4.8  (latest)": "claude-opus-4-8",
    "Claude Sonnet 4.6  (good balance)": "claude-sonnet-4-6",
    "Claude Haiku 4.5  (fastest/cheapest)": "claude-haiku-4-5-20251001",
}


# ──────────────────────────────────────────────────────────────────────────
# Config container
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class StudioConfig:
    """LLM + skill configuration set from the Streamlit sidebar."""

    model: str = "claude-opus-4-7"
    temperature: float = 0.4
    max_tokens: int = 10000  # headroom for thinking + bullets + matrix (avoids truncation)
    effort: str = "high"     # output_config effort: low|medium|high|xhigh|max (Opus 4.5–4.8, Sonnet 4.6)
    extra_system: str = ""   # extra system lens for single (non-ensemble) runs, e.g. citation pressure
    use_web_search: bool = True
    use_dialectic: bool = True
    demo_mode: bool = DEMO_MODE
    search_depth: str = "advanced"
    max_search_results: int = 5
    multi_hop: bool = False     # deep search: route each web_search through run_multi_hop
    search_hops: int = 2        # hops per multi-hop search (2–4)
    trusted_domains: list[str] = field(default_factory=lambda: list(DEFAULT_TRUSTED_DOMAINS))
    min_results_before_fallback: int = 2  # pinned search below this → retry open-web
    react_thinking: bool = True           # adaptive thinking → visible ReAct reasoning trace
    cache: bool = True          # prompt caching on system + tools + history prefix
    save_history: bool = False  # append each turn to reports/conversation.jsonl
    use_memory: bool = True     # structural cross-session memory (memory/ dir)
    memory_namespace: str = ""  # per-topic memory slug → memory/<namespace>/
    use_exemplars: bool = True  # inject promoted dialectics as few-shot exemplars
    exemplar_k: int = 1         # how many exemplars to inject
    ensemble: bool = False      # OFF by default — generate K candidates + judge, pick best
    ensemble_k: int = 3         # number of candidate dialectics when ensemble is on
    judge_model: str = "gpt-5.4"  # judge runs on a DIFFERENT model (GPT-5.4) for less self-bias vs generator
    deal_screen: bool = False     # hyperscale DC 9-gate deal-screen instead of dialectic
    general_screen: bool = False  # generalized investment screen (gates derived per project)


# ──────────────────────────────────────────────────────────────────────────
# Data contracts (Pydantic v2)
# ──────────────────────────────────────────────────────────────────────────
class SearchFinding(BaseModel):
    """One web result returned by the web_search skill."""

    title: str = Field(description="Page title of the result")
    url: str = Field(description="Source URL")
    snippet: str = Field(description="Extracted content snippet")
    score: float = Field(description="Tavily relevance score, 0-1")


class WebSearchResult(BaseModel):
    """Structured output of the web_search skill."""

    query: str = Field(description="The query that was searched")
    summary: str = Field(description="AI-generated answer summary, if any")
    findings: list[SearchFinding] = Field(
        default_factory=list, description="Ranked list of findings"
    )


class Relation(str, Enum):
    """How an antithesis point relates to a thesis point in the tension matrix."""

    contradicts = "contradicts"
    tension = "tension"
    qualifies = "qualifies"
    independent = "independent"
    reinforces = "reinforces"


class Point(BaseModel):
    """One discrete bullet (a single claim) in the thesis or antithesis."""

    id: str = Field(description="Stable id, e.g. 'T1' (thesis) or 'A1' (antithesis)")
    text: str = Field(description="One concise, concrete claim")


class TensionCell(BaseModel):
    """One cell of the bipartite confrontation matrix (thesis_i × antithesis_j)."""

    thesis_id: str = Field(description="id of the thesis point, e.g. 'T1'")
    antithesis_id: str = Field(description="id of the antithesis point, e.g. 'A2'")
    relation: Relation = Field(description="How the two claims interact")
    severity: float = Field(description="Tension strength, 0.0 (none) to 1.0 (decisive)")
    note: str = Field(description="One line: what the interaction is")


class SynthPoint(BaseModel):
    """One synthesis bullet, tagged with the tensions it dissolves/elevates."""

    text: str = Field(description="A synthesis claim that resolves or transcends tension")
    resolves: list[str] = Field(
        default_factory=list, description="ids it resolves, e.g. ['T1','A2']"
    )


class DialecticResult(BaseModel):
    """Full structured output of the Opus-generated Hegelian dialectic.

    Primary structure is the bullet lists + confrontation matrix; the prose
    fields are kept for back-compat with older stored exemplars/memory.
    """

    question: str = Field(description="The dialectic question analysed")

    # ── Structured bullets + confrontation matrix (primary) ──
    thesis_points: list[Point] = Field(default_factory=list, description="Thesis as bullets")
    antithesis_points: list[Point] = Field(default_factory=list, description="Antithesis as bullets")
    tensions: list[TensionCell] = Field(default_factory=list, description="The confrontation matrix")
    synthesis_points: list[SynthPoint] = Field(default_factory=list, description="Synthesis as bullets")

    # ── Thesis ──────────────────────────────────────────────
    thesis: str = Field(description="The committed position formulated")
    thesis_reasoning: str = Field(default="", description="Logic and evidence behind the thesis")
    key_assumptions: str = Field(default="", description="Assumptions the thesis depends on")

    # ── Antithesis ──────────────────────────────────────────
    antithesis: str = Field(description="The opposing position that emerges")
    antithesis_findings: str = Field(default="", description="Web/ReAct counter-evidence found")
    targeted_assumption: str = Field(default="", description="The specific assumption challenged")
    contradiction: str = Field(description="The exposed internal contradiction")

    # ── Aufhebung / Synthesis ───────────────────────────────
    shared_framing: str = Field(default="", description="Hidden assumption both sides share")
    synthesis: str = Field(description="The aufhebung — higher unity position")
    preserved_from_thesis: str = Field(default="", description="Insight from the thesis that survives")
    preserved_from_antithesis: str = Field(default="", description="Insight from the antithesis that survives")
    transcended: str = Field(default="", description="The assumption revealed as inadequate")

    # ── Decision gate (deal-killers are first-class, not reconciled away) ──
    binding_constraint: str = Field(
        default="",
        description="The single most decisive factor / potential deal-killer that gates the "
        "outcome (e.g. a regulatory tier, export-control classification, hard legal or financial "
        "limit). A binding constraint can VETO the thesis. '' only if there genuinely is none.",
    )
    verdict: str = Field(
        default="",
        description="Decision-grade verdict: go / no-go / conditional — and on exactly what "
        "condition. Must honour the binding_constraint, not smooth it over.",
    )
    answer: str = Field(description="Concrete, decision-relevant final answer — specific mechanisms, "
                        "actors, and numbers; NOT abstract 'higher unity' prose")


# ── Hyperscale data-center deal-screen (domain-specialized mode) ──────────
class GateStatus(str, Enum):
    """Per-gate screening outcome."""

    pass_ = "pass"
    fail = "fail"
    unknown = "unknown"  # cannot verify → needs diligence


class Conclusion(str, Enum):
    """The judge's constrained final verdict."""

    bankable = "bankable now"
    strategic = "strategic but not bankable yet"
    not_viable = "not viable"


DEAL_SCREEN_GATES: list[str] = [
    "AI chip export clearance",
    "Anchor tenant / sovereign or quasi-sovereign demand",
    "PPA bankability and FX risk",
    "Firm 24/7 power availability",
    "Grid interconnection readiness (400 kV or equivalent redundancy)",
    "Fiber, subsea cable, and latency readiness",
    "Regulatory predictability and SEZ legal protections",
    "Financing alignment (Gulf SWF incentive to support or block)",
    "Execution readiness (land, permits, power, fiber, cooling, security, operator)",
]


class GateAssessment(BaseModel):
    """One of the nine screening gates."""

    gate: str = Field(description="Gate name (one of the nine, verbatim)")
    status: GateStatus = Field(description="pass / fail / unknown (needs diligence)")
    is_veto: bool = Field(description="True if a binary go/no-go gate (e.g. chip clearance), not gradable")
    severity: float = Field(description="How decisive / how close to failing, 0.0–1.0")
    finding: str = Field(description="Concise, grounded finding for this gate")


class DealScreen(BaseModel):
    """Investment-grade hyperscale data-center screening result."""

    question: str = Field(description="The screening question")
    gates: list[GateAssessment] = Field(default_factory=list, description="The nine gate assessments")
    binding_constraint: str = Field(default="", description="The single decisive gate / deal-killer")
    show_stoppers: list[str] = Field(default_factory=list, description="True show-stoppers")
    secondary_risks: list[str] = Field(default_factory=list, description="Secondary (non-fatal) risks")
    downgraded: list[str] = Field(default_factory=list, description="Objections removed or downgraded to narrative")
    required_fixes: list[str] = Field(default_factory=list, description="Fixes needed before approaching hyperscalers")
    conclusion: Conclusion = Field(description="bankable now / strategic but not bankable yet / not viable")


class GeneralConclusion(str, Enum):
    """Generalized investment verdict (any project type)."""

    go = "go"
    conditional = "conditional — fix gates first"
    no_go = "no-go"


class GeneralScreen(BaseModel):
    """Generalized investment/strategic deal-screen — gates derived per project."""

    question: str = Field(description="The screening question")
    project_type: str = Field(default="", description="The kind of project/decision identified")
    gates: list[GateAssessment] = Field(default_factory=list,
                                        description="The 3–9 decision gates derived for THIS project")
    binding_constraint: str = Field(default="", description="The single decisive gate / deal-killer")
    show_stoppers: list[str] = Field(default_factory=list, description="True show-stoppers")
    secondary_risks: list[str] = Field(default_factory=list, description="Secondary (non-fatal) risks")
    downgraded: list[str] = Field(default_factory=list, description="Objections removed or downgraded")
    required_fixes: list[str] = Field(default_factory=list, description="Fixes needed before proceeding")
    conclusion: GeneralConclusion = Field(description="go / conditional — fix gates first / no-go")


class ToolCall(BaseModel):
    """A single skill invocation made by Opus during the loop."""

    name: str = Field(description="Tool/skill name Opus called")
    arguments: dict = Field(description="Arguments Opus passed")
    result_preview: str = Field(description="Truncated tool output text")


# CandidateScore and EnsembleReport are now defined in judge.py (split)
# Imported and re-exported above.


class StudioResponse(BaseModel):
    """The full result surfaced to the UI."""

    query: str = Field(description="Original user query")
    final_answer: str = Field(description="Opus's integrated final answer")
    reasoning: str = Field(
        default="", description="Summarized adaptive-thinking trace (the ReAct reasoning)"
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list, description="Ordered trace of skill calls"
    )
    dialectic: Optional[DialecticResult] = Field(
        default=None, description="Captured dialectic result, if the skill ran"
    )
    search: Optional[WebSearchResult] = Field(
        default=None, description="Captured web search result, if the skill ran"
    )
    ensemble: Optional[EnsembleReport] = Field(
        default=None, description="Judge report, if ensemble (deep) mode ran"
    )
    deal_screen: Optional["DealScreen"] = Field(
        default=None, description="Hyperscale DC screen, if deal-screen mode ran"
    )
    general_screen: Optional["GeneralScreen"] = Field(
        default=None, description="Generalized investment screen, if that mode ran"
    )


# ──────────────────────────────────────────────────────────────────────────
# Demo stubs — zero external calls
# ──────────────────────────────────────────────────────────────────────────
def _demo_web_search(query: str) -> WebSearchResult:
    """Return canned, plausible search findings (no network)."""
    return WebSearchResult(
        query=query,
        summary=(
            f"[DEMO] Current sources broadly frame '{query}' as a trade-off "
            "between competing goods, with recent 2026 commentary stressing "
            "context-dependent policy over absolutes."
        ),
        findings=[
            SearchFinding(
                title="State of the Debate (2026)",
                url="https://example.org/debate-2026",
                snippet="Analysts converge on a both/and framing rather than either/or...",
                score=0.91,
            ),
            SearchFinding(
                title="Counter-evidence Review",
                url="https://example.org/counter-evidence",
                snippet="Empirical studies show the popular position fails in edge cases...",
                score=0.84,
            ),
        ],
    )


def _demo_dialectic(question: str) -> DialecticResult:
    """Return a canned, fully-detailed thesis→antithesis→synthesis (no API call)."""
    return DialecticResult(
        question=question,
        thesis=f"[DEMO] On '{question}', the mainstream approach, applied "
        "diligently, is sufficient.",
        thesis_reasoning="[DEMO] Established practice has a track record; the "
        "burden of proof lies on departing from what already works.",
        key_assumptions="[DEMO] 1) Good-faith actors. 2) Stable conditions. "
        "3) Support structures are present when needed.",
        antithesis="[DEMO] The mainstream approach fails without systemic support, "
        "so individual effort alone is inadequate.",
        antithesis_findings="[DEMO] Recent cases show high failure rates precisely "
        "where the assumed support was absent.",
        targeted_assumption="[DEMO] Assumption (3): that support structures are "
        "reliably present.",
        contradiction="[DEMO] The thesis presupposes the very support the evidence "
        "shows is often missing — it undermines itself.",
        shared_framing="[DEMO] Both sides treat 'individual effort' and 'systemic "
        "support' as an either/or.",
        synthesis="[DEMO] Aufhebung: combine individual action WITH systemic "
        "safeguards, dissolving the either/or.",
        preserved_from_thesis="[DEMO] The value of individual agency and diligence.",
        preserved_from_antithesis="[DEMO] The realism that structure determines "
        "outcomes.",
        transcended="[DEMO] The assumption that the two are mutually exclusive.",
        binding_constraint="[DEMO] The decisive gate here is whether the required "
        "support structure legally exists — if it does not, the thesis cannot proceed.",
        verdict="[DEMO] CONDITIONAL — proceed only if the structural safety net is "
        "secured first; otherwise NO-GO.",
        answer="[DEMO] Secure the structural precondition, then layer individual "
        "action on top; do not launch on individual effort alone.",
        # Structured bullets + a small confrontation matrix (for the heatmap UI).
        thesis_points=[
            Point(id="T1", text="[DEMO] Established practice has a proven track record."),
            Point(id="T2", text="[DEMO] Individual diligence is sufficient to succeed."),
            Point(id="T3", text="[DEMO] Departing from the norm carries the burden of proof."),
        ],
        antithesis_points=[
            Point(id="A1", text="[DEMO] Outcomes fail where assumed support is absent."),
            Point(id="A2", text="[DEMO] Structure, not effort, determines results."),
            Point(id="A3", text="[DEMO] The 'norm' already encodes a hidden precondition."),
        ],
        tensions=[
            TensionCell(thesis_id="T2", antithesis_id="A2", relation=Relation.contradicts,
                        severity=0.9, note="[DEMO] Effort-sufficiency vs structure-determinism collide."),
            TensionCell(thesis_id="T1", antithesis_id="A3", relation=Relation.qualifies,
                        severity=0.6, note="[DEMO] The track record holds only with the precondition."),
            TensionCell(thesis_id="T3", antithesis_id="A1", relation=Relation.tension,
                        severity=0.5, note="[DEMO] Burden of proof shifts once support is shown absent."),
            TensionCell(thesis_id="T1", antithesis_id="A2", relation=Relation.independent,
                        severity=0.1, note="[DEMO] Largely orthogonal claims."),
        ],
        synthesis_points=[
            SynthPoint(text="[DEMO] Treat structure as a precondition, then reward individual effort.",
                       resolves=["T2", "A2"]),
            SynthPoint(text="[DEMO] Make the hidden precondition explicit before applying the norm.",
                       resolves=["T1", "A3"]),
        ],
    )


# ──────────────────────────────────────────────────────────────────────────
# Tool: web_search  (the `websearch` skill)
# ──────────────────────────────────────────────────────────────────────────
def web_search(query: str, config: StudioConfig,
               include_domains: Optional[list[str]] = None) -> WebSearchResult:
    """Search the web for current, citable evidence on a topic.

    Wraps the course `websearch` skill (Tavily). Use this to ground a dialectic
    in what is true *now* rather than at training cutoff. Runs multi-hop when
    config.multi_hop is set, pins trusted domains, and falls back to the open web
    if a pinned search returns too few results.

    Args:
        query: Concise keyword query (a few words beats a full sentence).
        config: Active studio configuration (depth, result count, demo flag).
        include_domains: Domains to pin for THIS query (Opus's per-call choice);
            falls back to config.trusted_domains, then to the open web.

    Returns:
        A WebSearchResult with an answer summary and ranked findings.
    """
    if config.demo_mode:
        return _demo_web_search(query)

    if str(WEBSEARCH_DIR) not in sys.path:
        sys.path.insert(0, str(WEBSEARCH_DIR))
    import websearch as ws  # type: ignore

    domains = include_domains or (config.trusted_domains or None)

    def _run(dom: Optional[list[str]]) -> tuple[str, list[dict]]:
        """One search (single- or multi-hop) with an optional domain pin."""
        if config.multi_hop:
            data = ws.run_multi_hop(
                query=query, hops=config.search_hops, depth=config.search_depth,
                max_results=max(3, config.max_search_results - 2),
                include_domains=dom, quiet=True,
            )
            summary = " ".join(
                h.get("summary", "") for h in data.get("hops", []) if h.get("summary")
            )[:1000]
            return summary, data.get("all_results", [])
        data = ws.run_search(
            query=query, depth=config.search_depth,
            max_results=config.max_search_results, include_domains=dom, quiet=True,
        )
        return data.get("summary", ""), data.get("results", [])

    summary, results = _run(domains)
    # Pinned search came back thin → the domains were too narrow; retry open-web.
    if domains and len(results) < config.min_results_before_fallback:
        summary, results = _run(None)

    return WebSearchResult(
        query=query,
        summary=summary,
        findings=[
            SearchFinding(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("content", "")[:400],
                score=float(r.get("score", 0.0)),
            )
            for r in results
        ],
    )


# ──────────────────────────────────────────────────────────────────────────
# emit_dialectic — Opus produces the structured dialectic itself (no GPT-4o-mini)
# ──────────────────────────────────────────────────────────────────────────
def _emit_dialectic_tool() -> dict:
    """Strict structured-output tool: Opus fills the bullets + confrontation matrix.

    Hand-built to satisfy Anthropic strict tool use: every object sets
    additionalProperties=false and lists all properties in `required`, with only
    strict-supported keywords (no min/max/length). Strict mode grammar-constrains
    the output so it always parses — no malformed-emit retries.
    """
    def obj(props: dict) -> dict:
        return {"type": "object", "additionalProperties": False,
                "properties": props, "required": list(props.keys())}

    point = obj({
        "id": {"type": "string", "description": "Stable id: 'T1','T2'… for thesis, 'A1','A2'… for antithesis"},
        "text": {"type": "string", "description": "One concise, concrete claim (a single bullet)"},
    })
    tension = obj({
        "thesis_id": {"type": "string", "description": "id of the thesis point, e.g. 'T1'"},
        "antithesis_id": {"type": "string", "description": "id of the antithesis point, e.g. 'A2'"},
        "relation": {"type": "string",
                     "enum": ["contradicts", "tension", "qualifies", "independent", "reinforces"],
                     "description": "How the antithesis point relates to the thesis point"},
        "severity": {"type": "number", "description": "Tension strength 0.0 (none) – 1.0 (decisive)"},
        "note": {"type": "string", "description": "One line: what the interaction is"},
    })
    synth = obj({
        "text": {"type": "string", "description": "A synthesis bullet stating a CONCRETE move: "
                 "name the actor + the mechanism + a number/date/named policy where one exists "
                 "(e.g. 'BIS grants a VEU license capping G42 at 50k H200s by Q3 2026'). Banned: "
                 "'higher unity', 'transcend', 'aufhebung', 'dialectic', and metaphor."},
        "resolves": {"type": "array", "items": {"type": "string"},
                     "description": "ids it resolves, e.g. ['T1','A2']"},
    })
    props = {
        "thesis": {"type": "string", "description": "One-sentence committed thesis position"},
        "thesis_points": {"type": "array", "items": point,
                          "description": "3–6 discrete thesis claims as bullets, with ids T1,T2,…"},
        "antithesis": {"type": "string", "description": "One-sentence strongest opposing position"},
        "antithesis_points": {"type": "array", "items": point,
                              "description": "3–6 discrete antithesis claims as bullets, with ids A1,A2,…"},
        "contradiction": {"type": "string", "description": "The core internal contradiction"},
        "tensions": {"type": "array", "items": tension,
                     "description": "The confrontation matrix: one entry per MEANINGFUL thesis×antithesis "
                     "pair (skip clearly independent pairs). Set severity high for deal-killers."},
        "binding_constraint": {"type": "string",
            "description": "The single most decisive factor / deal-killer that gates the outcome (e.g. a "
            "regulatory tier, export-control classification, hard legal/financial limit). It can VETO the "
            "thesis. '' only if there genuinely is none."},
        "verdict": {"type": "string",
            "description": "Decision-grade verdict: go / no-go / conditional — and on exactly what condition. "
            "Must honour the binding_constraint, not smooth it over."},
        "synthesis": {"type": "string", "description": "One short plain-language paragraph stating the "
                      "resolution in operational terms — what to actually do and why. No abstract register."},
        "synthesis_points": {"type": "array", "items": synth,
                             "description": "3–6 synthesis bullets, each resolving specific tensions by id. "
                             "Every bullet must name a concrete actor, number, date, mechanism, or policy."},
        "answer": {"type": "string",
                   "description": "Concrete, decision-relevant final answer — specific mechanisms, actors, "
                   "numbers; NOT abstract 'higher unity' prose"},
        # ── Inline structural-memory writes (the bench's `*_add` pattern) ──
        # Opus saves at most one short reusable fact per section; '' = nothing new.
        "memory_binding_constraints": {"type": "string",
            "description": "MEMORY: one short reusable note about the deal-killer / veto PATTERN for this "
            "KIND of question, worth recalling next time. '' if nothing new."},
        "memory_verified_facts": {"type": "string",
            "description": "MEMORY: one current fact you GROUNDED via web_search (a tier, number, date, "
            "classification) worth reusing. '' if nothing new."},
        "memory_transcendence_moves": {"type": "string",
            "description": "MEMORY: one reusable aufhebung / synthesis move that resolved the core tension. "
            "'' if nothing new."},
        "memory_drift_log": {"type": "string",
            "description": "MEMORY: note that a previously-believed fact is now STALE / superseded (this "
            "re-flags stored facts for re-verification). '' if nothing changed."},
    }
    return {
        "name": "emit_dialectic",
        "strict": True,
        "description": (
            "Emit the complete structured Hegelian dialectic. Call exactly once when ready. "
            "Decompose the thesis and antithesis into discrete bullets, build the confrontation "
            "matrix between them, then derive synthesis bullets from the highest-severity tensions. "
            "Be concrete — real mechanisms, actors, numbers — not abstract prose."
        ),
        "input_schema": obj(props),
    }


# SYSTEM_PROMPT now imported from prompts.py


# ──────────────────────────────────────────────────────────────────────────
# Hyperscale data-center deal-screen — domain-specialized mode
# ──────────────────────────────────────────────────────────────────────────
def _emit_dealscreen_tool() -> dict:
    """Strict tool for the investment-grade 9-gate hyperscale DC deal-screen."""
    def obj(props: dict) -> dict:
        return {"type": "object", "additionalProperties": False,
                "properties": props, "required": list(props.keys())}

    gate = obj({
        "gate": {"type": "string", "description": "Gate name (one of the nine, verbatim)"},
        "status": {"type": "string", "enum": ["pass", "fail", "unknown"],
                   "description": "pass / fail / unknown (cannot verify → needs diligence)"},
        "is_veto": {"type": "boolean",
                    "description": "true if a binary go/no-go gate (e.g. chip clearance), not gradable"},
        "severity": {"type": "number", "description": "How decisive / how close to failing, 0.0–1.0"},
        "finding": {"type": "string", "description": "Concise, grounded finding for this gate"},
    })
    strs = lambda d: {"type": "array", "items": {"type": "string"}, "description": d}
    props = {
        "gates": {"type": "array", "items": gate,
                  "description": "Exactly the nine gates, in order, each assessed"},
        "binding_constraint": {"type": "string", "description": "The single decisive gate / deal-killer"},
        "show_stoppers": strs("True show-stoppers only (fatal, gate-failing)"),
        "secondary_risks": strs("Secondary, non-fatal risks"),
        "downgraded": strs("Objections you removed or downgraded to narrative/diligence (e.g. Huawei/ZTE)"),
        "required_fixes": strs("Concrete fixes required before approaching hyperscalers"),
        "conclusion": {"type": "string",
                       "enum": ["bankable now", "strategic but not bankable yet", "not viable"],
                       "description": "The final verdict — exactly one of these"},
    }
    return {
        "name": "emit_dealscreen", "strict": True,
        "description": ("Emit the complete 9-gate hyperscale data-center deal-screen. Call exactly "
                        "once when ready. Assess every gate (pass/fail/unknown), mark vetoes, and "
                        "conclude with the constrained verdict."),
        "input_schema": obj(props),
    }


# DEALSCREEN_SYSTEM now imported from prompts.py


def _demo_dealscreen(question: str) -> DealScreen:
    """Canned 9-gate screen for demo mode (no API calls)."""
    g = lambda name, status, veto, sev, find: GateAssessment(
        gate=name, status=GateStatus(status), is_veto=veto, severity=sev, finding=f"[DEMO] {find}")
    gates = [
        g(DEAL_SCREEN_GATES[0], "fail", True, 0.95, "Export-control tier blocks frontier GPUs absent a bilateral chip MOU."),
        g(DEAL_SCREEN_GATES[1], "unknown", False, 0.6, "No disclosed anchor tenant / sovereign offtake yet."),
        g(DEAL_SCREEN_GATES[2], "unknown", False, 0.5, "PPA bankability unproven; FX risk on local-currency tariffs."),
        g(DEAL_SCREEN_GATES[3], "unknown", False, 0.5, "Firm 24/7 power not demonstrated; renewables not yet firmed."),
        g(DEAL_SCREEN_GATES[4], "unknown", False, 0.4, "400 kV interconnect redundancy study not on record."),
        g(DEAL_SCREEN_GATES[5], "pass", False, 0.2, "Mediterranean cable landings give plausible latency to EU."),
        g(DEAL_SCREEN_GATES[6], "unknown", False, 0.3, "SEZ legal protections exist on paper; enforcement untested."),
        g(DEAL_SCREEN_GATES[7], "unknown", False, 0.4, "Gulf SWF incentive ambiguous — may prefer UAE/KSA sites."),
        g(DEAL_SCREEN_GATES[8], "fail", False, 0.6, "Greenfield: land/permits/power/fiber/cooling not yet assembled."),
    ]
    return DealScreen(
        question=question, gates=gates,
        binding_constraint="[DEMO] AI chip export clearance — a binary veto until a bilateral framework exists.",
        show_stoppers=["[DEMO] Chip-export tier veto", "[DEMO] No firmed 24/7 power or anchor tenant"],
        secondary_risks=["[DEMO] FX/PPA bankability", "[DEMO] SEZ enforcement uncertainty"],
        downgraded=["[DEMO] Huawei/ZTE North-Africa presence → narrative/diligence, not a Gargoub-stack blocker"],
        required_fixes=["[DEMO] Secure US-Egypt chip MOU / VEU pathway", "[DEMO] Sign anchor tenant LOI",
                        "[DEMO] Firm a bankable PPA", "[DEMO] Commission 400 kV interconnect study"],
        conclusion=Conclusion.strategic,
    )


# ──────────────────────────────────────────────────────────────────────────
# Generalized investment screen — gates derived per project (any domain)
# ──────────────────────────────────────────────────────────────────────────
def _emit_generalscreen_tool() -> dict:
    """Strict tool for the generalized investment screen (model derives the gates)."""
    def obj(props: dict) -> dict:
        return {"type": "object", "additionalProperties": False,
                "properties": props, "required": list(props.keys())}

    gate = obj({
        "gate": {"type": "string", "description": "A decision gate YOU identified as relevant to this project"},
        "status": {"type": "string", "enum": ["pass", "fail", "unknown"],
                   "description": "pass / fail / unknown (cannot verify → needs diligence)"},
        "is_veto": {"type": "boolean", "description": "true if a binary go/no-go gate, not gradable"},
        "severity": {"type": "number", "description": "How decisive / how close to failing, 0.0–1.0"},
        "finding": {"type": "string", "description": "Concise, grounded finding for this gate"},
    })
    strs = lambda d: {"type": "array", "items": {"type": "string"}, "description": d}
    props = {
        "project_type": {"type": "string",
                         "description": "What kind of project/decision this is (you classify it)"},
        "gates": {"type": "array", "items": gate,
                  "description": "The 3–9 decision gates that actually govern THIS project, derived by you"},
        "binding_constraint": {"type": "string", "description": "The single decisive gate / deal-killer"},
        "show_stoppers": strs("True show-stoppers only (fatal, gate-failing)"),
        "secondary_risks": strs("Secondary, non-fatal risks"),
        "downgraded": strs("Objections you removed or downgraded to narrative/diligence"),
        "required_fixes": strs("Concrete fixes required before proceeding"),
        "conclusion": {"type": "string", "enum": ["go", "conditional — fix gates first", "no-go"],
                       "description": "The final verdict — exactly one of these"},
    }
    return {
        "name": "emit_generalscreen", "strict": True,
        "description": ("Emit the generalized investment/strategic screen. Call exactly once when "
                        "ready. Classify the project, derive its real decision gates, assess each "
                        "(pass/fail/unknown), mark vetoes, and conclude with the verdict."),
        "input_schema": obj(props),
    }


# GENERAL_SYSTEM now imported from prompts.py


def _demo_generalscreen(question: str) -> GeneralScreen:
    """Canned generalized screen for demo mode (no API calls)."""
    g = lambda name, status, veto, sev, find: GateAssessment(
        gate=name, status=GateStatus(status), is_veto=veto, severity=sev, finding=f"[DEMO] {find}")
    gates = [
        g("Regulatory / legal clearance", "unknown", True, 0.8, "Key approval or licence not yet confirmed."),
        g("Demand / offtake / anchor customer", "fail", False, 0.7, "No committed offtake or anchor demand."),
        g("Financing & capital structure", "unknown", False, 0.5, "Bankability and return profile unproven."),
        g("Key inputs / resources", "pass", False, 0.3, "Core inputs plausibly available."),
        g("Execution & operational readiness", "fail", False, 0.6, "Team, permits, and schedule not assembled."),
    ]
    return GeneralScreen(
        question=question, project_type="[DEMO] generic capital project", gates=gates,
        binding_constraint="[DEMO] Regulatory/legal clearance — a binary veto until secured.",
        show_stoppers=["[DEMO] Missing regulatory clearance", "[DEMO] No committed demand"],
        secondary_risks=["[DEMO] Financing bankability", "[DEMO] Schedule slippage"],
        downgraded=["[DEMO] Competitor-narrative objection → diligence item, not a blocker"],
        required_fixes=["[DEMO] Secure the binding approval", "[DEMO] Sign an anchor offtake",
                        "[DEMO] Firm up the capital stack"],
        conclusion=GeneralConclusion.conditional,
    )


def _anthropic_tools(config: StudioConfig) -> list[dict]:
    """Build the Anthropic tool schemas, honouring enabled skills.

    The last tool carries cache_control so the (stable) tool block is cached.
    """
    tools: list[dict] = []
    if config.general_screen:
        tools.append(_emit_generalscreen_tool())
    elif config.deal_screen:
        tools.append(_emit_dealscreen_tool())
    elif config.use_dialectic:
        tools.append(_emit_dialectic_tool())
    if config.use_web_search:
        tools.append(
            {
                "name": "web_search",
                "description": web_search.__doc__ or "Search the web via Tavily.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise keyword query.",
                        },
                        "include_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional: pin results to these authoritative domains "
                            "(e.g. ['iea.org','europa.eu']) when you need a primary/official source. "
                            "Omit for an open-web search.",
                        },
                    },
                    "required": ["query"],
                },
            }
        )
    if tools and config.cache:
        # cache the (stable) tool schemas — prompt caching breakpoint #1
        tools[-1]["cache_control"] = {"type": "ephemeral"}
    return tools


def _dispatch(name: str, args: dict, config: StudioConfig) -> tuple[str, object]:
    """Route a non-terminal tool call by name (match/case routing).

    emit_dialectic is terminal and handled inline in the loop, not here.
    """
    match name:
        case "web_search":
            result = web_search(args.get("query", ""), config,
                                include_domains=args.get("include_domains"))
            return result.model_dump_json(indent=2), result
        case _:
            return json.dumps({"error": f"unknown tool: {name}"}), None


# History / persistence helpers stay here (used by agent_loop via import)
HISTORY_PATH = THIS_DIR / "reports" / "conversation.jsonl"


# ──────────────────────────────────────────────────────────────────────────
# Small pure helpers re-exported for agent_loop (kept here to avoid circularity)
# ──────────────────────────────────────────────────────────────────────────
_STRAY_UNICODE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _deescape_text(text: str) -> str:
    if "\\" not in text:
        return text
    text = _STRAY_UNICODE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
    return text.replace("\\n", "\n").replace("\\t", "\t")


def _persist_dialectic_memory(mem: StructuralMemory, question: str,
                              dia: "DialecticResult", writes: dict[str, str]) -> None:
    if writes.get("drift_log"):
        mem.remember(question=question, section="drift_log", pattern=writes["drift_log"])
        mem.mark_drift()
    bc = writes.get("binding_constraints") or dia.binding_constraint
    if bc.strip():
        mem.remember(question=question, section="binding_constraints", pattern=bc)
    if writes.get("verified_facts"):
        mem.remember(question=question, section="verified_facts", pattern=writes["verified_facts"])
    move = writes.get("transcendence_moves") or dia.answer or dia.synthesis
    if move.strip():
        mem.remember(question=question, section="transcendence_moves", pattern=move)


def _normalize_emitted(obj):
    if isinstance(obj, str):
        return _deescape_text(obj)
    if isinstance(obj, list):
        return [_normalize_emitted(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize_emitted(v) for k, v in obj.items()}
    return obj


def _user_turn(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _apply_cache_breakpoints(messages: list[dict]) -> None:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    block.pop("cache_control", None)
    for m in reversed(messages):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        for block in m["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                block["cache_control"] = {"type": "ephemeral"}
                return


def _compose_system(config: StudioConfig, question: str, extra_system: str = "") -> list[dict]:
    """Thin re-export so that code importing it directly still works."""
    from agent_loop import _compose_system as _real
    return _real(config, question, extra_system)


def _load_env() -> None:
    """Load Last Mile/.env so live skills see the keys."""
    try:
        from dotenv import load_dotenv
        load_dotenv(THIS_DIR / ".env")
    except ImportError:
        pass


def append_history(role: str, text: str, config: StudioConfig) -> None:
    if not config.save_history:
        return
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "role": role,
        "text": text,
    }
    with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_response(response: "StudioResponse", config: StudioConfig) -> None:
    if not config.save_history:
        return
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "role": "assistant",
        "text": response.final_answer,
        "response": response.model_dump(mode="json"),
    }
    with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _user_turn(text: str) -> dict:
    """Build a plain user message (no cache breakpoint — see _apply_cache_breakpoints)."""
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _apply_cache_breakpoints(messages: list[dict]) -> None:
    """Keep the conversation under Anthropic's 4-breakpoint cap (in place).

    Anthropic allows at most 4 `cache_control` markers per request. With one on
    the system block and one on the tool schemas, stamping every user turn
    overflows the cap on the 2nd follow-up (5 markers) and the request 400s —
    which is why the studio used to die after two turns.

    Fix: strip stale markers from history, then mark only the newest user turn
    that carries text. That caches the entire prior prefix (system + tools + all
    earlier turns) while holding the total at 3 — constant, no matter how long
    the conversation runs.
    """
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    block.pop("cache_control", None)
    for m in reversed(messages):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        for block in m["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                block["cache_control"] = {"type": "ephemeral"}
                return


def _compose_system(config: StudioConfig, question: str, extra_system: str = "") -> list[dict]:
    """Build the system blocks: base prompt + optional lens + exemplars + memory.

    `extra_system` carries an ensemble lens (e.g. "stress-test regulatory gates")
    so each candidate explores a different angle. The whole block is the cache
    breakpoint, so exemplars/memory are cached alongside the instructions.
    """
    if config.general_screen:
        base = GENERAL_SYSTEM
    elif config.deal_screen:
        base = DEALSCREEN_SYSTEM
    else:
        base = SYSTEM_PROMPT
    extras: list[str] = []
    if extra_system:
        extras.append(extra_system)
    # Few-shot exemplar(s) — dialectic-format only, so skip in either screen mode.
    if config.use_exemplars and not config.deal_screen and not config.general_screen:
        ex = get_exemplars().format_for_prompt(question, k=config.exemplar_k)
        if ex:
            extras.append(ex)
    # Then this topic's recalled structural memory (past insights).
    if config.use_memory:
        recalled = get_memory(config.memory_namespace).recall(question)
        if recalled:
            extras.append(recalled)
    text = base if not extras else base + "\n\n" + "\n\n".join(extras)
    block: dict = {"type": "text", "text": text}
    if config.cache:
        block["cache_control"] = {"type": "ephemeral"}  # cache system + exemplars + memory
    return [block]


# ──────────────────────────────────────────────────────────────────────────
# Demo chat — simulates the loop with zero external calls (multi-turn aware)
# ──────────────────────────────────────────────────────────────────────────
# Execution moved to agent_loop.py (see below)
# _demo_chat is now implemented in agent_loop


# ──────────────────────────────────────────────────────────────────────────
# Live chat — real Opus tool-use loop, multi-turn, with prompt caching
# ──────────────────────────────────────────────────────────────────────────
# Model capability helpers moved to agent_loop.py


# _live_chat implementation lives in agent_loop.py


# _load_env is provided earlier in this file (thin wrapper)


# ──────────────────────────────────────────────────────────────────────────
# Ensemble judge — SPLIT into judge.py (Phase 2+)
# Uses GPT-5.4 (OpenAI) by default instead of Gemini 3.1 Pro for cross-model judging.
# ──────────────────────────────────────────────────────────────────────────

# (Judge symbols already imported at top of file for early binding + re-export)



# run_ensemble / orchestrate_chat / orchestrate implementations live in agent_loop.py
# Lazy import so that agent_loop can import back from us without cycle at module init time.

def _lazy_load_public_api():
    from agent_loop import orchestrate_chat as _oc, orchestrate as _o, run_ensemble as _re
    return _oc, _o, _re

orchestrate_chat, orchestrate, run_ensemble = _lazy_load_public_api()


def promote_to_exemplar(result: "StudioResponse") -> Optional[Path]:
    """Promote a successful dialectic result to the global ExemplarBank.
    Returns path or None.
    """
    if not result.dialectic:
        return None
    from orchestrator import get_exemplars
    ex = get_exemplars()
    # store the full structured result as dict
    data = result.dialectic.model_dump(mode="json") if hasattr(result.dialectic, "model_dump") else result.dialectic
    return ex.add(result.query, data)


# Re-export the agent class for convenience
def _get_agent_class():
    from agent_loop import DialecticAgent
    return DialecticAgent

DialecticAgent = _get_agent_class()



if __name__ == "__main__":
    cfg = StudioConfig()
    print("orchestrator (Phase 2) — demo via extracted agent_loop")
    resp = orchestrate("Phase-2 verification: social media liability?", cfg)
    print("SUCCESS. dialectic?", bool(resp.dialectic))
    print("preview:", (resp.final_answer or "")[:100])
