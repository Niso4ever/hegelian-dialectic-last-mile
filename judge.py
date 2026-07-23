"""
judge.py
========
Split-out ensemble judge logic (Phase 2 continuation).

Responsibilities:
- Score K candidate dialectics produced under different analytic lenses.
- Pick a winner using a *different* model than the generator (cross-model to reduce bias).
- Default: GPT-5.4 via OpenAI (replaces previous Gemini 3.1 Pro default).
- Fallback: Anthropic (Opus/Claude).
- Strict tool schema for structured scoring.
- DEMO_MODE canned judge.

Public API (re-exported by orchestrator):
    ENSEMBLE_LENSES
    CandidateScore
    EnsembleReport
    judge_dialectics
"""

from __future__ import annotations

import json
import os
from typing import Optional

from pydantic import BaseModel, Field

# These will be imported lazily inside functions to avoid import cycles
# with orchestrator.py (which imports from us).

# ──────────────────────────────────────────────────────────────────────────
# Data models (public — used in StudioResponse and reports)
# ──────────────────────────────────────────────────────────────────────────

class CandidateScore(BaseModel):
    """The judge's scorecard for one ensemble candidate (each dim 0–5)."""

    lens: str = Field(description="The analytic lens this candidate used")
    verdict_preview: str = Field(default="", description="Short preview of the candidate's verdict")
    binding_constraint_capture: int = Field(description="Did it find the true deal-killer? 0–5")
    verdict_decisiveness: int = Field(description="Clear go/no-go/conditional? 0–5")
    groundedness: int = Field(description="Concrete, current, real actors/numbers? 0–5")
    coverage: int = Field(description="Distinct, non-trivial thesis/antithesis points? 0–5")
    total: int = Field(default=0, description="Sum of the four dimensions")


class EnsembleReport(BaseModel):
    """Result of judging K candidate dialectics and picking the best."""

    k: int = Field(description="Number of candidates generated")
    winner_idx: int = Field(description="Index of the winning candidate")
    rationale: str = Field(description="Why the judge picked the winner")
    scores: list[CandidateScore] = Field(default_factory=list, description="Per-candidate scorecards")


# Internal structured output for model (used with tool calling)
class _JudgeScore(BaseModel):
    candidate_index: int = Field(description="0-based candidate index")
    binding_constraint_capture: int = Field(description="Found the true deal-killer? 0–5")
    verdict_decisiveness: int = Field(description="Clear go/no-go/conditional? 0–5")
    groundedness: int = Field(description="Concrete, current, real actors/numbers? 0–5")
    coverage: int = Field(description="Distinct, non-trivial points? 0–5")


class _JudgeOutput(BaseModel):
    scores: list[_JudgeScore] = Field(description="One scorecard per candidate, in order")
    winner_index: int = Field(description="0-based index of the best candidate")
    rationale: str = Field(description="Why the winner beats the others (2–3 sentences)")


# ──────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────

ENSEMBLE_LENSES: list[str] = [
    "LENS FOR THIS PASS: stress-test REGULATORY, legal, export-control, and compliance "
    "gates hardest — assume the binding constraint is a rule or classification.",
    "LENS FOR THIS PASS: stress-test ECONOMIC, financial, and market-viability gates "
    "hardest — assume the binding constraint is money, scale, or demand.",
    "LENS FOR THIS PASS: stress-test EXECUTION, security, geopolitical, and counterparty "
    "risks hardest — assume the binding constraint is who you must rely on or where it sits.",
    "LENS FOR THIS PASS: take the most CONTRARIAN stance — steelman the opposite of the "
    "obvious answer and look for a non-obvious deal-killer everyone misses.",
]

JUDGE_SYSTEM = (
    "You are an impartial evaluator of competing dialectical analyses of the SAME question. "
    "Score each candidate 0–5 on: binding_constraint_capture (did it identify the TRUE decisive "
    "deal-killer, not a soft factor?), verdict_decisiveness (clear go/no-go/conditional), "
    "groundedness (concrete, current, real actors/numbers — not vague prose), and coverage "
    "(distinct, non-trivial thesis/antithesis points). Be skeptical and reward honesty about "
    "deal-killers over optimism. Then pick the single best candidate."
)


def _emit_judgment_tool(k: int) -> dict:
    """Strict tool the judge fills: a 0–5 scorecard per candidate + a winner."""
    score = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "candidate_index": {"type": "integer", "description": "0-based candidate index"},
            "binding_constraint_capture": {"type": "integer", "description": "Found the true deal-killer? 0–5"},
            "verdict_decisiveness": {"type": "integer", "description": "Clear go/no-go/conditional? 0–5"},
            "groundedness": {"type": "integer", "description": "Concrete, current, real actors/numbers? 0–5"},
            "coverage": {"type": "integer", "description": "Distinct, non-trivial points? 0–5"},
        },
        "required": ["candidate_index", "binding_constraint_capture",
                     "verdict_decisiveness", "groundedness", "coverage"],
    }
    props = {
        "scores": {"type": "array", "items": score,
                   "description": f"One scorecard per candidate, in order (expect {k})"},
        "winner_index": {"type": "integer", "description": "0-based index of the best candidate"},
        "rationale": {"type": "string", "description": "Why the winner beats the others (2–3 sentences)"},
    }
    return {
        "name": "emit_judgment", "strict": True,
        "description": "Score every candidate dialectic and pick the single best.",
        "input_schema": {"type": "object", "additionalProperties": False,
                         "properties": props, "required": list(props.keys())},
    }


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def _summarize_candidate(d: "DialecticResult") -> str:
    """Compact text summary of one candidate for the judge (keeps tokens bounded)."""
    tp = "; ".join(p.text[:80] for p in d.thesis_points) or d.thesis[:200]
    ap = "; ".join(p.text[:80] for p in d.antithesis_points) or d.antithesis[:200]
    sp = "; ".join(s.text[:80] for s in d.synthesis_points) or d.synthesis[:200]
    return (f"Verdict: {d.verdict[:300]}\nBinding constraint: {d.binding_constraint[:300]}\n"
            f"Thesis points: {tp}\nAntithesis points: {ap}\nSynthesis points: {sp}")


def _assemble_scores(lenses: list[str], cands: list["DialecticResult"],
                     raw: list[dict], winner_index: int) -> tuple[list[CandidateScore], int]:
    """Map raw judge scores onto CandidateScore objects and resolve the winner."""
    scores: list[CandidateScore] = []
    for i, c in enumerate(cands):
        s = next((x for x in raw if int(x.get("candidate_index", -1)) == i),
                 raw[i] if i < len(raw) else {})
        dims = [int(s.get("binding_constraint_capture", 0)), int(s.get("verdict_decisiveness", 0)),
                int(s.get("groundedness", 0)), int(s.get("coverage", 0))]
        scores.append(CandidateScore(
            lens=lenses[i], verdict_preview=c.verdict[:80],
            binding_constraint_capture=dims[0], verdict_decisiveness=dims[1],
            groundedness=dims[2], coverage=dims[3], total=sum(dims)))
    w = winner_index if 0 <= winner_index < len(cands) else (
        max(range(len(scores)), key=lambda i: scores[i].total) if scores else 0)
    return scores, w


def _demo_judge(lenses: list[str], cands: list["DialecticResult"]) -> EnsembleReport:
    """Canned judge for demo mode — picks candidate 0, plausible scores."""
    scores = [CandidateScore(lens=lenses[i], verdict_preview=c.verdict[:80],
                             binding_constraint_capture=4 if i == 0 else 3,
                             verdict_decisiveness=4, groundedness=3, coverage=4,
                             total=15 if i == 0 else 13)
              for i, c in enumerate(cands)]
    return EnsembleReport(k=len(cands), winner_idx=0,
                          rationale="[DEMO] Candidate 1 most directly named the binding "
                          "constraint and gave the most decisive verdict.", scores=scores)


# ──────────────────────────────────────────────────────────────────────────
# Primary: OpenAI GPT judge (GPT-5.4 by default)
# ──────────────────────────────────────────────────────────────────────────

def _openai_judge(question: str, lenses: list[str], cands: list["DialecticResult"],
                  config: "StudioConfig") -> EnsembleReport:
    """Judge using OpenAI GPT (default GPT-5.4). Cross-model to reduce self-bias."""
    from openai import OpenAI

    # Lazy imports from sibling to avoid cycles
    from orchestrator import _load_env

    _load_env()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in Last Mile/.env for ensemble judge")

    client = OpenAI(api_key=api_key)

    blocks = "\n\n".join(f"### Candidate {i}\n{_summarize_candidate(c)}" for i, c in enumerate(cands))
    user = f"Question:\n{question}\n\nCandidates:\n{blocks}\n\nScore every candidate and pick the single best."

    tool = _emit_judgment_tool(len(cands))

    # Convert our anthropic-style schema to OpenAI tools format
    openai_tool = {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
        },
    }

    # Use the configured judge_model (defaults to gpt-5.4)
    model = getattr(config, "judge_model", "gpt-5.4") or "gpt-5.4"

    # GPT-5 reasoning models reject `max_tokens` (use max_completion_tokens,
    # which reasoning tokens also draw from) and non-default temperature.
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
        tools=[openai_tool],
        tool_choice={"type": "function", "function": {"name": tool["name"]}},
        max_completion_tokens=4000,
    )

    # Extract the tool call
    msg = resp.choices[0].message
    data = {}
    if msg.tool_calls:
        for tc in msg.tool_calls:
            if tc.function.name == tool["name"]:
                try:
                    data = json.loads(tc.function.arguments)
                except Exception:
                    pass
                break

    scores, w = _assemble_scores(lenses, cands, data.get("scores", []),
                                 int(data.get("winner_index", -1)))
    rationale = data.get("rationale", "") or "[OpenAI judge]"
    return EnsembleReport(k=len(cands), winner_idx=w,
                          rationale=f"[GPT judge {model}] {rationale}", scores=scores)


# ──────────────────────────────────────────────────────────────────────────
# Fallback: Anthropic judge (kept for robustness)
# ──────────────────────────────────────────────────────────────────────────

def _anthropic_judge(question: str, lenses: list[str], cands: list["DialecticResult"],
                     config: "StudioConfig") -> EnsembleReport:
    """Fallback judge on Anthropic."""
    import anthropic

    from orchestrator import _load_env

    _load_env()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    blocks = "\n\n".join(f"### Candidate {i}\n{_summarize_candidate(c)}" for i, c in enumerate(cands))
    user = f"Question:\n{question}\n\nCandidates:\n{blocks}"
    tool = _emit_judgment_tool(len(cands))
    judge_system: dict = {"type": "text", "text": JUDGE_SYSTEM}
    if getattr(config, "cache", True):
        judge_system["cache_control"] = {"type": "ephemeral"}
        tool["cache_control"] = {"type": "ephemeral"}
    resp = client.messages.create(
        model=getattr(config, "model", "claude-opus-4-7"),
        max_tokens=1500,
        system=[judge_system],
        tools=[tool],
        tool_choice={"type": "tool", "name": "emit_judgment"},
        messages=[{"role": "user", "content": user}],
    )
    data = {}
    for b in resp.content:
        if b.type == "tool_use" and b.name == "emit_judgment":
            data = dict(b.input)
            break
    scores, w = _assemble_scores(lenses, cands, data.get("scores", []),
                                 int(data.get("winner_index", -1)))
    return EnsembleReport(k=len(cands), winner_idx=w,
                          rationale=str(data.get("rationale", "")), scores=scores)


# ──────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────

def judge_dialectics(question: str, lenses: list[str], cands: list["DialecticResult"],
                     config: "StudioConfig") -> EnsembleReport:
    """
    Score K candidates.

    Primary: OpenAI GPT (GPT-5.4 by default for cross-model judging).
    Fallback: Anthropic.
    """
    if config.demo_mode:
        return _demo_judge(lenses, cands)

    # Try GPT first (the new default)
    try:
        return _openai_judge(question, lenses, cands, config)
    except Exception as e:
        # Fallback to Anthropic
        try:
            rep = _anthropic_judge(question, lenses, cands, config)
            rep.rationale = f"[OpenAI/GPT judge unavailable: {e}; used Anthropic] " + rep.rationale
            return rep
        except Exception as e2:
            # Last resort: return a neutral report so the caller doesn't explode
            scores = [CandidateScore(lens=l or "", total=10) for l in lenses]
            return EnsembleReport(
                k=len(cands),
                winner_idx=0,
                rationale=f"[Judge completely unavailable: {e2}]",
                scores=scores,
            )
