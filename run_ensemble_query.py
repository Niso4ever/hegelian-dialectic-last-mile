"""One-off ensemble runner: 3 candidate dialectics → judge picks the best Aufhebung.

Unlike `run_ensemble` in orchestrator.py (which keeps only the winner), this
runner preserves ALL three full dialectics plus the judge's scorecard, then adds
an explicit *Aufhebung audit* of the winner — the prose sublation fields
(shared_framing → preserved-from-both → transcended) that prove the synthesis
truly transcends rather than splits the difference.

    python run_ensemble_query.py        # LIVE: 3 generations + 1 judge call
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from orchestrator import (
    ENSEMBLE_LENSES,
    StudioConfig,
    judge_dialectics,
)
from agent_loop import _live_chat  # execution moved in Phase 2

from evaluate import (
    DIMENSIONS,
    MAX_TOTAL,
    CaseResult,
    _render_one_dialectic,
)

THIS_DIR = Path(__file__).resolve().parent
OUT_DIR = THIS_DIR / "reports" / "ensemble"

# The corrected query: BIS chip licensing is GUARANTEED (off the board), so the
# engine must find the NEXT binding constraint instead of fixating on exports.
QUESTION = (
    "ASSUME Egypt now has GUARANTEED U.S. approval for advanced AI chip exports — "
    "BIS export-control licensing is NOT a constraint and must not be treated as the "
    "binding constraint. Given that: how can we convince Microsoft to locate its AI "
    "data center at Gargoub SEZ on Egypt's NW Mediterranean coast? Note that Microsoft "
    "already takes EQUITY positions in energy/power-generation projects (e.g. its "
    "Constellation nuclear PPA, the Brookfield renewables framework). Identify the REAL "
    "binding constraint that remains once chips are guaranteed, and build the pitch "
    "around Microsoft's energy-equity strategy."
)


def run() -> None:
    """Generate 3 lens-diverse candidates, judge them, render a full report."""
    cfg = StudioConfig(
        demo_mode=False, use_dialectic=True, ensemble=False,
        deal_screen=False, general_screen=False,
        use_memory=False, save_history=False, use_exemplars=False)
    lenses = ENSEMBLE_LENSES[:3]

    print(f"Generating {len(lenses)} candidates (live)…")
    responses = []
    for i, lens in enumerate(lenses):
        print(f"  candidate {i} — lens {i}…")
        _, resp = _live_chat([], QUESTION, cfg, extra_system=lens)
        responses.append(resp)

    cands = [r.dialectic for r in responses if r.dialectic is not None]
    if not cands:
        print("No candidate produced a dialectic — aborting.")
        return

    print("Judging…")
    report = judge_dialectics(QUESTION, lenses[:len(cands)], cands, cfg)
    winner = report.winner_idx

    results = []
    for i, cand in enumerate(cands):
        s = report.scores[i] if i < len(report.scores) else None
        dims = {d: int(getattr(s, d, 0)) for d in DIMENSIONS}
        results.append(CaseResult(
            case_id=f"candidate-{i}", question=QUESTION, scored=True,
            total=sum(dims.values()), passed=True,
            judge_rationale=report.rationale if i == winner else "",
            dialectic=cand.model_dump(mode="json"), **dims))

    # Persist the expensive raw output FIRST — a rendering bug must never discard
    # three live generations again.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace(":", "-")
    md_path = OUT_DIR / f"ensemble_{stamp}.md"
    json_path = OUT_DIR / f"ensemble_{stamp}.json"
    json_path.write_text(json.dumps(
        {"question": QUESTION, "winner_index": winner,
         "rationale": report.rationale,
         "scores": [r.model_dump() for r in results]}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"Saved raw JSON: {json_path.name}")

    md = _render_report(results, winner, cands[winner].model_dump(mode="json"),
                        report.rationale, lenses)
    md_path.write_text(md, encoding="utf-8")

    print(f"\nWINNER: candidate {winner} "
          f"({results[winner].total}/{MAX_TOTAL})  lens: {_lens_label(winner)}")
    print(f"Saved: {md_path.name}  &  {json_path.name}")


def _lens_label(i: int) -> str:
    """Short human label for each lens index."""
    return ["Regulatory/compliance", "Economic/market", "Execution/geopolitical",
            "Contrarian"][i] if i < 4 else f"lens-{i}"


def _render_report(results: list[CaseResult], winner: int, win_dialectic: dict,
                   rationale: str, lenses: list[str]) -> str:
    """Build the Markdown report: scoreboard → winner Aufhebung audit → all 3."""
    lines = [
        f"# Ensemble Dialectic — {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "", "**Question:**", "", f"> {QUESTION}", "",
        "## Scoreboard", "",
        "| Candidate | Lens | Total | Winner |", "|---|---|---|---|"]
    for i, r in enumerate(results):
        mark = "🏆" if i == winner else ""
        lines.append(f"| {i} | {_lens_label(i)} | {r.total}/{MAX_TOTAL} | {mark} |")

    lines += ["", f"**Judge's pick:** candidate {winner} "
              f"({_lens_label(winner)}).", "", f"*{rationale}*"]

    # The Aufhebung audit — does the winner truly sublate, or just compromise?
    d = win_dialectic
    lines += ["", "---", "", "# 🏆 Winner — Aufhebung audit", "",
              "The test of a real Aufhebung: it must (1) name a hidden assumption "
              "BOTH sides share, (2) preserve a truth from each, and (3) transcend "
              "to a higher frame — not average the two.", ""]
    audit = [
        ("Shared framing (the hidden assumption both sides held)", d.get("shared_framing", "")),
        ("Preserved from the thesis", d.get("preserved_from_thesis", "")),
        ("Preserved from the antithesis", d.get("preserved_from_antithesis", "")),
        ("Transcended (the assumption revealed as inadequate)", d.get("transcended", "")),
        ("The synthesis (aufhebung)", d.get("synthesis", "")),
        ("Binding constraint", d.get("binding_constraint", "")),
        ("Verdict", d.get("verdict", "")),
    ]
    for label, value in audit:
        if value:
            lines.append(f"**{label}:** {value}\n")

    lines += ["---", "", "# All candidates (full output)"]
    for i, r in enumerate(results):
        tag = "  🏆 WINNER" if i == winner else ""
        lines.append(f"\n## Candidate {i} — {_lens_label(i)}{tag}")
        lines += _render_one_dialectic(r)[1:]  # drop the duplicated question heading
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
