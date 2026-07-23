"""Offline evaluation harness for the Last Mile dialectic studio.

Turns the *in-run* ensemble judge into a *replayable* quality gate:

    1. Freeze a set of questions   →  eval_set.jsonl  (build once)
    2. Re-run each through the studio to get a fresh DialecticResult
    3. Score each with the SAME judge the ensemble uses (0–5 × 4 dims)
    4. Aggregate → an EvalReport (mean/min per dimension, pass-rate)
    5. Diff against a baseline report → flag regressions

Nothing new is invented for scoring — it reuses `judge_dialectics` with a
single candidate, so the eval rubric is identical to production. Demo mode is
the default: the whole pipeline runs with ZERO external calls, so you can prove
the harness end-to-end for free, then flip `--live` to score real Opus output.

    python evaluate.py build                 # seed eval_set.jsonl from memory + exemplars
    python evaluate.py run                    # demo run (zero API) over the frozen set
    python evaluate.py run --live             # real Opus + judge
    python evaluate.py run --baseline reports/eval/eval_2026-06-21T08-00-00.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from dialectic_memory import slugify
from fi_tracing import flush_tracing, phase_span, setup_tracing
from orchestrator import (
    DEMO_MODE,
    StudioConfig,
    _load_env,
    get_exemplars,
    judge_dialectics,
    orchestrate,
)

THIS_DIR = Path(__file__).resolve().parent
MEMORY_DIR = THIS_DIR / "memory"
DEFAULT_DATASET = THIS_DIR / "eval_set.jsonl"
DEFAULT_OUT_DIR = THIS_DIR / "reports" / "eval"

# The four judge dimensions, each scored 0–5 → a 0–20 total. Mirrors
# `_emit_judgment_tool` in orchestrator.py so the rubric never drifts.
DIMENSIONS: tuple[str, ...] = (
    "binding_constraint_capture",
    "verdict_decisiveness",
    "groundedness",
    "coverage",
)
MAX_TOTAL = 5 * len(DIMENSIONS)  # 20


# ──────────────────────────────────────────────────────────────────────────
# Data contracts (Pydantic v2)
# ──────────────────────────────────────────────────────────────────────────
class EvalCase(BaseModel):
    """One frozen question the studio is expected to reason well about."""

    case_id: str = Field(description="Stable kebab-case slug identifying this case")
    question: str = Field(description="The dialectic question to evaluate")
    source: str = Field(default="manual",
                        description="Provenance: memory | exemplar | manual")
    note: str = Field(default="", description="Why this case is in the frozen set")


class CaseResult(BaseModel):
    """The judge's verdict on one regenerated answer."""

    case_id: str = Field(description="The EvalCase this result belongs to")
    question: str = Field(description="The question that was re-run")
    scored: bool = Field(default=False,
                        description="True if a dialectic was produced and judged")
    binding_constraint_capture: int = Field(default=0, description="Judge score 0–5")
    verdict_decisiveness: int = Field(default=0, description="Judge score 0–5")
    groundedness: int = Field(default=0, description="Judge score 0–5")
    coverage: int = Field(default=0, description="Judge score 0–5")
    total: int = Field(default=0, description="Sum of the four dimensions, 0–20")
    passed: bool = Field(default=False, description="total >= the pass threshold")
    verdict_preview: str = Field(default="", description="First line of the verdict")
    judge_rationale: str = Field(default="", description="Why the judge gave this score")
    final_answer: str = Field(default="", description="The studio's decision-grade answer")
    dialectic: Optional[dict] = Field(default=None,
                                      description="Full DialecticResult as produced — the raw LLM output")
    error: str = Field(default="", description="Failure reason if not scored")


class EvalReport(BaseModel):
    """Aggregate result of one evaluation run — the replayable scorecard."""

    created: str = Field(description="UTC ISO timestamp of the run")
    model: str = Field(description="Generator model under test")
    judge_model: str = Field(description="Judge model that scored the outputs")
    demo_mode: bool = Field(description="True if no external calls were made")
    pass_threshold: int = Field(description="Minimum total (0–20) to count as a pass")
    n_cases: int = Field(description="Cases attempted")
    n_scored: int = Field(description="Cases that produced a judgeable dialectic")
    n_passed: int = Field(description="Scored cases at/above the pass threshold")
    pass_rate: float = Field(description="n_passed / n_scored (0–1)")
    mean_total: float = Field(description="Mean total score across scored cases")
    dimension_means: dict[str, float] = Field(description="Mean 0–5 per dimension")
    dimension_mins: dict[str, int] = Field(description="Worst 0–5 per dimension")
    cases: list[CaseResult] = Field(default_factory=list,
                                    description="Per-case results")
    regressions: list[str] = Field(default_factory=list,
                                   description="Drops vs the baseline report")


@dataclass
class EvalConfig:
    """Knobs for one evaluation run (everything outside the studio config)."""

    dataset: Path = DEFAULT_DATASET
    out_dir: Path = DEFAULT_OUT_DIR
    pass_threshold: int = 12              # 12/20 = 60% — a deliberately modest bar
    regression_eps: float = 0.5           # a dim must drop > this to flag a regression
    baseline: Optional[Path] = None
    limit: Optional[int] = None
    live: bool = False
    effort: Optional[str] = None          # override StudioConfig.effort for A/B runs
    extra_system: str = ""                # extra system lens for A/B prompt experiments
    ensemble: bool = False                # K candidates + judge per case (~3x cost)


# ──────────────────────────────────────────────────────────────────────────
# Building / loading the frozen eval set
# ──────────────────────────────────────────────────────────────────────────
def build_eval_set(out_path: Path = DEFAULT_DATASET) -> list[EvalCase]:
    """Seed an eval set from the real frozen topics already on disk.

    Pulls every question stored in `memory/<topic>/` and in the exemplar bank,
    dedupes by slug, and writes one JSON object per line. Re-running is safe —
    it simply rewrites the file from the current memory + exemplar state.

    Args:
        out_path: Where to write the JSONL eval set.

    Returns:
        The list of unique EvalCase objects written.
    """
    cases: dict[str, EvalCase] = {}

    # Source 1: structural memory — each subdir is a topic namespace.
    if MEMORY_DIR.exists():
        for mem_file in sorted(MEMORY_DIR.glob("*/mem_*.md")):
            question = _question_from_frontmatter(mem_file)
            if question:
                cid = slugify(question)
                cases.setdefault(cid, EvalCase(case_id=cid, question=question,
                                              source="memory"))

    # Source 2: exemplar bank — promoted high-quality dialectics.
    for ex in get_exemplars().all():
        question = str(ex.get("question", "")).strip()
        if question:
            cid = slugify(question)
            cases.setdefault(cid, EvalCase(case_id=cid, question=question,
                                          source="exemplar"))

    ordered = list(cases.values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for case in ordered:
            fh.write(case.model_dump_json() + "\n")
    return ordered


def _question_from_frontmatter(path: Path) -> str:
    """Extract the `question:` value from a mem_*.md YAML frontmatter block."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("question:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def load_eval_set(path: Path) -> list[EvalCase]:
    """Read an eval set from a JSONL file (one EvalCase per line)."""
    if not path.exists():
        raise FileNotFoundError(
            f"No eval set at {path}. Run `python evaluate.py build` first.")
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(EvalCase.model_validate_json(line))
    return cases


# ──────────────────────────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────────────────────────
def _scoring_config(live: bool, effort: Optional[str] = None,
                    extra_system: str = "", ensemble: bool = False) -> StudioConfig:
    """A studio config that forces one clean, judgeable dialectic per case.

    Ensemble is off by default (we score one output, not a tournament; flip it
    on only for ensemble-ROI experiments) and memory/history writes are off so
    an eval run never pollutes the stores it reads from.
    """
    config = StudioConfig(
        demo_mode=not live,
        use_dialectic=True,
        ensemble=ensemble,
        deal_screen=False,
        general_screen=False,
        use_memory=False,
        save_history=False,
        use_exemplars=False,  # don't let few-shot leakage inflate the score
        extra_system=extra_system,
    )
    return replace(config, effort=effort) if effort else config


def score_case(case: EvalCase, config: StudioConfig,
               threshold: int) -> CaseResult:
    """Regenerate one answer and score it with the production judge.

    Args:
        case: The frozen question to evaluate.
        config: Studio config (demo or live) used to regenerate the answer.
        threshold: Minimum 0–20 total for the case to count as a pass.

    Returns:
        A CaseResult — either scored, or carrying an `error` if no dialectic
        was produced.
    """
    try:
        response = orchestrate(case.question, config)
    except Exception as exc:  # a single bad case must not abort the whole run
        return CaseResult(case_id=case.case_id, question=case.question,
                          error=f"generation failed: {exc}")

    if response.dialectic is None:
        return CaseResult(case_id=case.case_id, question=case.question,
                          error="no dialectic produced (model declined the tool)")

    report = judge_dialectics(case.question, ["(single-output evaluation)"],
                              [response.dialectic], config)
    if not report.scores:
        return CaseResult(case_id=case.case_id, question=case.question,
                          error="judge returned no scorecard")

    s = report.scores[0]
    dims = {d: int(getattr(s, d)) for d in DIMENSIONS}
    total = sum(dims.values())
    return CaseResult(
        case_id=case.case_id, question=case.question, scored=True,
        total=total, passed=total >= threshold,
        verdict_preview=response.dialectic.verdict[:120],
        judge_rationale=report.rationale,
        final_answer=getattr(response, "final_answer", ""),
        dialectic=response.dialectic.model_dump(mode="json"), **dims)


def _aggregate(results: list[CaseResult]) -> tuple[dict[str, float], dict[str, int], float]:
    """Return (mean per dim, min per dim, mean total) over scored cases only."""
    scored = [r for r in results if r.scored]
    if not scored:
        return {d: 0.0 for d in DIMENSIONS}, {d: 0 for d in DIMENSIONS}, 0.0
    means = {d: sum(getattr(r, d) for r in scored) / len(scored) for d in DIMENSIONS}
    mins = {d: min(getattr(r, d) for r in scored) for d in DIMENSIONS}
    mean_total = sum(r.total for r in scored) / len(scored)
    return means, mins, mean_total


def _score_case_traced(case: EvalCase, config: StudioConfig,
                       threshold: int) -> CaseResult:
    """Score one case inside an `eval.case` span tagged with id + scores."""
    with phase_span("eval.case", kind="EVALUATOR", case_id=case.case_id,
                    source=case.source) as span:
        result = score_case(case, config, threshold)
        if span is not None:
            span.set_attribute("input.value", case.question)
            span.set_attribute("output.value", result.model_dump_json(
                exclude={"dialectic", "final_answer", "question"}))
            span.set_attribute("gen_ai.evaluation.name", "dialectic-judge")
            span.set_attribute("gen_ai.evaluation.score.value", result.total)
            span.set_attribute("gen_ai.evaluation.score.label",
                               "pass" if result.passed else
                               ("fail" if result.scored else "error"))
            if result.judge_rationale:
                span.set_attribute("gen_ai.evaluation.explanation",
                                   result.judge_rationale)
            for d in DIMENSIONS:
                span.set_attribute(f"eval.{d}", getattr(result, d))
    return result


def run_eval(cases: list[EvalCase], eval_cfg: EvalConfig) -> EvalReport:
    """Score every case and assemble the aggregate report."""
    studio = _scoring_config(eval_cfg.live, eval_cfg.effort,
                             eval_cfg.extra_system, eval_cfg.ensemble)
    subset = cases[: eval_cfg.limit] if eval_cfg.limit else cases

    _load_env()
    setup_tracing()  # no-op unless FI_TRACING=on in .env
    results: list[CaseResult] = []
    with phase_span("eval.run", demo_mode=studio.demo_mode,
                    n_cases=len(subset), effort=studio.effort,
                    extra_system=studio.extra_system[:200],
                    ensemble=studio.ensemble,
                    pass_threshold=eval_cfg.pass_threshold) as run_span:
        for i, case in enumerate(subset, 1):
            print(f"  [{i}/{len(subset)}] {case.question[:70]}…")
            results.append(_score_case_traced(case, studio,
                                              eval_cfg.pass_threshold))

        scored = [r for r in results if r.scored]
        n_passed = sum(1 for r in scored if r.passed)
        means, mins, mean_total = _aggregate(results)
        report = EvalReport(
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            model=studio.model, judge_model=studio.judge_model,
            demo_mode=studio.demo_mode, pass_threshold=eval_cfg.pass_threshold,
            n_cases=len(subset), n_scored=len(scored), n_passed=n_passed,
            pass_rate=round(n_passed / len(scored), 3) if scored else 0.0,
            mean_total=round(mean_total, 2),
            dimension_means={d: round(v, 2) for d, v in means.items()},
            dimension_mins=mins, cases=results)

        if eval_cfg.baseline:
            report.regressions = compare_baseline(report, eval_cfg.baseline,
                                                  eval_cfg.regression_eps)
        if run_span is not None:
            run_span.set_attribute("output.value", report.model_dump_json(
                exclude={"cases"}))
            run_span.set_attribute("eval.n_scored", report.n_scored)
            run_span.set_attribute("eval.pass_rate", report.pass_rate)
            run_span.set_attribute("eval.mean_total", report.mean_total)
    flush_tracing()  # batch job: force-export before the process exits
    return report


def compare_baseline(report: EvalReport, baseline_path: Path,
                     eps: float) -> list[str]:
    """Flag dimensions / pass-rate that dropped vs a prior report.

    Args:
        report: The fresh run.
        baseline_path: A previously saved EvalReport JSON.
        eps: A dimension must fall by more than this to count as a regression.

    Returns:
        Human-readable regression lines (empty if nothing got worse).
    """
    try:
        base = EvalReport.model_validate_json(
            baseline_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"baseline unreadable ({baseline_path}): {exc}"]

    flags: list[str] = []
    for d in DIMENSIONS:
        drop = base.dimension_means.get(d, 0.0) - report.dimension_means.get(d, 0.0)
        if drop > eps:
            flags.append(f"{d}: {base.dimension_means[d]:.2f} → "
                         f"{report.dimension_means[d]:.2f} (−{drop:.2f})")
    if base.pass_rate - report.pass_rate > 0.0:
        flags.append(f"pass_rate: {base.pass_rate:.0%} → {report.pass_rate:.0%}")
    return flags


# ──────────────────────────────────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────────────────────────────────
def save_report(report: EvalReport, out_dir: Path) -> tuple[Path, Path]:
    """Write the report as JSON (machine baseline) + Markdown (human read)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created.replace(":", "-")
    json_path = out_dir / f"eval_{stamp}.json"
    md_path = out_dir / f"eval_{stamp}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    return json_path, md_path


def _render_markdown(report: EvalReport) -> str:
    """Render a compact human-readable summary of the run."""
    mode = "DEMO (no API)" if report.demo_mode else "LIVE"
    lines = [
        f"# Dialectic Eval — {report.created}",
        "",
        f"- **Mode:** {mode}",
        f"- **Generator:** `{report.model}`  |  **Judge:** `{report.judge_model}`",
        f"- **Cases:** {report.n_scored}/{report.n_cases} scored  |  "
        f"**Pass rate:** {report.pass_rate:.0%} "
        f"(≥ {report.pass_threshold}/{MAX_TOTAL})",
        f"- **Mean total:** {report.mean_total}/{MAX_TOTAL}",
        "",
        "## Dimension averages (0–5)",
        "",
        "| Dimension | Mean | Worst |",
        "|---|---|---|",
    ]
    for d in DIMENSIONS:
        lines.append(f"| {d} | {report.dimension_means[d]:.2f} | "
                     f"{report.dimension_mins[d]} |")

    if report.regressions:
        lines += ["", "## ⚠️ Regressions vs baseline", ""]
        lines += [f"- {r}" for r in report.regressions]

    lines += ["", "## Per-case scores", "", "| Total | Pass | Question | Verdict |",
              "|---|---|---|---|"]
    for c in sorted(report.cases, key=lambda r: r.total):
        if c.scored:
            mark = "✅" if c.passed else "❌"
            lines.append(f"| {c.total}/{MAX_TOTAL} | {mark} | "
                         f"{c.question[:60]} | {c.verdict_preview[:40]} |")
        else:
            lines.append(f"| — | ⚠️ | {c.question[:60]} | {c.error[:40]} |")

    lines += ["", "---", "", "# Full LLM output"]
    for c in report.cases:
        lines += _render_one_dialectic(c)
    return "\n".join(lines) + "\n"


def _render_one_dialectic(c: CaseResult) -> list[str]:
    """Render the full dialectic the model produced for one case, with its score."""
    out = ["", f"## {c.question[:90]}"]
    if not c.scored or not c.dialectic:
        out.append(f"\n*Not scored — {c.error}*")
        return out

    dims = "  ".join(f"{d.split('_')[0]} {getattr(c, d)}" for d in DIMENSIONS)
    out.append(f"\n**Score:** {c.total}/{MAX_TOTAL} ({dims})")
    if c.judge_rationale:
        out.append(f"\n**Judge:** {c.judge_rationale}")

    d = c.dialectic
    out.append("\n**Thesis**")
    out += [f"- {p.get('id','')}: {p.get('text','')}" for p in d.get("thesis_points", [])]
    out.append("\n**Antithesis**")
    out += [f"- {p.get('id','')}: {p.get('text','')}" for p in d.get("antithesis_points", [])]

    tensions = d.get("tensions", [])
    if tensions:
        out += ["\n**Confrontation matrix**", "",
                "| Thesis | Antithesis | Relation | Severity | Note |", "|---|---|---|---|---|"]
        for t in tensions:
            out.append(f"| {t.get('thesis_id','')} | {t.get('antithesis_id','')} | "
                       f"{t.get('relation','')} | {t.get('severity','')} | {t.get('note','')} |")

    out.append("\n**Synthesis**")
    for sp in d.get("synthesis_points", []):
        tag = f" _(resolves {', '.join(sp.get('resolves', []))})_" if sp.get("resolves") else ""
        out.append(f"- {sp.get('text','')}{tag}")

    if d.get("binding_constraint"):
        out.append(f"\n**Binding constraint:** {d['binding_constraint']}")
    if d.get("verdict"):
        out.append(f"\n**Verdict:** {d['verdict']}")
    if d.get("answer"):
        out.append(f"\n**Answer:** {d['answer']}")
    return out


def _print_summary(report: EvalReport, json_path: Path, md_path: Path) -> None:
    """Console digest after a run."""
    print("\n" + "─" * 60)
    print(f"Scored {report.n_scored}/{report.n_cases} cases  |  "
          f"pass rate {report.pass_rate:.0%}  |  "
          f"mean {report.mean_total}/{MAX_TOTAL}")
    for d in DIMENSIONS:
        print(f"  {d:<28} {report.dimension_means[d]:.2f}  "
              f"(worst {report.dimension_mins[d]})")
    if report.regressions:
        print("\n⚠️  REGRESSIONS vs baseline:")
        for r in report.regressions:
            print(f"  - {r}")
    print(f"\nSaved: {md_path.name}  &  {json_path.name}")
    print("─" * 60)


# ──────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────
def _cmd_build(args: argparse.Namespace) -> None:
    """Build the frozen eval set from memory + exemplars."""
    cases = build_eval_set(Path(args.out))
    print(f"Wrote {len(cases)} cases → {args.out}")
    for c in cases:
        print(f"  [{c.source}] {c.question[:72]}")


def _cmd_run(args: argparse.Namespace) -> None:
    """Run the eval set and save a timestamped report."""
    eval_cfg = EvalConfig(
        dataset=Path(args.dataset), out_dir=Path(args.out_dir),
        pass_threshold=args.threshold, limit=args.limit, live=args.live,
        effort=args.effort, extra_system=args.extra_system,
        ensemble=args.ensemble,
        baseline=Path(args.baseline) if args.baseline else None)
    cases = load_eval_set(eval_cfg.dataset)
    mode = "LIVE" if eval_cfg.live else "DEMO (zero API)"
    print(f"Evaluating {len(cases)} cases — mode: {mode}\n")
    report = run_eval(cases, eval_cfg)
    json_path, md_path = save_report(report, eval_cfg.out_dir)
    _print_summary(report, json_path, md_path)


def main() -> None:
    """Entry point: `build` the set, then `run` it (demo by default)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    p_build = sub.add_parser("build", help="seed eval_set.jsonl from memory + exemplars")
    p_build.add_argument("--out", default=str(DEFAULT_DATASET))

    p_run = sub.add_parser("run", help="score the eval set and save a report")
    p_run.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p_run.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_run.add_argument("--threshold", type=int, default=12,
                       help="pass mark out of 20 (default 12)")
    p_run.add_argument("--limit", type=int, default=None,
                       help="only score the first N cases")
    p_run.add_argument("--baseline", default=None,
                       help="prior eval_*.json to diff against for regressions")
    p_run.add_argument("--live", action="store_true",
                       help="make real Opus + judge calls (default: demo)")
    p_run.add_argument("--effort", default=None,
                       choices=["low", "medium", "high", "xhigh", "max"],
                       help="override generator effort for A/B cost runs")
    p_run.add_argument("--extra-system", default="", dest="extra_system",
                       help="extra system lens for A/B prompt experiments")
    p_run.add_argument("--ensemble", action="store_true",
                       help="K candidates + judge per case (~3x cost) for ROI runs")

    args = parser.parse_args()
    match args.command:
        case "build":
            _cmd_build(args)
        case "run":
            _cmd_run(args)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
