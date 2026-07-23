"""Groundedness check: pull live web evidence for the winning dialectic's claims.

The judge scores a candidate 5/5 on 'groundedness' for being specific — it does
NOT independently verify the specifics. This runner closes that gap: it takes the
load-bearing factual claims from ensemble candidate 2 (the winner) and runs each
through the live `web_search` tool, so a human can see which claims the evidence
supports and which are unverified.

    python verify_claims.py        # LIVE: ~8 Tavily searches
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from orchestrator import StudioConfig, web_search

THIS_DIR = Path(__file__).resolve().parent
OUT_DIR = THIS_DIR / "reports" / "verify"

# (claim as the dialectic stated it, concise search query). These are the
# pillars — if any is false, the UAE-credit-wrapped JV thesis weakens.
CLAIMS: list[tuple[str, str]] = [
    ("Masdar is UAE investment-grade (Aa2), Mubadala-backed — the IG counterparty",
     "Masdar credit rating Aa2 investment grade Mubadala"),
    ("ADQ Ras El-Hekma deal: ~$35B (Feb 2024), NUCA retained 35% stake",
     "ADQ Ras El Hekma deal $35 billion February 2024 NUCA stake"),
    ("Constellation Crane/Three Mile Island: 835 MW, 20-yr Microsoft PPA, restart 2027-28",
     "Constellation Three Mile Island Microsoft 20 year PPA 835 MW restart"),
    ("Brookfield–Microsoft renewables framework: ~$10B / 10.5 GW, 2026-2030",
     "Brookfield Microsoft 10.5 GW renewable energy framework agreement"),
    ("Egypt sovereign rating B3/B- and EGP devalued ~60% on 6 March 2024",
     "Egypt credit rating Moody's B3 EGP devaluation March 2024 pound float"),
    ("Medusa subsea cable: Lisbon–Port Said, ~8,700 km, EU Global Gateway, ~2026",
     "Medusa subsea cable Egypt Port Said EU Global Gateway completion 2026"),
    ("GREGY: Greece–Egypt HVDC interconnector, ~3 GW, EU PCI, COD ~2030",
     "GREGY Greece Egypt electricity interconnector 3 GW HVDC EU project"),
    ("El-Dabaa nuclear plant is Rosatom-built (the disqualifier for candidate 1)",
     "El Dabaa nuclear power plant Egypt Rosatom Russia construction"),
]


def run() -> None:
    """Search each claim, collect evidence, save + print a verification report."""
    cfg = StudioConfig(demo_mode=False, multi_hop=False, max_search_results=4,
                       search_depth="advanced")

    records: list[dict] = []
    print(f"Verifying {len(CLAIMS)} claims (live Tavily)…\n")
    for i, (claim, query) in enumerate(CLAIMS, 1):
        print(f"  [{i}/{len(CLAIMS)}] {query}")
        try:
            res = web_search(query, cfg)
            records.append({
                "claim": claim, "query": query, "summary": res.summary,
                "findings": [{"title": f.title, "url": f.url,
                              "snippet": f.snippet, "score": f.score}
                             for f in res.findings[:3]]})
        except Exception as exc:
            records.append({"claim": claim, "query": query,
                            "summary": f"[search failed: {exc}]", "findings": []})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace(":", "-")
    md_path = OUT_DIR / f"verify_{stamp}.md"
    json_path = OUT_DIR / f"verify_{stamp}.json"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render(records), encoding="utf-8")
    print(f"\nSaved: {md_path.name}  &  {json_path.name}")


def _render(records: list[dict]) -> str:
    """Render evidence per claim — a human still makes the true/false call."""
    lines = [f"# Claim verification — {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             "", "Live web evidence for the winning dialectic's load-bearing claims. "
             "The summary + sources are shown; the true/false judgement is human.", ""]
    for i, r in enumerate(records, 1):
        lines += [f"## {i}. {r['claim']}", "",
                  f"**Query:** `{r['query']}`", "",
                  f"**Evidence summary:** {r['summary'] or '(no summary returned)'}", ""]
        if r["findings"]:
            lines.append("**Sources:**")
            for f in r["findings"]:
                lines.append(f"- [{f['title'][:80]}]({f['url']}) "
                             f"(score {f['score']:.2f}) — {f['snippet'][:200]}")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
