#!/usr/bin/env python3
"""
Web Search Script — AI Architect Curriculum
============================================
Search the web using Tavily for real-time AI/tech information.
Supports single-query and multi-hop iterative search modes.

Usage:
    python websearch.py "anthropic SDK tool use 2026"
    python websearch.py "MCP protocol" --depth advanced --domains "docs.anthropic.com"
    python websearch.py "DSPy optimizer" --multi-hop --hops 3
    python websearch.py "crewai deprecation" --time-range week --output ./report.json
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    from tavily import TavilyClient
except ImportError:
    print("Error: tavily-python not installed. Run: pip install tavily-python")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parents[3]


# ──────────────────────────────────────────────
# CORE SEARCH
# ──────────────────────────────────────────────

def run_search(
    query: str,
    depth: str = "advanced",
    max_results: int = 5,
    include_domains: Optional[list[str]] = None,
    exclude_domains: Optional[list[str]] = None,
    time_range: Optional[str] = None,
    quiet: bool = False,
) -> dict:
    """Execute a single Tavily search and return structured results.

    Args:
        query: Search query string (concise keywords work best).
        depth: Search depth — 'basic', 'advanced' (best quality), or 'fast' (low latency).
        max_results: Number of results to return (1–20).
        include_domains: Only return results from these domains.
        exclude_domains: Never return results from these domains.
        time_range: Limit recency — 'day', 'week', 'month', or 'year'.
        quiet: Suppress progress output.

    Returns:
        Dict with 'meta', 'summary', and 'results' keys.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        print("Error: TAVILY_API_KEY not set. Add it to ~/.claude/settings.json or .env")
        sys.exit(1)

    client = TavilyClient(api_key=api_key)

    if not quiet:
        print(f"Searching: {query}")
        if include_domains:
            print(f"Domains:   {', '.join(include_domains)}")
        if time_range:
            print(f"Range:     {time_range}")
        print()

    params: dict = {
        "query": query,
        "search_depth": depth,
        "max_results": max_results,
        "include_answer": True,
    }
    if include_domains:
        params["include_domains"] = include_domains
    if exclude_domains:
        params["exclude_domains"] = exclude_domains
    if time_range:
        params["time_range"] = time_range

    response = client.search(**params)

    # Post-filter: keep only results with score > 0.5, sorted best-first
    raw = response.get("results", [])
    filtered = sorted(
        [r for r in raw if r.get("score", 0) > 0.5],
        key=lambda r: r["score"],
        reverse=True,
    )

    return {
        "meta": {
            "query": query,
            "depth": depth,
            "searched_at": datetime.now(timezone.utc).isoformat(),
            "result_count": len(filtered),
        },
        "summary": response.get("answer", ""),
        "results": [
            {
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "content": r.get("content", ""),
                "score":   round(r.get("score", 0), 3),
            }
            for r in filtered
        ],
    }


# ──────────────────────────────────────────────
# MULTI-HOP SEARCH
# ──────────────────────────────────────────────

def _refine_query(original: str, context: list[str]) -> str:
    """Generate a follow-up query based on what previous hops found.

    Uses a simple heuristic: append 'details', 'examples', 'implementation'
    to vary the search angle across hops.
    """
    angle = ["details and examples", "practical implementation", "best practices and pitfalls"]
    hop_index = min(len(context), len(angle) - 1)
    return f"{original} {angle[hop_index]}"


def run_multi_hop(
    query: str,
    hops: int = 2,
    depth: str = "advanced",
    max_results: int = 3,
    include_domains: Optional[list[str]] = None,
    time_range: Optional[str] = None,
    quiet: bool = False,
) -> dict:
    """Run iterative multi-hop search — each hop refines based on prior results.

    Implements the pattern from the archived 27-Dialectic_Deployment/dialectic_modules.py:
    each hop generates a follow-up query from accumulated context.

    Args:
        query: Original search query.
        hops: Number of search iterations (2–4 recommended).
        depth: Tavily search depth per hop.
        max_results: Results per hop.
        include_domains: Optional domain filter applied to all hops.
        time_range: Optional recency filter applied to all hops.
        quiet: Suppress progress output.

    Returns:
        Dict with 'meta', 'hops' (list of per-hop results), and 'all_results'.
    """
    all_results: list[dict] = []
    hop_outputs: list[dict] = []
    context: list[str] = []

    for i in range(hops):
        hop_query = query if i == 0 else _refine_query(query, context)

        if not quiet:
            print(f"Hop {i + 1}/{hops}: {hop_query}")

        hop_result = run_search(
            query=hop_query,
            depth=depth,
            max_results=max_results,
            include_domains=include_domains,
            time_range=time_range,
            quiet=True,
        )

        hop_outputs.append({"hop": i + 1, "query": hop_query, **hop_result})

        # Accumulate context for next hop
        if hop_result.get("summary"):
            context.append(hop_result["summary"])
        for r in hop_result.get("results", []):
            context.append(r.get("content", ""))

        # Deduplicate results by URL across hops
        seen_urls = {r["url"] for r in all_results}
        for r in hop_result.get("results", []):
            if r["url"] not in seen_urls:
                all_results.append(r)
                seen_urls.add(r["url"])

    # Re-sort combined results by score
    all_results = sorted(all_results, key=lambda r: r["score"], reverse=True)

    return {
        "meta": {
            "query": query,
            "hops": hops,
            "depth": depth,
            "searched_at": datetime.now(timezone.utc).isoformat(),
            "total_unique_results": len(all_results),
        },
        "hops": hop_outputs,
        "all_results": all_results,
    }


# ──────────────────────────────────────────────
# OUTPUT
# ──────────────────────────────────────────────

def print_results(data: dict, multi_hop: bool = False) -> None:
    """Print results to stdout in a readable format."""
    meta = data.get("meta", {})
    print(f"Query:   {meta.get('query', '')}")
    print(f"Time:    {meta.get('searched_at', '')}")
    print()

    if not multi_hop and data.get("summary"):
        print(f"Summary: {data['summary']}")
        print()

    results = data.get("all_results" if multi_hop else "results", [])
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r['title']} (score: {r['score']})")
        print(f"    {r['url']}")
        print(f"    {r['content'][:200]}...")
        print()

    print(f"Found {len(results)} result(s)")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search the web using Tavily for real-time AI/tech information",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python websearch.py "anthropic SDK tool use 2026"
  python websearch.py "MCP protocol" --domains "docs.anthropic.com,github.com"
  python websearch.py "crewai deprecation" --time-range week
  python websearch.py "DSPy optimizer" --multi-hop --hops 3
  python websearch.py "agentic patterns" --output ./reports/result.json
        """,
    )

    parser.add_argument("query", help="Search query (concise keywords work best)")

    parser.add_argument(
        "--depth", "-d",
        choices=["basic", "advanced", "fast"],
        default="advanced",
        help="Search depth (default: advanced — best quality)",
    )
    parser.add_argument(
        "--max-results", "-n",
        type=int,
        default=5,
        metavar="N",
        help="Number of results to return (default: 5)",
    )
    parser.add_argument(
        "--domains",
        help="Comma-separated domains to include (e.g., 'arxiv.org,github.com')",
    )
    parser.add_argument(
        "--exclude-domains",
        help="Comma-separated domains to exclude",
    )
    parser.add_argument(
        "--time-range", "-t",
        choices=["day", "week", "month", "year"],
        help="Limit results to this recency window",
    )
    parser.add_argument(
        "--multi-hop",
        action="store_true",
        help="Run iterative multi-hop search for richer context",
    )
    parser.add_argument(
        "--hops",
        type=int,
        default=2,
        help="Number of search hops when using --multi-hop (default: 2)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Save results as JSON to this file path",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    include_domains = [d.strip() for d in args.domains.split(",")] if args.domains else None
    exclude_domains = [d.strip() for d in args.exclude_domains.split(",")] if args.exclude_domains else None

    try:
        if args.multi_hop:
            data = run_multi_hop(
                query=args.query,
                hops=args.hops,
                depth=args.depth,
                max_results=min(args.max_results, 5),
                include_domains=include_domains,
                time_range=args.time_range,
                quiet=args.quiet,
            )
        else:
            data = run_search(
                query=args.query,
                depth=args.depth,
                max_results=args.max_results,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                time_range=args.time_range,
                quiet=args.quiet,
            )

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            if not args.quiet:
                print(f"Saved to {args.output}")
        else:
            if not args.quiet:
                print_results(data, multi_hop=args.multi_hop)
            else:
                print(json.dumps(data, indent=2, ensure_ascii=False))

    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
