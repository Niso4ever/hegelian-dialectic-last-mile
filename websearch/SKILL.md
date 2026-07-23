---
name: websearch
description: "Search the web for real-time AI/tech information to support curriculum research, framework comparisons, and staying current on agentic patterns. Use when you need up-to-date docs, package versions, framework comparisons, or any question whose answer may have changed since the model's training cutoff."
---

# Web Search Skill

Powered by Tavily — a search API built specifically for LLMs and agentic workflows.

## When to Use

- Looking up current library versions or API changes (e.g., "latest anthropic SDK version")
- Comparing frameworks that evolve fast (CrewAI vs LangGraph vs AutoGen in 2026)
- Finding official docs for a pattern seen in a lesson template
- Researching a concept before it existed in training data
- Any question where the answer depends on what is true *now*, not at training cutoff

## Prerequisites

`TAVILY_API_KEY` must be set. Add to `~/.claude/settings.json`:
```json
{
  "env": {
    "TAVILY_API_KEY": "tvly-your-api-key-here"
  }
}
```

```bash
pip install tavily-python python-dotenv
```

## Quick Start

```bash
# Basic search
python scripts/websearch.py "anthropic SDK tool use 2026"

# Advanced — trusted domains only, save to file
python scripts/websearch.py "MCP protocol specification" \
  --depth advanced \
  --domains "docs.anthropic.com,github.com" \
  --output ./reports/mcp_research.json

# Recent news only
python scripts/websearch.py "crewai deprecation" --time-range week

# Multi-hop: iterative search that builds context across hops
python scripts/websearch.py "DSPy optimizer patterns" --multi-hop --hops 3
```

## CLI Reference

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `query` | — | Required | Search query (keep concise — a few keywords) |
| `--depth` | `-d` | `advanced` | `basic`, `advanced` (best quality), `fast` (low latency only) |
| `--max-results` | `-n` | `5` | Results to return (1–20) |
| `--domains` | — | None | Comma-separated domains to include (e.g., `arxiv.org,github.com`) |
| `--exclude-domains` | — | None | Comma-separated domains to exclude |
| `--time-range` | `-t` | None | `day`, `week`, `month`, `year` |
| `--multi-hop` | — | False | Run iterative multi-hop search |
| `--hops` | — | `2` | Number of search hops (requires `--multi-hop`) |
| `--output` | `-o` | stdout | Save JSON results to file |
| `--quiet` | `-q` | False | Suppress progress output |

## Output Format

```json
{
  "meta": {
    "query": "original query",
    "depth": "advanced",
    "searched_at": "2026-05-30T14:00:00Z",
    "result_count": 5
  },
  "summary": "AI-generated answer if available",
  "results": [
    {
      "title": "Page title",
      "url": "https://...",
      "content": "Extracted snippet",
      "score": 0.92
    }
  ]
}
```

## Query Writing Rules

- **Short beats long:** `"anthropic SDK tool use 2026"` > full sentences
- **Break compound questions:** run two searches, not one
- **Use `--time-range week`** for model releases, framework updates, MCP changes
- **Pin `--domains`** for official answers: `docs.anthropic.com`, `github.com`, `arxiv.org`

## Architect's Question

> "Is the answer to this question the same as it was 6 months ago?"
>
> If yes — use the model's knowledge. If no — use this skill.

## Reference

Full Tavily API docs: `../../../10-Tavily/tavily-cookbook/.claude/skills/tavily-api/`
- Search parameters + post-filtering: `references/search.md`
- Content extraction from URLs: `references/extract.md`
- Crawling entire docs sites: `references/crawl.md`
- Out-of-the-box research agent: `references/research.md`
