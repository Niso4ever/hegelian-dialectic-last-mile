"""
Last Mile — Structural Memory (Claude-style, file-based)
========================================================
Anthropic memory best-practice, mirrored on how Claude Code's own memory works:

  memory/
    MEMORY.md            ← index: one line per insight (loaded every session)
    mem_<slug>.md        ← ONE distilled insight per file, with frontmatter

Each converged dialectic leaves behind a reusable *transcendence pattern* — not
a transcript. On a new question we `recall()` the most relevant entries and
inject them into Opus's system prompt; after answering we `remember()` the new
synthesis. Deterministic (no LLM), so it works in DEMO_MODE at zero cost.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

# ──────────────────────────────────────────────────────────────────────────
# Structured sections (Claude-style structural memory, mapped from
# continual-learning-bench's `icl_structured_memory` onto the dialectic domain).
# ──────────────────────────────────────────────────────────────────────────
MEMORY_SECTIONS: list[str] = [
    "binding_constraints",   # recurring deal-killers / veto gates for this topic
    "verified_facts",        # current facts grounded via web_search (tiers, numbers, dates)
    "transcendence_moves",   # reusable aufhebung / synthesis moves that resolved a tension
    "drift_log",             # facts that went stale / were superseded → re-verify
]
DEFAULT_SECTION = "transcendence_moves"

# Sections whose facts are time-sensitive — a drift note flags them [UNVERIFIED].
_VOLATILE_SECTIONS = ["verified_facts"]

# Words too common to be useful for relevance matching.
_STOPWORDS = frozenset(
    "the a an and or but of to in on for is are be can should would could we "
    "you it this that with without how what why when who whom which as at by "
    "do does did not no yes if then than into about over under more most".split()
)


class MemoryEntry(BaseModel):
    """One distilled, reusable dialectic insight persisted to its own file."""

    name: str = Field(description="Short kebab-case slug; also the filename stem")
    section: str = Field(default=DEFAULT_SECTION,
                         description="Which structured section this fact belongs to")
    description: str = Field(description="One-line summary used during recall")
    domain: str = Field(description="Topic domain keywords, space-separated")
    question: str = Field(description="The original question that produced it")
    pattern: str = Field(description="The fact / transcendence move to reuse")
    created: str = Field(description="UTC ISO timestamp the entry was written")


def slugify(text: str, max_len: int = 48) -> str:
    """Turn free text into a stable kebab-case slug (filename / namespace safe)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    keep = [w for w in words if w not in _STOPWORDS] or words
    return "-".join(keep)[:max_len].strip("-") or "insight"


def _tokens(text: str) -> set[str]:
    """Content words of a string, for overlap-based relevance scoring."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS}


@dataclass
class StructuralMemory:
    """File-based structural memory rooted at a `memory/` directory.

    Args:
        root: The memory directory (created on first write).
    """

    root: Path

    @property
    def index_path(self) -> Path:
        """Path to the MEMORY.md index file."""
        return self.root / "MEMORY.md"

    def _entry_files(self) -> list[Path]:
        """All per-insight memory files, newest filesystem order aside."""
        return sorted(self.root.glob("mem_*.md")) if self.root.exists() else []

    def _parse(self, path: Path) -> Optional[MemoryEntry]:
        """Parse a memory file's frontmatter + body into a MemoryEntry."""
        text = path.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
        if not m:
            return None
        meta = dict(re.findall(r"^(\w+):\s*(.*)$", m.group(1), re.MULTILINE))
        return MemoryEntry(
            name=meta.get("name", path.stem),
            section=meta.get("section", DEFAULT_SECTION),
            description=meta.get("description", ""),
            domain=meta.get("domain", ""),
            question=meta.get("question", ""),
            pattern=m.group(2).strip(),
            created=meta.get("created", ""),
        )

    def all_entries(self) -> list[MemoryEntry]:
        """Every stored insight (skips unparseable files)."""
        out = [self._parse(p) for p in self._entry_files()]
        return [e for e in out if e is not None]

    def recall(self, question: str, k: int = 4) -> str:
        """Return the top-k relevant facts, grouped by section, for the system prompt.

        Ranks stored facts by content-word overlap with the question
        (domain + question + the fact itself), takes the top-k, then groups them
        under their structured sections — the Claude structural-memory block that
        gets injected before Opus answers. Empty string when nothing is relevant.

        Args:
            question: The new user question to find precedent for.
            k: Maximum number of facts to inject across all sections.

        Returns:
            A formatted, sectioned memory block, or "" if nothing is worth recalling.
        """
        entries = self.all_entries()
        if not entries:
            return ""
        q = _tokens(question)
        relevance = lambda e: len(q & (_tokens(e.domain) | _tokens(e.question) | _tokens(e.pattern)))
        ranked = sorted(entries, key=relevance, reverse=True)
        hits = [e for e in ranked if relevance(e)][:k]
        if not hits:
            return ""
        by_section: dict[str, list[MemoryEntry]] = {}
        for e in hits:
            by_section.setdefault(e.section, []).append(e)
        lines = ["## Relevant structural memory (your past dialectics on this topic)"]
        for section in MEMORY_SECTIONS:
            es = by_section.get(section)
            if not es:
                continue
            lines.append(f"\n[{section.upper()}]")
            for e in es:
                lines.append(f"  • {e.pattern}  _(from: {e.question[:60]})_")
        lines.append(
            "\nReuse verified facts and transcendence moves where they fit; RE-VERIFY "
            "anything marked [UNVERIFIED]; do not repeat a framing you have already superseded."
        )
        return "\n".join(lines)

    def remember(self, question: str, pattern: str, domain: str = "",
                 section: str = DEFAULT_SECTION) -> Optional[Path]:
        """Persist one fact as its own file and refresh the MEMORY.md index.

        Deduplicates by (section, question slug): re-asking a question updates its
        fact in that section in place rather than creating a near-duplicate. Each
        section keeps its own file per question, so a single dialectic can leave a
        binding-constraint fact AND a transcendence move without colliding.

        Args:
            question: The question that produced the fact.
            pattern: The reusable fact / synthesis move to store.
            domain: Optional extra domain keywords to aid future recall.
            section: One of MEMORY_SECTIONS; unknown values fall back to the default.

        Returns:
            The written file path, or None if there was nothing to store.
        """
        pattern = (pattern or "").strip()
        if not pattern:
            return None
        if section not in MEMORY_SECTIONS:
            section = DEFAULT_SECTION
        self.root.mkdir(parents=True, exist_ok=True)
        slug = slugify(question)
        name = f"{section}__{slug}"
        entry = MemoryEntry(
            name=name,
            section=section,
            description=question.strip()[:100],
            domain=(domain or question).strip(),
            question=question.strip(),
            pattern=pattern,
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        path = self.root / f"mem_{name}.md"
        path.write_text(
            "---\n"
            f"name: {entry.name}\n"
            f"section: {entry.section}\n"
            f"description: {entry.description}\n"
            f"domain: {entry.domain}\n"
            f"question: {entry.question}\n"
            f"created: {entry.created}\n"
            "type: dialectic-insight\n"
            "---\n\n"
            f"{entry.pattern}\n",
            encoding="utf-8",
        )
        self._rewrite_index()
        return path

    def mark_drift(self, sections: Optional[list[str]] = None) -> int:
        """Prefix every fact in the given (volatile) sections with [UNVERIFIED].

        Called when a drift note lands — the time-sensitive facts may now be stale,
        so we force Opus to re-verify before reusing them (the bench's drift rule).

        Args:
            sections: Sections to flag; defaults to the volatile ones (verified_facts).

        Returns:
            The number of fact files updated.
        """
        sections = sections or _VOLATILE_SECTIONS
        updated = 0
        for e in self.all_entries():
            if e.section not in sections or e.pattern.startswith("[UNVERIFIED]"):
                continue
            self.remember(question=e.question, pattern=f"[UNVERIFIED] {e.pattern}",
                          domain=e.domain, section=e.section)
            updated += 1
        return updated

    def _rewrite_index(self) -> None:
        """Regenerate MEMORY.md from the current entry files, grouped by section."""
        entries = self.all_entries()
        by_section: dict[str, list[MemoryEntry]] = {}
        for e in entries:
            by_section.setdefault(e.section, []).append(e)
        lines = ["# Dialectic Memory Index", ""]
        for section in MEMORY_SECTIONS:
            es = by_section.get(section)
            if not es:
                continue
            lines.append(f"## {section}")
            for e in es:
                lines.append(f"- [{e.description}](mem_{e.name}.md) — {e.pattern[:80]}")
            lines.append("")
        self.index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def index_markdown(self) -> str:
        """Return MEMORY.md content for display (or a placeholder)."""
        if self.index_path.exists():
            return self.index_path.read_text(encoding="utf-8")
        return "_Memory is empty — answer a question to seed it._"

    def clear(self) -> int:
        """Delete all memory files. Returns the number of entries removed."""
        files = self._entry_files()
        for p in files:
            p.unlink()
        if self.index_path.exists():
            self.index_path.unlink()
        if self.root.exists() and not any(self.root.iterdir()):
            self.root.rmdir()
        return len(files)

    # ──────────────────────────────────────────────────────────────────────
    # Phase 2 maintenance APIs
    # ──────────────────────────────────────────────────────────────────────
    def list_entries(self, section: Optional[str] = None) -> list[MemoryEntry]:
        """List entries, optionally filtered by section."""
        entries = self.all_entries()
        if section:
            entries = [e for e in entries if e.section == section]
        return entries

    def compact(self, max_per_section: int = 12) -> int:
        """Keep only the most recent N entries per section. Returns removed count."""
        removed = 0
        by_section: dict[str, list[tuple[Path, MemoryEntry]]] = {}
        for p in self._entry_files():
            e = self._parse(p)
            if e:
                by_section.setdefault(e.section, []).append((p, e))
        for sec, items in by_section.items():
            # sort by created desc (newest first)
            items.sort(key=lambda x: x[1].created or "", reverse=True)
            for p, _ in items[max_per_section:]:
                p.unlink()
                removed += 1
        if removed:
            self._rewrite_index()
        return removed

    def prune_drift(self) -> int:
        """Remove entries that are marked [UNVERIFIED] (they have been superseded).
        Returns number removed."""
        removed = 0
        for p in self._entry_files():
            e = self._parse(p)
            if e and e.pattern.startswith("[UNVERIFIED]"):
                p.unlink()
                removed += 1
        if removed:
            self._rewrite_index()
        return removed

    def export_as_exemplar(self, exemplar_bank, question: str) -> Optional[Path]:
        """Find the best 'transcendence_moves' entry for the question and promote it
        to the global ExemplarBank. Returns the exemplar path or None."""
        for e in self.all_entries():
            if e.section == "transcendence_moves" and question.lower() in (e.question or "").lower():
                try:
                    return exemplar_bank.add(e.question, {"synthesis": e.pattern})
                except Exception:
                    return None
        return None


@dataclass
class ExemplarBank:
    """A GLOBAL bank of curated, high-quality dialectics used as few-shot exemplars.

    Unlike StructuralMemory (per-topic synthesis *patterns*), an exemplar is a full
    dialectic the user promoted as "this is the standard." It teaches format and rigour
    — name a binding constraint, give a verdict, stay concrete — which applies across
    every topic, so the bank is a single shared directory. Stored as plain dicts to keep
    this module free of any dependency on the orchestrator's Pydantic models.

    Args:
        root: The exemplars directory (created on first promotion).
    """

    root: Path

    def _files(self) -> list[Path]:
        """All exemplar files."""
        return sorted(self.root.glob("ex_*.json")) if self.root.exists() else []

    def add(self, question: str, dialectic: dict) -> Path:
        """Promote one dialectic (as a dict) into the bank, keyed by question slug."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"ex_{slugify(question)}.json"
        payload = {
            "question": question.strip(),
            "promoted": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dialectic": dialectic,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def all(self) -> list[dict]:
        """Every stored exemplar payload (skips unreadable files)."""
        out: list[dict] = []
        for p in self._files():
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        return out

    def count(self) -> int:
        """Number of exemplars in the bank."""
        return len(self._files())

    def titles(self) -> list[str]:
        """Short titles of stored exemplars, for display."""
        return [e.get("question", "")[:70] for e in self.all()]

    def remove(self, question: str) -> bool:
        """Delete one exemplar by its question; returns True if it existed."""
        path = self.root / f"ex_{slugify(question)}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def clear(self) -> int:
        """Delete all exemplars. Returns the number removed."""
        files = self._files()
        for p in files:
            p.unlink()
        if self.root.exists() and not any(self.root.iterdir()):
            self.root.rmdir()
        return len(files)

    def format_for_prompt(self, question: str = "", k: int = 1) -> str:
        """Return the top-k exemplars formatted as a few-shot block for the prompt.

        Ranks by question word-overlap (a same-domain exemplar helps most), falling
        back to recency. Each field is trimmed so the block stays prompt-cache friendly.

        Args:
            question: The current question, used to pick the most relevant exemplar(s).
            k: How many exemplars to inject.

        Returns:
            A formatted exemplar block, or "" if the bank is empty.
        """
        bank = self.all()
        if not bank:
            return ""
        q = _tokens(question)
        ranked = sorted(bank, key=lambda e: len(q & _tokens(e.get("question", ""))),
                        reverse=True)
        picked = ranked[: max(1, k)]

        def fld(d: dict, key: str, cap: int = 600) -> str:
            return str(d.get(key, "")).strip()[:cap]

        blocks = []
        for e in picked:
            d = e.get("dialectic", {})
            blocks.append(
                f"Q: {e.get('question', '')}\n"
                f"Binding constraint: {fld(d, 'binding_constraint')}\n"
                f"Verdict: {fld(d, 'verdict')}\n"
                f"Thesis: {fld(d, 'thesis')}\n"
                f"Antithesis: {fld(d, 'antithesis')}\n"
                f"Contradiction: {fld(d, 'contradiction')}\n"
                f"Synthesis: {fld(d, 'synthesis')}\n"
                f"Answer: {fld(d, 'answer')}"
            )
        return (
            "## Exemplar of an excellent dialectic — match this rigour, concreteness, "
            "and decision-grade verdict (do not copy its content; copy its quality):\n\n"
            + "\n\n---\n\n".join(blocks)
        )
