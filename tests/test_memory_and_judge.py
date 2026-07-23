"""
Basic tests for structural memory (Phase 2 enhancements) and judge path in demo mode.
"""

from dialectic_memory import StructuralMemory, slugify
from orchestrator import StudioConfig, judge_dialectics, DialecticResult, Point
from pathlib import Path


def test_slugify_is_stable():
    assert slugify("Should social media be liable?") == "social-media-liable"
    assert slugify("  Multiple   Spaces  and Punct!") == "multiple-spaces-punct"


def test_structural_memory_roundtrip(tmp_path: Path):
    mem = StructuralMemory(root=tmp_path / "tmem")
    mem.remember("Q about data center", "The binding constraint is BIS license", section="binding_constraints")
    mem.remember("Q about data center", "Use Delaware SPV + 51% US control", section="transcendence_moves")

    entries = mem.all_entries()
    assert len(entries) == 2

    block = mem.recall("data center in Egypt")
    assert "binding_constraints" in block.lower() or "transcendence" in block.lower()

    mem.clear()


def test_judge_demo_path():
    cfg = StudioConfig(demo_mode=True)
    # Minimal valid DialecticResult (many fields have defaults or are optional in practice)
    d1 = DialecticResult(
        question="x", thesis="T", antithesis="A",
        contradiction="C", synthesis="S",
        binding_constraint="BC1", verdict="GO", answer="A1"
    )
    d1.thesis_points = [Point(id="T1", text="t1")]
    d1.antithesis_points = [Point(id="A1", text="a1")]

    d2 = DialecticResult(
        question="x", thesis="T2", antithesis="A2",
        contradiction="C2", synthesis="S2",
        binding_constraint="BC2", verdict="NO", answer="A2"
    )
    d2.thesis_points = [Point(id="T1", text="t1")]
    d2.antithesis_points = [Point(id="A1", text="a1")]

    report = judge_dialectics("x", ["lens1", "lens2"], [d1, d2], cfg)
    assert report.k == 2
    assert report.winner_idx in (0, 1)
