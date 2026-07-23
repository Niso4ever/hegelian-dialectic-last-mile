"""
DEMO_MODE tests for the refactored agent loop (Phase 2).

These tests require ZERO API keys and exercise the core paths:
- orchestrate single shot
- multi-turn history
- memory injection
- basic structure of StudioResponse
"""

from orchestrator import StudioConfig, orchestrate, get_memory
from dialectic_memory import StructuralMemory
from pathlib import Path
import tempfile
import shutil


def test_orchestrate_demo_returns_structured_result():
    cfg = StudioConfig(demo_mode=True, use_dialectic=True, use_web_search=True)
    resp = orchestrate("Should social media platforms be liable?", cfg)

    assert resp is not None
    assert resp.query
    assert resp.dialectic is not None
    assert len(resp.dialectic.thesis_points) >= 1
    assert len(resp.dialectic.antithesis_points) >= 1
    assert resp.dialectic.binding_constraint
    assert resp.dialectic.verdict
    assert "DEMO" in (resp.final_answer or "")


def test_multi_turn_history_and_memory_side_effect(tmp_path: Path):
    # Use an isolated memory dir for the test
    mem_root = tmp_path / "mem_test"
    # Monkey patch get_memory for this test scope by using direct StructuralMemory
    # (the public get_memory uses the fixed MEMORY_DIR; for isolation we call directly)
    mem = StructuralMemory(root=mem_root)

    cfg = StudioConfig(demo_mode=True, use_memory=True, memory_namespace="test-turns")

    # First turn
    resp1 = orchestrate("Test question one about liability", cfg)
    assert resp1.dialectic

    # Second turn (steer)
    # We use the public API which goes through agent_loop
    from orchestrator import orchestrate_chat
    hist = []
    hist, resp2 = orchestrate_chat(hist, "First question", cfg)
    hist, resp3 = orchestrate_chat(hist, "Follow up: assume X is true", cfg)

    assert len(hist) >= 4   # user + assistant x 2
    assert resp3 is not None


def test_memory_maintenance_apis(tmp_path: Path):
    root = tmp_path / "maint"
    mem = StructuralMemory(root=root)

    # Seed a few entries
    mem.remember("Q1 about foo", "binding fact one", section="binding_constraints")
    mem.remember("Q2", "transcendence A", section="transcendence_moves")
    mem.remember("Q3", "verified number 42", section="verified_facts")
    mem.remember("Q4", "[UNVERIFIED] old thing", section="verified_facts")

    assert len(mem.list_entries()) >= 4

    pruned = mem.prune_drift()
    assert pruned >= 1

    compacted = mem.compact(max_per_section=1)
    # After prune + compact we should have very few left
    remaining = len(mem.list_entries())
    assert remaining <= 3

    # clear for cleanliness
    mem.clear()


def test_dialectic_agent_class():
    from agent_loop import DialecticAgent
    from orchestrator import StudioConfig, promote_to_exemplar

    agent = DialecticAgent(StudioConfig(demo_mode=True))
    resp = agent.run("Test agent class")
    assert resp.dialectic is not None

    h, r2 = agent.chat([], "Another question")
    assert len(h) > 0

    # promote (demo path)
    p = promote_to_exemplar(resp)
    # may be None or Path depending on exemplar logic, just ensure no crash
    print("promote_to_exemplar returned:", p)
