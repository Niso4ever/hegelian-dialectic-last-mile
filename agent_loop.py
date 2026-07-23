"""
agent_loop.py
=============
Core agent execution loops for the Dialectic Studio.

Contains:
- Demo and live Opus tool-use loops (_demo_chat, _live_chat)
- Ensemble runner
- Public entry points: orchestrate_chat, orchestrate
- Supporting message / cache / history / persistence helpers

This module is intentionally separated from orchestrator.py so that
contracts, tool schemas, and demo data stay in one place while the
complex multi-turn agent control flow lives here.

Imports from orchestrator the models, config, tool builders, web_search,
and demo stubs. This keeps a clean boundary.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# NOTE: We deliberately do NOT do top-level "from orchestrator import ..." here
# to avoid circular import when orchestrator imports names from us.
# All cross imports are done lazily inside the functions that need them.

def _user_turn(text: str) -> dict:
    """Build a plain user message (no cache breakpoint)."""
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _apply_cache_breakpoints(messages: list[dict]) -> None:
    """Keep the conversation under Anthropic's 4-breakpoint cap."""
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
    """Build the system blocks: base prompt + optional lens + exemplars + memory."""
    from orchestrator import (  # lazy to break cycle
        SYSTEM_PROMPT, DEALSCREEN_SYSTEM, GENERAL_SYSTEM, get_exemplars,
    )
    from dialectic_memory import MEMORY_SECTIONS

    if config.general_screen:
        base = GENERAL_SYSTEM
    elif config.deal_screen:
        base = DEALSCREEN_SYSTEM
    else:
        base = SYSTEM_PROMPT

    extras: list[str] = []
    if extra_system:
        extras.append(extra_system)

    if config.use_exemplars and not config.deal_screen and not config.general_screen:
        ex = get_exemplars().format_for_prompt(question, k=config.exemplar_k)
        if ex:
            extras.append(ex)

    if config.use_memory:
        # get_memory is defined in orchestrator; import locally
        from orchestrator import get_memory as _get_memory
        recalled = _get_memory(config.memory_namespace).recall(question)
        if recalled:
            extras.append(recalled)

    text = base if not extras else base + "\n\n" + "\n\n".join(extras)
    block: dict = {"type": "text", "text": text}
    if config.cache:
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


# Model capability predicates (moved here for the live loop)
def _model_deprecates_temperature(model: str) -> bool:
    return model.startswith(("claude-opus-4-7", "claude-opus-4-8"))


def _model_supports_adaptive_thinking(model: str) -> bool:
    return model.startswith(
        ("claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-4-6")
    )


def _model_supports_effort(model: str) -> bool:
    return model.startswith(
        ("claude-opus-4-5", "claude-opus-4-6", "claude-opus-4-7",
         "claude-opus-4-8", "claude-sonnet-4-6")
    )


# ──────────────────────────────────────────────────────────────────────────
# Demo chat (self-contained, no network)
# ──────────────────────────────────────────────────────────────────────────
def _demo_chat(
    history: list[dict], user_input: str, config: StudioConfig
) -> tuple[list[dict], "StudioResponse"]:
    """Mimic the Opus loop with canned output; supports follow-up steering."""
    is_followup = len(history) > 0

    from orchestrator import (
        ToolCall, StudioResponse,
        get_memory, append_history, append_response,
        _persist_dialectic_memory,
    )
    calls: list[ToolCall] = []
    dia = None
    ds = None
    gen = None
    srch = None

    # Lazy import the demo data builders (they live in orchestrator)
    from orchestrator import (
        _demo_generalscreen, _demo_dealscreen, _demo_dialectic, _demo_web_search,
    )

    if not is_followup:
        if config.general_screen:
            gen = _demo_generalscreen(user_input)
            calls.append(ToolCall(name="emit_generalscreen",
                                  arguments={"conclusion": gen.conclusion.value},
                                  result_preview=gen.binding_constraint[:160]))
        elif config.deal_screen:
            ds = _demo_dealscreen(user_input)
            calls.append(ToolCall(name="emit_dealscreen",
                                  arguments={"conclusion": ds.conclusion.value},
                                  result_preview=ds.binding_constraint[:160]))
        elif config.use_dialectic:
            dia = _demo_dialectic(user_input)
            calls.append(ToolCall(name="emit_dialectic",
                                  arguments={"verdict": dia.verdict[:80]},
                                  result_preview=dia.synthesis[:160]))
        if config.use_web_search:
            srch = _demo_web_search(user_input)
            calls.append(ToolCall(name="web_search",
                                  arguments={"query": user_input},
                                  result_preview=srch.summary[:160]))
        final = (
            f"**[DEMO MODE — no API calls]**\n\nOn *“{user_input}”*, the tension is real. "
            + (f"The dialectic surfaces a thesis ({dia.thesis[:80]}…) resolved as: "
               f"{dia.synthesis}" if dia else "")
            + (f"\n\nCurrent evidence ({srch.summary[:110]}…) supports a "
               "context-dependent stance." if srch else "")
            + "\n\n*Untick DEMO MODE for a real run.*"
        )
    else:
        final = (
            f"**[DEMO MODE · follow-up]** Re-reading the prior answer with your "
            f"steer — *“{user_input}”* — I'd revise the conclusion to honour that "
            "constraint while keeping the earlier reasoning intact. "
            "*(Untick DEMO MODE for a real revision.)*"
        )

    if config.use_memory and not is_followup:
        from orchestrator import get_memory
        recalled = get_memory(config.memory_namespace).recall(user_input)
        if recalled:
            final += f"\n\n---\n*Recalled from structural memory:*\n{recalled}"

    history = history + [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": final},
    ]
    demo_reasoning = (
        "[DEMO ReAct trace] Thought: the question turns on a current fact, so I'd "
        "web_search first (pinning an authoritative domain).\nObservation: evidence "
        "points to a context-dependent answer.\nThought: the binding constraint is the "
        "deal-killer; the synthesis must honour it, then I emit the structured dialectic."
        if (config.react_thinking and dia) else ""
    )
    response = StudioResponse(
        query=user_input, final_answer=final, reasoning=demo_reasoning, tool_calls=calls,
        dialectic=dia, search=srch, deal_screen=ds, general_screen=gen,
    )
    append_history("user", user_input, config)
    append_response(response, config)
    if config.use_memory and dia:
        _persist_dialectic_memory(
            get_memory(config.memory_namespace), user_input, dia,
            {"binding_constraints": dia.binding_constraint,
             "verified_facts": "[DEMO] Example grounded fact (a tier/number) confirmed 2026.",
             "transcendence_moves": dia.synthesis, "drift_log": ""},
        )
    return history, response


# ──────────────────────────────────────────────────────────────────────────
# Live chat (real Opus Messages API loop)
# ──────────────────────────────────────────────────────────────────────────
def _live_chat(
    history: list[dict], user_input: str, config: StudioConfig, extra_system: str = ""
) -> tuple[list[dict], StudioResponse]:
    """Real Anthropic Messages tool-use loop with caching, thinking, effort, bounds."""
    import anthropic

    # Lazy cross imports
    from orchestrator import (
        _anthropic_tools, _dispatch, _deescape_text, _persist_dialectic_memory,
        _normalize_emitted, append_history, append_response, get_memory, _load_env,
        WebSearchResult, ToolCall, StudioResponse,
        DialecticResult, DealScreen, GeneralScreen,
    )

    _load_env()
    from fi_tracing import setup_tracing, phase_span, add_event
    setup_tracing()  # no-op unless FI_TRACING=on in .env
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set — add it to Last Mile/.env")

    client = anthropic.Anthropic(api_key=api_key)
    tools = _anthropic_tools(config)
    system = _compose_system(config, user_input, extra_system)

    messages: list[dict] = list(history) + [_user_turn(user_input)]
    if config.cache:
        _apply_cache_breakpoints(messages)
    append_history("user", user_input, config)

    calls: list[ToolCall] = []
    dia: Optional[DialecticResult] = None
    ds: Optional[DealScreen] = None
    gen: Optional[GeneralScreen] = None
    srch: Optional[WebSearchResult] = None
    mem_writes: dict[str, str] = {}
    reasoning_parts: list[str] = []
    final_text = ""

    from orchestrator import MEMORY_SECTIONS  # for the mem write extraction

    if config.general_screen:
        emit_name = "emit_generalscreen"
    elif config.deal_screen:
        emit_name = "emit_dealscreen"
    else:
        emit_name = "emit_dialectic"
    expects_emit = config.general_screen or config.deal_screen or config.use_dialectic

    base_kwargs: dict = {
        "model": config.model,
        "max_tokens": config.max_tokens,
        "system": system,
        "tools": tools,
    }
    if not _model_deprecates_temperature(config.model):
        base_kwargs["temperature"] = config.temperature

    thinking_on = config.react_thinking and _model_supports_adaptive_thinking(config.model)
    if thinking_on:
        base_kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
    if _model_supports_effort(config.model):
        base_kwargs["output_config"] = {"effort": config.effort}

    MAX_ITERS, MAX_SEARCHES = 10, 5
    search_count = 0
    produced = False
    must_force = False

    for i in range(MAX_ITERS):
        kwargs = dict(base_kwargs)
        force_emit = expects_emit and not produced and (
            must_force or search_count >= MAX_SEARCHES or i >= MAX_ITERS - 2
        )
        if force_emit and not thinking_on:
            kwargs["tool_choice"] = {"type": "tool", "name": emit_name}

        resp = client.messages.create(messages=messages, **kwargs)
        messages.append({"role": "assistant", "content": resp.content})

        think_here = "".join(getattr(b, "thinking", "") for b in resp.content if b.type == "thinking")
        if think_here:
            reasoning_parts.append(think_here)
        text_here = "".join(b.text for b in resp.content if b.type == "text")
        if text_here:
            final_text = text_here

        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if not tool_uses:
            if expects_emit and not produced:
                messages.append({"role": "user", "content": [{"type": "text",
                    "text": f"Now call {emit_name} with the full structured output."}]})
                must_force = True
                continue
            break

        tool_results: list[dict] = []
        emitted = False
        for block in tool_uses:
            if block.name == emit_name:
                data = _normalize_emitted(dict(block.input))
                data.setdefault("question", user_input)
                try:
                    if config.general_screen:
                        gen = GeneralScreen(**data)
                        preview = {"conclusion": data.get("conclusion", "")}
                    elif config.deal_screen:
                        ds = DealScreen(**data)
                        preview = {"conclusion": data.get("conclusion", "")}
                    else:
                        dia = DialecticResult(**data)
                        mem_writes = {s: str(data.get(f"memory_{s}", "")).strip()
                                      for s in ["binding_constraints", "verified_facts",
                                                "transcendence_moves", "drift_log"]}
                        preview = {"verdict": data.get("verdict", "")[:80]}
                    payload = '{"status": "received"}'
                    emitted = True
                    produced = True
                except Exception as e:
                    payload = json.dumps({"error": str(e)})
                    preview = {"error": str(e)[:80]}
                calls.append(ToolCall(name=emit_name, arguments=preview, result_preview=payload[:300]))
                add_event(f"emit.{emit_name}", ok=emitted,
                          preview=json.dumps(preview)[:200])
            elif force_emit and thinking_on and block.name == "web_search":
                payload = json.dumps({"note": f"Search budget reached — call {emit_name} "
                                              "now with the full structured output."})
                calls.append(ToolCall(name=block.name, arguments=dict(block.input),
                                      result_preview=payload[:300]))
            else:
                with phase_span(f"tool.{block.name}", kind="TOOL") as _tspan:
                    payload, obj = _dispatch(block.name, dict(block.input), config)
                    if _tspan is not None:
                        _tspan.set_attribute("tool.result_chars", len(payload))
                calls.append(ToolCall(name=block.name, arguments=dict(block.input),
                                      result_preview=payload[:300]))
                if isinstance(obj, WebSearchResult):
                    srch = obj
                    search_count += 1
            tool_results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": payload}
            )
        messages.append({"role": "user", "content": tool_results})
        if emitted:
            break

    response = StudioResponse(
        query=user_input,
        final_answer=_deescape_text(final_text) or "(no answer produced)",
        reasoning=_deescape_text("\n\n".join(p for p in reasoning_parts if p.strip())),
        tool_calls=calls,
        dialectic=dia,
        search=srch,
        deal_screen=ds,
        general_screen=gen,
    )
    append_response(response, config)
    if config.use_memory:
        from orchestrator import get_memory as _gm
        mem = _gm(config.memory_namespace)
        if dia is not None:
            _persist_dialectic_memory(mem, user_input, dia, mem_writes)
        elif (screen := ds or gen) is not None:
            mem.remember(question=user_input, section="binding_constraints",
                         pattern=f"{screen.conclusion.value}: {screen.binding_constraint}")
        elif response.final_answer:
            mem.remember(question=user_input, pattern=response.final_answer)
    return messages, response


# ──────────────────────────────────────────────────────────────────────────
# Ensemble
# ──────────────────────────────────────────────────────────────────────────
def run_ensemble(
    history: list[dict], user_input: str, config: StudioConfig
) -> tuple[list[dict], StudioResponse]:
    """Generate K candidates with different lenses, judge, return winner."""
    from orchestrator import ENSEMBLE_LENSES, judge_dialectics, get_memory  # lazy
    from orchestrator import append_history, append_response

    k = max(2, min(config.ensemble_k, len(ENSEMBLE_LENSES)))
    lenses = ENSEMBLE_LENSES[:k]
    single = replace(config, ensemble=False, use_memory=False, save_history=False)

    from fi_tracing import phase_span, setup_tracing
    if not config.demo_mode:
        from orchestrator import _load_env
        _load_env()
        setup_tracing()

    with phase_span("dialectic.ensemble", question=user_input[:200], k=k):
        runs: list[tuple[list[dict], StudioResponse]] = []
        for lens in lenses:
            if config.demo_mode:
                runs.append(_demo_chat(list(history), user_input, single))
            else:
                with phase_span("ensemble.candidate", lens=lens[:120]):
                    runs.append(_live_chat(list(history), user_input, single, extra_system=lens))

        cands = [(i, r) for i, (_, r) in enumerate(runs) if r.dialectic is not None]
        if not cands:
            return runs[0]

        idxs = [i for i, _ in cands]
        with phase_span("ensemble.judge", kind="EVALUATOR",
                        candidates=len(cands)) as _jspan:
            report = judge_dialectics(user_input, [lenses[i] for i in idxs],
                                      [r.dialectic for _, r in cands], config)
            if _jspan is not None:
                _jspan.set_attribute("judge.winner_idx", report.winner_idx)
    win_run_idx = idxs[report.winner_idx] if 0 <= report.winner_idx < len(idxs) else idxs[0]
    win_messages, win_response = runs[win_run_idx]
    win_response.ensemble = report

    append_history("user", user_input, config)
    append_response(win_response, config)
    if config.use_memory and win_response.dialectic:
        get_memory(config.memory_namespace).remember(
            question=user_input, pattern=win_response.dialectic.synthesis)
    return win_messages, win_response


# ──────────────────────────────────────────────────────────────────────────
# Public API (what the rest of the app calls)
# ──────────────────────────────────────────────────────────────────────────
def orchestrate_chat(
    history: list[dict], user_input: str, config: StudioConfig
) -> tuple[list[dict], StudioResponse]:
    """Multi-turn entry point. Delegates to demo/live or ensemble."""
    if (config.ensemble and config.use_dialectic
            and not config.deal_screen and not config.general_screen):
        return run_ensemble(history, user_input, config)
    if config.demo_mode:
        return _demo_chat(history, user_input, config)
    from orchestrator import _load_env
    from fi_tracing import phase_span, setup_tracing
    _load_env()
    setup_tracing()  # must precede phase_span so the turn gets a real tracer
    with phase_span("dialectic.turn", kind="AGENT",
                    question=user_input[:200], model=config.model):
        return _live_chat(history, user_input, config,
                          extra_system=config.extra_system)


def orchestrate(query: str, config: StudioConfig) -> StudioResponse:
    """Single-shot convenience wrapper."""
    _, response = orchestrate_chat([], query, config)
    return response


# ──────────────────────────────────────────────────────────────────────────
# Small DialecticAgent class (added during "do all" cleanup)
# Provides a slightly more object-oriented surface for future extension
# while delegating to the existing functions.
# ──────────────────────────────────────────────────────────────────────────
class DialecticAgent:
    """Lightweight agent wrapper.

    Example:
        agent = DialecticAgent(StudioConfig(demo_mode=True))
        resp = agent.run("question")
        hist, resp2 = agent.chat(history, "follow up")
    """

    def __init__(self, config: StudioConfig):
        self.config = config
        self.history: list[dict] = []

    def run(self, query: str) -> StudioResponse:
        """Single shot."""
        resp = orchestrate(query, self.config)
        return resp

    def chat(self, history: list[dict], user_input: str) -> tuple[list[dict], StudioResponse]:
        """Multi-turn."""
        new_hist, resp = orchestrate_chat(history, user_input, self.config)
        self.history = new_hist
        return new_hist, resp

    def reset(self):
        self.history = []
