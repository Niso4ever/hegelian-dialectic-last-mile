"""
Last Mile — Dialectic Studio (Streamlit UI)
===========================================
A multi-topic studio where each sidebar entry is its OWN conversation thread
with its OWN structural memory, so a "social media liability" thread and a
"universal basic income" thread never bleed into each other.

Current architecture:
  • emit_dialectic  → Opus itself emits the complete structured Hegelian dialectic
                      (thesis/antithesis bullets + confrontation matrix +
                       synthesis bullets + binding_constraint + verdict + answer)
  • web_search      → Tavily via the websearch skill for current evidence

Additional modes: Hyperscale DC 9-gate deal-screen and generalized investment screen.

Run it:
    cd "Last Mile"
    streamlit run dialectic_studio.py

DEMO_MODE is ON by default — the app runs and is fully clickable with ZERO API
calls. Untick "Demo mode" in the sidebar (with keys in .env) for a real run.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dialectic_memory import slugify
from orchestrator import (
    DEFAULT_TRUSTED_DOMAINS,
    DEMO_MODE,
    MODEL_CHOICES,
    StudioConfig,
    get_exemplars,
    get_memory,
    orchestrate_chat,
)

EXAMPLES = [
    "Should social media platforms be liable for user-generated content?",
    "Can capitalism and environmental sustainability coexist?",
    "Is universal basic income economically viable?",
    "Should AI development be open source?",
]


# ──────────────────────────────────────────────────────────────────────────
# Threads — each is an independent conversation + memory topic
# ──────────────────────────────────────────────────────────────────────────
def _new_thread() -> dict:
    """Create a fresh, empty conversation thread."""
    tid = f"t{st.session_state['thread_counter']}"
    st.session_state["thread_counter"] += 1
    # Until the first question lands, the memory slug is just the thread id.
    return {"id": tid, "title": "New conversation", "slug": tid,
            "messages": [], "turns": []}


def init_threads() -> None:
    """Seed session state with one thread on first load."""
    if "threads" not in st.session_state:
        st.session_state["thread_counter"] = 1
        first = _new_thread()
        st.session_state["threads"] = {first["id"]: first}
        st.session_state["active_id"] = first["id"]


def active_thread() -> dict:
    """Return the currently selected thread."""
    return st.session_state["threads"][st.session_state["active_id"]]


def render_threads_sidebar() -> None:
    """List conversation threads, allow switching, creating, and deleting."""
    st.sidebar.title("💬 Conversations")
    if st.sidebar.button("➕ New conversation", use_container_width=True):
        t = _new_thread()
        st.session_state["threads"][t["id"]] = t
        st.session_state["active_id"] = t["id"]
        st.rerun()

    for tid, t in list(st.session_state["threads"].items()):
        is_active = tid == st.session_state["active_id"]
        prefix = "📌 " if is_active else "💬 "
        c_open, c_del = st.sidebar.columns([5, 1])
        if c_open.button(prefix + t["title"][:24], key=f"open_{tid}",
                         use_container_width=True):
            st.session_state["active_id"] = tid
            st.rerun()
        if c_del.button("🗑️", key=f"del_{tid}", use_container_width=True,
                        help="Delete this conversation (its topic memory is kept)"):
            del st.session_state["threads"][tid]
            if not st.session_state["threads"]:
                nt = _new_thread()
                st.session_state["threads"][nt["id"]] = nt
            if st.session_state["active_id"] == tid:
                st.session_state["active_id"] = next(iter(st.session_state["threads"]))
            st.rerun()
    st.sidebar.divider()


def render_sidebar(active_slug: str) -> StudioConfig:
    """Render the LLM-configuration sidebar and return a StudioConfig.

    Args:
        active_slug: Memory namespace of the active thread — the memory viewer
            below shows only THIS topic's entries.
    """
    st.sidebar.title("⚙️ LLM Configuration")

    label = st.sidebar.selectbox(
        "Model",
        options=list(MODEL_CHOICES.keys()),
        index=0,  # Claude Opus 4.7 ("opus7")
        help="Opus 4.7 (opus7) is the default orchestrator.",
    )
    model = MODEL_CHOICES[label]

    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.4, 0.05)
    max_tokens = st.sidebar.slider("Max tokens", 2048, 16000, 10000, 512,
                                   help="Headroom for thinking + the full dialectic. Higher avoids "
                                   "truncated emits at high effort.")
    effort_labels = ["low", "medium", "high", "xhigh", "max"]
    effort = st.sidebar.select_slider(
        "Effort (reasoning depth)",
        options=effort_labels,
        value="xhigh",
        help="Opus's depth/quality knob. xhigh = best for agentic reasoning (recommended for "
        "quality); dial down to high/medium to cut cost. Ignored by Haiku.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("🧩 Mode")
    mode = st.sidebar.radio(
        "Analysis mode",
        ["🌀 Hegelian dialectic", "🏗️ Hyperscale DC deal-screen", "📊 General investment screen"],
        index=0,
        help="Dialectic = thesis/antithesis/synthesis confrontation matrix. "
        "DC deal-screen = fixed 9-gate hyperscaler data-center screen. "
        "General screen = decision gates derived per project (any domain).",
    )
    use_dialectic = mode.startswith("🌀")
    deal_screen = mode.startswith("🏗️")
    general_screen = mode.startswith("📊")
    use_web_search = st.sidebar.checkbox("Web search (Tavily)", value=True)
    multi_hop = st.sidebar.checkbox(
        "🔎 Deep search (multi-hop)",
        value=False,
        disabled=not use_web_search,
        help="Each web_search runs iterative multi-hop retrieval for richer grounding. "
        "Slower/costlier — Opus already chains searches via its ReAct loop.",
    )
    search_hops = st.sidebar.slider("Hops per search", 2, 4, 2, 1,
                                    disabled=not (use_web_search and multi_hop))
    domains_text = st.sidebar.text_area(
        "Trusted domains (one per line)",
        value="\n".join(DEFAULT_TRUSTED_DOMAINS),
        height=110,
        disabled=not use_web_search,
        help="Authoritative sources to pin by default. Opus may also pin its own per query; "
        "a too-narrow pin auto-falls back to the open web.",
    )
    trusted_domains = [d.strip() for d in domains_text.splitlines() if d.strip()]
    react_thinking = st.sidebar.checkbox(
        "🧠 ReAct thinking (show reasoning)",
        value=True,
        help="Opus reasons between searches (adaptive thinking) and the summarized "
        "Thought→Action→Observation trace is shown under each answer.",
    )
    if deal_screen or general_screen:
        st.sidebar.caption("Screen mode active — dialectic/ensemble paused.")

    st.sidebar.divider()
    st.sidebar.subheader("⚙️ Conversation")
    cache = st.sidebar.checkbox(
        "Prompt caching (cache=True)",
        value=True,
        help="Cache system + tools + conversation prefix so follow-ups are cheaper/faster.",
    )
    save_history = st.sidebar.checkbox(
        "Save history → reports/conversation.jsonl",
        value=True,
        help="Append every turn (full structured output) to a JSONL file on disk.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("🧠 Topic memory")
    use_memory = st.sidebar.checkbox(
        "Structural memory (per topic)",
        value=True,
        help="Each conversation has its OWN memory at memory/<topic>/. Insights "
        "persist across reloads and recall only within the same topic.",
    )
    mem = get_memory(active_slug)
    with st.sidebar.expander(f"📂 This topic's MEMORY.md ({len(mem.all_entries())} entries)"):
        st.markdown(mem.index_markdown())
        if st.button("🧹 Clear this topic's memory", use_container_width=True):
            removed = mem.clear()
            st.success(f"Cleared {removed} memory entries.")
            st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("⭐ Exemplars (few-shot)")
    use_exemplars = st.sidebar.checkbox(
        "Inject best dialectics as exemplars",
        value=True,
        help="Promote a dialectic with the ⭐ button under any answer; the most relevant "
        "exemplar is injected into Opus's prompt to anchor format and rigour (global, all topics).",
    )
    ex = get_exemplars()
    with st.sidebar.expander(f"⭐ Exemplar bank ({ex.count()})"):
        for t in ex.titles():
            st.markdown(f"- {t}")
        if ex.count() and st.button("🧹 Clear exemplars", use_container_width=True):
            removed = ex.clear()
            st.success(f"Cleared {removed} exemplars.")
            st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("🎲 Ensemble (deep) mode")
    ensemble = st.sidebar.checkbox(
        "Generate K candidates + judge",
        value=False,  # OFF by default — this is the expensive, opt-in path
        help="Runs K dialectics through different analytic lenses, an impartial judge "
        "scores them, and the best wins. ~K+1× the cost/latency. Off = single pass.",
    )
    ensemble_k = st.sidebar.slider("Candidates (K)", 2, 4, 3, 1, disabled=not ensemble)
    if ensemble:
        st.sidebar.info(f"DEEP — {ensemble_k} Opus candidates, judged by Gemini 3.1 Pro.")

    st.sidebar.divider()
    demo_mode = st.sidebar.checkbox(
        "Demo mode (no API calls)",
        value=False,  # open in LIVE mode; tick this for zero-cost canned output
        key="demo_mode",  # explicit key → state survives reruns (button clicks, etc.)
        help="On: canned output, zero cost. Off: real Opus + Tavily + DSPy calls.",
    )
    if demo_mode:
        st.sidebar.info("DEMO — zero external calls.")
    else:
        st.sidebar.warning("LIVE — real billed calls via Last Mile/.env keys.")

    return StudioConfig(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        effort=effort,
        use_web_search=use_web_search,
        use_dialectic=use_dialectic,
        demo_mode=demo_mode,
        cache=cache,
        save_history=save_history,
        use_memory=use_memory,
        memory_namespace=active_slug,
        use_exemplars=use_exemplars,
        ensemble=ensemble,
        ensemble_k=ensemble_k,
        deal_screen=deal_screen,
        general_screen=general_screen,
        multi_hop=multi_hop,
        search_hops=search_hops,
        trusted_domains=trusted_domains,
        react_thinking=react_thinking,
    )


def _field(label: str, value: str) -> None:
    """Render one labelled dialectic field, skipping empty ones."""
    if value and value.strip():
        st.markdown(f"**{label}**")
        st.markdown(value)


def _sev_style(v) -> str:
    """White→red CSS background by severity (no matplotlib dependency)."""
    try:
        s = max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        s = 0.0
    c = int(255 * (1 - s))
    return f"background-color: rgb(255,{c},{c}); color: #111"


def render_matrix(d) -> None:
    """Render the thesis×antithesis confrontation matrix as a severity heatmap."""
    tps, aps = list(d.thesis_points), list(d.antithesis_points)
    if not (tps and aps and d.tensions):
        return
    st.subheader("🔀 Confrontation Matrix")
    rows = [f"{p.id}: {p.text[:34]}" for p in tps]
    cols = [f"{p.id}: {p.text[:34]}" for p in aps]
    rmap = {p.id: rows[i] for i, p in enumerate(tps)}
    cmap = {p.id: cols[j] for j, p in enumerate(aps)}

    grid = pd.DataFrame(0.0, index=rows, columns=cols)
    glyph = {"contradicts": "✖", "tension": "▲", "qualifies": "≈",
             "independent": "·", "reinforces": "✚"}
    for t in d.tensions:
        if t.thesis_id in rmap and t.antithesis_id in cmap:
            grid.loc[rmap[t.thesis_id], cmap[t.antithesis_id]] = round(float(t.severity), 2)

    styled = grid.style.map(_sev_style).format("{:.2f}")
    st.dataframe(styled, width="stretch")
    st.caption("Cell = tension severity (0 → white, 1 → red). Rows = thesis, columns = antithesis.")

    # The meaningful (non-trivial) tensions, strongest first.
    strong = sorted([t for t in d.tensions if float(t.severity) >= 0.3],
                    key=lambda t: float(t.severity), reverse=True)
    if strong:
        st.markdown("**Key tensions**")
        for t in strong:
            g = glyph.get(str(t.relation), "•")
            st.markdown(f"- {g} **{t.thesis_id} × {t.antithesis_id}** · "
                        f"{t.relation} ({float(t.severity):.2f}) — {t.note}")


def _bullets(points) -> None:
    """Render a list of Point bullets as 'id: text'."""
    for p in points:
        st.markdown(f"- **{p.id}** — {p.text}")


def _status_style(v) -> str:
    """Color a gate status cell (pass=green, fail=red, unknown=grey)."""
    s = str(v).strip().lower()
    bg = {"pass": "#1b5e20", "fail": "#7f1d1d", "unknown": "#4b4b4b"}.get(s, "#333")
    return f"background-color: {bg}; color: #fff"


def _gate_table(gates, header: str) -> None:
    """Render a color-coded gate table (shared by both screen modes)."""
    if not gates:
        return
    st.subheader(header)
    df = pd.DataFrame([{
        "Gate": g.gate,
        "Status": (g.status.value if hasattr(g.status, "value") else str(g.status)),
        "Veto": "⛔" if g.is_veto else "",
        "Severity": round(float(g.severity), 2),
        "Finding": g.finding,
    } for g in gates])
    styled = df.style.map(_status_style, subset=["Status"]).format({"Severity": "{:.2f}"})
    st.dataframe(styled, width="stretch", hide_index=True)


def _screen_lists(s, fixes_label: str) -> None:
    """Render the show-stoppers / secondary / downgraded / fixes bullet lists."""
    def _list(title, items):
        if items:
            st.markdown(f"**{title}**")
            for it in items:
                st.markdown(f"- {it}")
    _list("🛑 Show-stoppers", s.show_stoppers)
    _list("⚠️ Secondary risks", s.secondary_risks)
    _list("⬇️ Removed / downgraded", s.downgraded)
    _list(fixes_label, s.required_fixes)


def render_dealscreen(ds) -> None:
    """Render the 9-gate hyperscale deal-screen: conclusion → gate table → sections."""
    verdict = ds.conclusion.value if hasattr(ds.conclusion, "value") else str(ds.conclusion)
    banner = {"bankable now": st.success,
              "strategic but not bankable yet": st.warning,
              "not viable": st.error}.get(verdict, st.info)
    banner(f"**🧭 Judge's conclusion:** {verdict.upper()}")
    if ds.binding_constraint:
        st.error(f"**🚧 Binding constraint:** {ds.binding_constraint}")
    _gate_table(ds.gates, "🏗️ Nine-gate screen")
    _screen_lists(ds, "🔧 Required fixes before approaching hyperscalers")


def render_generalscreen(gs) -> None:
    """Render the generalized investment screen: conclusion → derived gates → sections."""
    verdict = gs.conclusion.value if hasattr(gs.conclusion, "value") else str(gs.conclusion)
    banner = {"go": st.success, "conditional — fix gates first": st.warning,
              "no-go": st.error}.get(verdict, st.info)
    banner(f"**🧭 Judge's conclusion:** {verdict.upper()}")
    if gs.project_type:
        st.caption(f"Project type: {gs.project_type}")
    if gs.binding_constraint:
        st.error(f"**🚧 Binding constraint:** {gs.binding_constraint}")
    _gate_table(gs.gates, "📊 Decision gates (derived for this project)")
    _screen_lists(gs, "🔧 Required fixes before proceeding")


def render_results(response, idx: int = 0) -> None:
    """Render the structured dialectic as lists + a confrontation matrix (no prose summary).

    Layout: verdict/constraint gate → Thesis bullets → Antithesis bullets → matrix heatmap
    → Synthesis bullets. On a follow-up with no fresh dialectic, show the plain reply.
    """
    # ReAct reasoning trace — the summarized Thought→Action→Observation steps.
    if getattr(response, "reasoning", ""):
        with st.expander("🧠 ReAct reasoning trace", expanded=False):
            st.markdown(response.reasoning)

    if response.deal_screen:
        render_dealscreen(response.deal_screen)
    elif response.general_screen:
        render_generalscreen(response.general_screen)
    elif response.dialectic:
        d = response.dialectic

        # Ensemble verdict context — show the judge's scorecard if deep mode ran.
        if response.ensemble:
            r = response.ensemble
            with st.expander(f"🎲 Ensemble — {r.k} candidates judged, winner #{r.winner_idx + 1}",
                             expanded=False):
                st.caption(r.rationale)
                df = pd.DataFrame([{
                    "Candidate": f"#{i + 1}" + (" 🏆" if i == r.winner_idx else ""),
                    "Lens": s.lens.split("stress-test", 1)[-1].split("—")[0][:32].strip() or s.lens[:32],
                    "Constraint": s.binding_constraint_capture,
                    "Verdict": s.verdict_decisiveness,
                    "Grounded": s.groundedness,
                    "Coverage": s.coverage,
                    "Total": s.total,
                } for i, s in enumerate(r.scores)])
                st.dataframe(df, width="stretch", hide_index=True)

        # Decision gate up front — the deal-killer and verdict the user must judge.
        if d.verdict:
            st.warning(f"**⚖️ Verdict:** {d.verdict}")
        if d.binding_constraint:
            st.error(f"**🚧 Binding constraint (deal-killer):** {d.binding_constraint}")

        with st.expander("📘 Thesis", expanded=True):
            if d.thesis:
                st.caption(d.thesis)
            _bullets(d.thesis_points)

        with st.expander("📕 Antithesis", expanded=True):
            if d.antithesis:
                st.caption(d.antithesis)
            _bullets(d.antithesis_points)
            _field("Internal contradiction", d.contradiction)

        render_matrix(d)

        with st.expander("🧠 Synthesis (Aufhebung)", expanded=True):
            for sp in d.synthesis_points:
                tag = f"  _(resolves: {', '.join(sp.resolves)})_" if sp.resolves else ""
                st.markdown(f"- {sp.text}{tag}")
            _field("Final answer (concrete, decision-relevant)", d.answer)

        # Promote this dialectic into the global few-shot exemplar bank.
        if st.button("⭐ Promote to exemplars", key=f"promote_{idx}",
                     help="Use this dialectic as a few-shot exemplar to anchor future answers."):
            get_exemplars().add(response.query, d.model_dump())
            st.success("Promoted to the exemplar bank.")
            st.rerun()
    else:
        # Follow-up / steering turn with no fresh dialectic — show the reply plainly.
        st.markdown(response.final_answer)

    if response.search and response.search.findings:
        # Links only — the evidence text lives in the structured output, not the UI.
        st.subheader("🔗 Sources")
        for f in response.search.findings:
            st.markdown(f"- [{f.title}]({f.url})")

    if response.tool_calls:
        st.subheader("🛠️ Skill Trace")
        for i, c in enumerate(response.tool_calls, 1):
            st.markdown(f"**{i}. `{c.name}`** — args `{c.arguments}`")
            st.code(c.result_preview, language="json")


def _run_turn(config: StudioConfig, user_input: str, thread: dict) -> None:
    """Run one conversation turn within `thread` and update it in place."""
    text = user_input.strip()
    # First message names the thread and locks in its per-topic memory slug.
    if not thread["turns"]:
        thread["title"] = text[:40]
        thread["slug"] = slugify(text)
    config.memory_namespace = thread["slug"]

    spinner = "Thinking (demo)…" if config.demo_mode else f"Running {config.model}…"
    with st.spinner(spinner):
        try:
            messages, response = orchestrate_chat(thread["messages"], text, config)
        except Exception as exc:  # surface live-path errors in the UI
            st.error(f"Run failed: {exc}")
            return
    thread["messages"] = messages
    thread["turns"].append((text, response))


def main() -> None:
    """Streamlit entry point — multi-topic dialectic chat with per-topic memory."""
    st.set_page_config(page_title="Dialectic Studio", page_icon="🌀", layout="wide")
    init_threads()
    render_threads_sidebar()
    thread = active_thread()
    config = render_sidebar(thread["slug"])

    st.title("🌀 Dialectic Studio — Last Mile")
    st.caption(
        f"**{thread['title']}** · each conversation keeps its own thread and its "
        "own topic memory. Switch topics in the sidebar without losing your place."
    )

    # First turn: example chips to seed the question.
    if not thread["turns"]:
        st.write("**Try an example:**")
        cols = st.columns(len(EXAMPLES))
        for col, ex in zip(cols, EXAMPLES):
            if col.button(ex[:26] + "…", help=ex, use_container_width=True):
                _run_turn(config, ex, thread)
                st.rerun()

    # Render this thread's conversation so far.
    for idx, (user_text, response) in enumerate(thread["turns"]):
        with st.chat_message("user"):
            st.markdown(user_text)
        with st.chat_message("assistant"):
            render_results(response, idx)

    # Follow-up / steering input (also handles the very first question).
    placeholder = (
        "Ask a dialectic question…"
        if not thread["turns"]
        else "Follow up or steer this topic…"
    )
    if user_input := st.chat_input(placeholder):
        _run_turn(config, user_input, thread)
        st.rerun()


if __name__ == "__main__":
    main()
